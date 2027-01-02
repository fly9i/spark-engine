//! Engine-socket clients of the Qwen and DS41 serving loops (M10, 2026-12-06).
//!
//! Every accepted connection gets an id; its reader thread forwards `(id, Some(line))` to the serving loop and
//! `(id, None)` when the client closes. Each request remembers the connection it came from and every reply for it
//! (queued / delta / done / error / stats) is written back to that connection, so several clients can share the socket:
//! the front end, a test or a tool asking for stats. A closed connection's queued requests are dropped and its running
//! requests cancelled (the serving loop's existing cancel path releases their stores at the next retirement step).
//!
//! Before: one shared writer that every new connection replaced. The loop still read the old connection but wrote all
//! replies to the newest one, so after any second client (e.g. a stats query) the front end never got another reply
//! until restarted (the front end only reconnects when its own connection breaks). GLM's loop (`spec_probe.rs`) accepts
//! one client at a time and is not affected.
//!
//! Each connection has its own writer thread fed by a channel, so the serving loop never blocks on a client: a client
//! that stops reading only fills its own queue; above SPARK_SOCK_MAX_PENDING_MB (default 256) of unsent replies, or when
//! a write fails or times out (SPARK_SOCK_WRITE_TIMEOUT_S, default 60 s), the connection is shut down and its reader
//! reports it closed (its requests are then cancelled).
use serde_json::Value;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

/// `(connection id, Some(line))`, or `(id, None)` when that connection closed.
pub type Msg = (u64, Option<String>);

/// Request IDs are local to one accepted stream. A stats client, or a
/// second front end sharing this socket, can use the same JSON ID.
pub(crate) fn cancellation(owner: u64, id: &Value) -> impl Fn(u64, &Value) -> bool + '_ {
    move |conn, request| conn == owner && request == id
}

#[test]
fn cancellation_matches_both_owner_and_json_id() {
    use serde_json::json;
    let id = json!(17);
    let cancel = cancellation(11, &id);
    assert!(cancel(11, &json!(17)));
    assert!(!cancel(12, &json!(17)));
    assert!(!cancel(11, &json!("17")));
    assert!(!cancel(11, &json!(18)));
}

struct Out { tx: mpsc::Sender<Vec<u8>>, pending: Arc<AtomicUsize>, sock: UnixStream }

#[derive(Clone, Default)]
pub struct Conns(Arc<Mutex<HashMap<u64, Out>>>);

fn max_pending() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("SPARK_SOCK_MAX_PENDING_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256).max(1) << 20)
}

impl Conns {
    /// One JSON line to connection `cid` (queued for its writer; no-op when the connection is gone).
    pub fn send(&self, cid: u64, v: &Value) {
        let mut g = self.0.lock().unwrap();
        let Some(o) = g.get(&cid) else { return };
        let b = format!("{v}\n").into_bytes();
        let n = b.len();
        let over = o.pending.load(Ordering::Relaxed) + n > max_pending();
        if !over { o.pending.fetch_add(n, Ordering::Relaxed); }
        if over || o.tx.send(b).is_err() {
            if over { eprintln!("[serve] client {cid}: more than {} MB of replies unread, connection closed", max_pending() >> 20); }
            if let Some(o) = g.remove(&cid) { let _ = o.sock.shutdown(std::net::Shutdown::Both); }
        }
    }
    /// Forget a closed connection (its writer thread ends when its queue is drained).
    pub fn remove(&self, cid: u64) { self.0.lock().unwrap().remove(&cid); }
    /// Open connections.
    pub fn count(&self) -> usize { self.0.lock().unwrap().len() }
}

/// Accept clients on `listener` (background thread): per connection a reader thread (lines -> the serving loop) and a
/// writer thread (its reply queue -> the socket).
pub fn listen(listener: UnixListener) -> (Conns, mpsc::Receiver<Msg>) {
    let (tx, rx) = mpsc::channel::<Msg>();
    let conns = Conns::default();
    let reg = conns.clone();
    let wt = std::env::var("SPARK_SOCK_WRITE_TIMEOUT_S").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(60).max(1);
    std::thread::spawn(move || {
        let mut next = 0u64;
        for s in listener.incoming() {
            let Ok(s) = s else { continue };
            let (Ok(rd), Ok(mut wr), Ok(sh)) = (s.try_clone(), s.try_clone(), s.try_clone()) else { continue };
            let _ = wr.set_write_timeout(Some(Duration::from_secs(wt)));
            next += 1;
            let cid = next;
            let (otx, orx) = mpsc::channel::<Vec<u8>>();
            let pending = Arc::new(AtomicUsize::new(0));
            reg.0.lock().unwrap().insert(cid, Out { tx: otx, pending: pending.clone(), sock: s });
            std::thread::spawn(move || {
                for b in orx {
                    if let Err(e) = wr.write_all(&b) {
                        eprintln!("[serve] client {cid}: write failed ({e}), connection closed");
                        let _ = sh.shutdown(std::net::Shutdown::Both);
                        return;
                    }
                    pending.fetch_sub(b.len(), Ordering::Relaxed);
                }
            });
            let tx = tx.clone();
            std::thread::spawn(move || {
                for line in BufReader::new(rd).lines() {
                    match line { Ok(l) => { if tx.send((cid, Some(l))).is_err() { return; } } Err(_) => break }
                }
                let _ = tx.send((cid, None));
            });
        }
    });
    (conns, rx)
}
