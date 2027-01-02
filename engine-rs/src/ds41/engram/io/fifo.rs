//! One resident, bounded queue for prefill lookahead. Work starts in
//! submission order, so the current L1 gather retains priority over L14
//! without OS thread creation for every layer or chains of sleeping tasks.
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, RecvError, SyncSender},
    Arc, OnceLock,
};
const DEPTH: usize = 6;
type Work = Box<dyn FnOnce() + Send>;
struct Lane(SyncSender<Work>);

pub struct Ticket<T> {
    pending: Arc<AtomicBool>,
    rx: Receiver<T>,
}
impl<T> Drop for Ticket<T> {
    fn drop(&mut self) {
        self.pending.store(false, Ordering::Release);
    }
}
impl<T> Ticket<T> {
    pub fn join(self) -> Result<T, RecvError> {
        self.rx.recv()
    }
}
impl Lane {
    fn start() -> Option<Self> {
        let (tx, rx) = mpsc::sync_channel::<Work>(DEPTH);
        std::thread::Builder::new()
            .name("ds41-engram-bulk".into())
            .spawn(move || {
                while let Ok(work) = rx.recv() {
                    // A dropped or failed ticket never blocks the following gather.
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
                }
            })
            .ok()?;
        Some(Self(tx))
    }
    fn offer<T: Send + 'static>(&self, f: impl FnOnce() -> T + Send + 'static) -> Option<Ticket<T>> {
        let (tx, rx) = mpsc::sync_channel(1);
        let pending = Arc::new(AtomicBool::new(true));
        let live = pending.clone();
        // A full queue rejects this speculation. The normal demand path
        // has the exact same rows and needs no response from this ticket.
        self.0
            .try_send(Box::new(move || {
                if live.load(Ordering::Acquire) {
                    let _ = tx.send(f());
                }
            }))
            .ok()?;
        Some(Ticket { pending, rx })
    }
}
pub(super) fn submit<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<Ticket<T>> {
    static L: OnceLock<Option<Lane>> = OnceLock::new();
    L.get_or_init(Lane::start).as_ref()?.offer(f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};

    #[test]
    fn saturation_cancel_and_repeated_turnover() {
        let lane = Lane::start().unwrap();
        let count = Arc::new(AtomicUsize::new(0));
        let mut slow = Duration::ZERO;
        for turn in 0..2 * DEPTH + 500 {
            let (release, wait) = mpsc::sync_channel(1);
            let (ready, ack) = mpsc::sync_channel(1);
            let first = lane
                .offer(move || {
                    ready.send(()).unwrap();
                    wait.recv().unwrap();
                    std::thread::current().id()
                })
                .unwrap();
            ack.recv_timeout(Duration::from_secs(2)).unwrap();
            let mut kept = Vec::with_capacity(DEPTH);
            let now = Instant::now();
            for j in 0..DEPTH {
                let c = count.clone();
                let t = lane
                    .offer(move || (c.fetch_add(1, Ordering::Relaxed), j, std::thread::current().id()))
                    .unwrap();
                if j > 0 {
                    kept.push(t);
                }
            }
            assert!(lane.offer(|| 0usize).is_none());
            slow = slow.max(now.elapsed());
            assert_eq!(kept.capacity(), DEPTH);
            release.send(()).unwrap();
            let worker = first.join().unwrap();
            for (j, t) in kept.into_iter().enumerate() {
                assert_eq!(t.join().unwrap(), (turn * (DEPTH - 1) + j, j + 1, worker));
            }
            assert_eq!(count.load(Ordering::Relaxed), (turn + 1) * (DEPTH - 1));
        }
        assert!(slow < Duration::from_millis(25), "{slow:?}");
    }
}