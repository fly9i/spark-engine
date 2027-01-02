//! Optional whole-record retention for the TP2 S2 cache. A completed
//! read hands its fixed buffer to the expert and takes the evicted buffer
//! in exchange. The ring's CQ tag is still a staging slot (0..n_stage).
//! Its registered buffer index follows the physical allocation instead.
//! At every public boundary resident and free pages form a permutation.
use super::super::kern;
use super::ExpertsMxMeta;
use crate::readahead::PageBuf;
use std::ffi::c_void;
use std::mem::ManuallyDrop;

const FLAG: i32 = 1 << 30;
const RECORD: usize = 9003008;
type Ptr = *mut c_void;
extern "C" {
    fn cudaHostGetDevicePointer(ptr: *mut Ptr, host: Ptr, flags: u32) -> i32;
    fn cudaGetDevice(device: *mut i32) -> i32;
    fn cudaDeviceGetAttribute(result: *mut i32, attr: i32, device: i32) -> i32;
    fn cudaDeviceSynchronize() -> i32;
    fn cudaGetLastError() -> i32;
}

struct Ownership {
    stage: Vec<usize>,
    resident: Vec<usize>,
    exchanged: Vec<bool>,
    moves: u64,
}
impl Ownership {
    fn new(stage: usize, n: usize) -> Self {
        Self {
            stage: (0..stage).collect(),
            resident: (stage..stage + n).collect(),
            exchanged: vec![false; stage],
            moves: 0,
        }
    }
    fn install(&mut self, id: usize, pos: usize) -> usize {
        assert!(!self.exchanged[id], "unreleased direct expert");
        std::mem::swap(&mut self.stage[id], &mut self.resident[pos]);
        self.exchanged[id] = true;
        self.moves += 1;
        self.stage[id]
    }
    fn release(&mut self, id: usize, key: Option<usize>) -> Option<usize> {
        // For an exchange, the old key belonged to the incoming page.
        // Its replacement may contain any previous expert or no valid data.
        if std::mem::take(&mut self.exchanged[id]) {
            None
        } else {
            key
        }
    }
    fn check(&self) {
        let mut seen = vec![false; self.stage.len() + self.resident.len()];
        for &i in self.stage.iter().chain(&self.resident) {
            assert!(!std::mem::replace(&mut seen[i], true));
        }
        assert!(seen.iter().all(|&x| x));
        assert!(self.exchanged.iter().all(|&x| !x));
    }
}
#[derive(Default)]
struct Storage {
    pinned: Vec<kern::HostBuf>,
    anonymous: Option<PageBuf>,
}

fn ats_available() -> bool {
    let mut device = -1;
    // cudaDevAttrIntegrated, UnifiedAddressing, PageableMemoryAccess,
    // PageableMemoryAccessUsesHostPageTables. These pointers have no
    // cudaHostRegister lifetime or distinct device alias.
    unsafe {
        cudaGetDevice(&mut device) == 0
            && [18, 41, 88, 100].iter().all(|&attr| {
                let mut value = 0;
                cudaDeviceGetAttribute(&mut value, attr, device) == 0 && value == 1
            })
    }
}

fn anonymous_pages(count: usize) -> Option<(PageBuf, Vec<usize>)> {
    const HUGE: usize = 2 << 20;
    let bytes = count.checked_mul(RECORD)?;
    let mut buf = PageBuf::try_new(bytes.checked_add(HUGE - 1)?)?;
    let raw = buf.as_mut();
    let offset = raw.as_ptr().align_offset(HUGE);
    if offset >= HUGE {
        return None;
    }
    let area = &mut raw[offset..offset + bytes];
    // Materialize anonymous pages before any fixed-buffer registration.
    // Transparent huge pages are an optimization, never a requirement.
    for i in (0..bytes).step_by(HUGE) {
        area[i] = 0;
    }
    let base = area.as_mut_ptr() as usize;
    if base.checked_add(bytes)? >> 62 != 0 {
        return None;
    }
    Some((buf, (0..count).map(|i| base + RECORD * i).collect()))
}
pub(super) struct Pages {
    pub(super) hot: usize,
    owners: Ownership,
    // Store CPU and GPU addresses separately even on equal-address machines.
    pub(super) host: Vec<usize>,
    device: Vec<usize>,
    _storage: ManuallyDrop<Storage>,
}
fn eligible(m: &ExpertsMxMeta) -> bool {
    m.is_s2
        && m.dim == 5120
        && m.inter == 1152
        && m.n_experts == 384
        && m.bw == 2949120
        && (m.d1, m.c1, m.d2, m.c2) == (2304, 46080, 10240, 46080)
        && m.expert_bytes == 9000448
        && m.stride_bytes == RECORD
}
impl Pages {
    pub(super) fn open(
        m: &ExpertsMxMeta,
        slots: usize,
        stage: usize,
        world: usize,
    ) -> Option<Self> {
        let count = std::env::var("DS41_EXPERT_PAGES")
            .ok()?
            .parse::<usize>()
            .ok()?
            .min(slots);
        if count == 0 || world != 2 || !eligible(m) || stage + count > u16::MAX as usize {
            return None;
        }
        // Keep each pinned allocation below 1.1 GiB. Full cache cost is
        // record padding plus a single device fallback slot.
        let n = count + stage;
        let mut store = Storage::default();
        let mut host = Vec::with_capacity(n);
        let mut device = Vec::with_capacity(n);
        if std::env::var("DS41_EXPERT_PAGE_ATS").as_deref() == Ok("1") {
            if !ats_available() {
                let _ = unsafe { cudaGetLastError() };
                eprintln!("[ds41-excache] ATS unavailable, falling back to scatter");
                return None;
            }
            let Some((buf, addresses)) = anonymous_pages(n) else {
                eprintln!("[ds41-excache] ATS allocation unavailable, falling back to scatter");
                return None;
            };
            store.anonymous = Some(buf);
            host = addresses;
            device.clone_from(&host);
            eprintln!("[ds41-pages] anonymous ATS {n} records");
        }
        while host.len() < n {
            let take = (n - host.len()).min(128);
            let Some(mut buf) = kern::HostBuf::try_new(take * RECORD + 4095) else {
                let _ = unsafe { cudaGetLastError() };
                eprintln!("[ds41-excache] mapped allocation unavailable, falling back to scatter");
                return None;
            };
            let mut device_addr = std::ptr::null_mut();
            let cpu = buf.as_mut().as_mut_ptr() as usize;
            let align = (4096 - cpu % 4096) % 4096;
            let rc = unsafe { cudaHostGetDevicePointer(&mut device_addr, cpu as Ptr, 0) };
            if rc != 0 || device_addr.is_null() || (device_addr as usize) >> 62 != 0 {
                let _ = unsafe { cudaGetLastError() };
                eprintln!("[ds41-excache] host mapping unavailable, falling back to scatter");
                return None;
            }
            for i in 0..take {
                host.push(cpu + align + i * RECORD);
                let ptr = device_addr as usize + align + i * RECORD;
                if ptr & 15 != 0 || ptr >> 62 != 0 {
                    return None;
                }
                device.push(ptr);
            }
            store.pinned.push(buf);
        }
        eprintln!(
            "[ds41-pages] active slots={slots}, mapped={count}, stage={stage}, physical={n}, padding={} B",
            count * (RECORD - m.expert_bytes)
        );
        Some(Self {
            hot: slots - count,
            owners: Ownership::new(stage, count),
            host,
            device,
            _storage: ManuallyDrop::new(store),
        })
    }
    pub(super) fn index(&self, id: usize) -> u32 {
        self.owners.stage[id] as u32
    }
    pub(super) fn install(&mut self, stage_ptrs: &mut [usize], id: usize, slot: usize) -> bool {
        if slot < self.hot {
            return false;
        }
        assert_eq!(self.host[self.owners.stage[id]], stage_ptrs[id]);
        let next = self.owners.install(id, slot - self.hot);
        stage_ptrs[id] = self.host[next];
        true
    }
    pub(super) fn release(&mut self, id: usize, key: Option<usize>) -> Option<usize> {
        self.owners.release(id, key)
    }
    pub(super) fn upload(&self, dst: &crate::rtorch::Tensor, slots: &[i32]) {
        let mut words = [0i32; 768];
        encode(
            &mut words,
            slots,
            self.hot,
            &self.owners.resident,
            &self.device,
        );
        // Upload together to one stable graph address. The staging fence
        // protects both halves until their async copy has completed.
        kern::upload_into(dst, &words[..]);
    }
    pub(super) fn audit(&self, stage_ptrs: &[usize]) {
        self.owners.check();
        for (i, &p) in stage_ptrs.iter().enumerate() {
            assert_eq!(self.host[self.owners.stage[i]], p)
        }
        eprintln!("[ds41-pages] checked {} physical records, {} exchanges, saved {} B of scatter payload including warmup",
         self.device.len(),self.owners.moves,self.owners.moves*9000448);
    }
}
fn encode(out: &mut [i32], slots: &[i32], hot: usize, resident: &[usize], ptrs: &[usize]) {
    let (hi, lo) = out.split_at_mut(slots.len());
    for (i, &s) in slots.iter().enumerate() {
        if s >= 0 && s as usize >= hot {
            let p = ptrs[resident[s as usize - hot]];
            hi[i] = FLAG | ((p >> 32) as i32);
            lo[i] = p as i32;
        } else {
            hi[i] = s;
            lo[i] = 0;
        }
    }
}
impl Drop for Pages {
    fn drop(&mut self) {
        // The IO coordinator has already closed the ring and joined workers.
        // Do not reclaim memory that may still be referenced after a GPU fault.
        if unsafe { cudaDeviceSynchronize() } == 0 {
            unsafe { ManuallyDrop::drop(&mut self._storage) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn anonymous_records_are_aligned_disjoint_and_accessible() {
        assert!(anonymous_pages(usize::MAX).is_none());
        let (mut storage, ptrs) = anonymous_pages(3).unwrap();
        let data = storage.as_mut();
        assert_eq!(ptrs[0] & ((2 << 20) - 1), 0);
        for (i, &p) in ptrs.iter().enumerate() {
            assert_eq!(p, ptrs[0] + i * RECORD);
            assert_eq!(p & 4095, 0);
            let begin = p - data.as_ptr() as usize;
            data[begin + RECORD - 1] = (i + 1) as u8;
            assert_eq!(data[begin], 0);
        }
    }

    #[test]
    fn page_addresses_survive_permutations_and_absent_slots() {
        let mut map = Ownership::new(8, 23);
        let ptrs = (0..31usize)
            .map(|i| 0x0000_ffff_8000_0000 + i * RECORD)
            .collect::<Vec<_>>();
        let slots = [-1, 0, 1, 2, 3, 5, 24, -1];
        for j in 0..32000usize {
            let id = (j * 83 + 4) % 8;
            let pos = (j * 13 + 33) % 23;
            let old_stage = map.stage[id];
            let old_resident = map.resident[pos];
            assert_eq!(map.install(id, pos), old_resident);
            assert_eq!(map.resident[pos], old_stage);
            assert_eq!(map.release(id, Some(j)), None);
            assert_eq!(map.release((id + 1) % 8, Some(j)), Some(j));
            if j % 137 == 0 {
                map.check();
                let mut words = [-91; 16];
                encode(&mut words, &slots, 2, &map.resident, &ptrs);
                for (i, &s) in slots.iter().enumerate() {
                    if s < 2 {
                        assert_eq!(words[i], s);
                        assert_eq!(words[i + 8], 0);
                    } else {
                        assert!(words[i] >= FLAG);
                        let p =
                            (((words[i] & !FLAG) as usize) << 32) | (words[i + 8] as u32 as usize);
                        assert_eq!(p, ptrs[map.resident[s as usize - 2]]);
                    }
                }
            }
        }
        map.check();
    }
    #[test]
    #[should_panic(expected = "unreleased direct expert")]
    fn duplicate_publication_rejected() {
        let mut m = Ownership::new(3, 5);
        m.install(0, 4);
        m.install(0, 3);
    }
    #[test]
    fn repeated_same_slot_with_overlapping_dma() {
        let mut m = Ownership::new(160, 9984);
        for t in 0..100 {
            let mut held = std::collections::HashSet::new();
            for id in 0..160 {
                let v = m.install(id, (id * 73 + t * 439) % 91);
                assert!(held.insert(v));
            }
            assert!(m.resident.iter().all(|v| !held.contains(v)));
            for i in (0..160).rev() {
                assert_eq!(m.release(i, Some(5)), None)
            }
            m.check();
        }
    }
}
