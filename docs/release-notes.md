# spark-engine v0.4.6

Pure-Rust + CUDA 13.5 single-binary release for NVIDIA DGX Spark (GB10, `sm_121` / `sm_121a`) with zero PyTorch / LibTorch / Python runtime dependencies.

## Highlights

### Fix: Distributed Engram Cache Link Selection on Arbitrary Subnets (#30)
- Replaced hardcoded IP-prefix guessing (`172.16.*` / `10.*`) in `local_ipv4s()` (`engine-rs/src/ds41/engram_dist.rs`) with Linux `sysfs` interface-attribute tiering:
  - **Tier 0**: RDMA / ConnectX / IPoIB interfaces (discovered via `/sys/class/infiniband/*/ports/*/gid_attrs/ndevs/*`, `/sys/class/net/<dev>/device/infiniband`, IPoIB `type == 32`, and VLAN/bond `lower_*` links) — regardless of whether links use `192.168.x.x`, `172.16.x.x`, or `10.x.x.x`.
  - **Tier 1**: High-speed wired interfaces (`>= 10 Gbps`).
  - **Tier 2**: Other wired interfaces.
  - **Tier 3**: Wireless / Wi-Fi interfaces (detected via `wireless` / `phy80211` / `DEVTYPE=wlan` / `wl*`), always ranked last even when using `10.x.x.x` or `172.18.x.x`.
- Switched peer endpoint discovery in `engram_dist::init()` to **parallel probing** with a latency safety net: fast-exits immediately when the highest-priority reachable link connects in `<= 2.0 ms`, and automatically falls back to a `> 2x` faster link (verified with a warm-ARP re-probe) if the top reachable link exceeds `2.0 ms` (e.g. inside containers without `sysfs` metadata).
- Added explicit overrides and observability:
  - `DS41_ENGRAM_DIST_IFACE`: comma-separated interface names (e.g. `enp1s0f0np0,enp1s0f1np1`) to pin discovery across all nodes.
  - `DS41_ENGRAM_DIST_ADDRS`: comma-separated IPv4 list to advertise directly per node.
  - Startup `[ds41-engram-dist] WARNING` whenever any connected peer exceeds `2.0 ms` connect latency.

## Verification
- `cargo check --release --bin spark-engine`: **0 warnings**; `cargo test --release`: **84/84** unit tests passed (including #30 regression tests for `192.168.x.x` ConnectX vs `172.18.x.x` / `10.x.x.x` Wi-Fi, interface filtering, probe ranking, and parallel loopback connect).
- Verified live on 3× NVIDIA DGX Spark (GB10, TP3, CUDA 13.5): all 3 ranks selected 200G ConnectX links (`0.13–0.34 ms` peer connect RTT, `0` warnings) and passed end-to-end HTTP chat completion & `/metrics` smoke checks.
