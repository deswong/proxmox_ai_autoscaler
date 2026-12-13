# Production Performance Audit & Optimizations

This document summarizes the live diagnostic findings gathered from two Proxmox VE 9.3 hosts (`pve` and `pve1`, both 4C/8T i7-6700T systems with `zram0` swap) that previously suffered performance degradation while running the autoscaler, along with the code fixes implemented to resolve them.

---

## Root Causes Identified

### 1. LXC CPU Pinning Starvation & ML Vetoing Real Spikes
* **Hard `cpuset` pinning:** In Proxmox LXC, lowering `cores` causes `pvestatd` to shrink the container's hard `cpuset` mask rather than adjusting soft CPU weights. Shrinking idle vCPUs yields zero host CPU savings while degrading burst latency for multi-threaded workloads (e.g., Java/Node services).
* **Immediate aggressive scale-downs:** Any single 60-second cycle below 25% CPU removed a core with no cooldown, stepping containers from `4 → 3 → 2 → 1` cores within 3 minutes. Dynamic baselines also hardcoded `min_cpus = 1`.
* **Scale-down threshold ignored core count:** Proxmox `cpu%` is normalized to allocated cores (`24%` on 4 cores equals ~1 full core of demand). Dropping cores without projecting post-drop utilization immediately saturated the remaining threads.
* **Miscalibrated ML predictions blocked scale-ups:** `blended_cpu = 0.6 * smoothed + 0.4 * predicted` allowed a low ML forecast (`23.5%`) to drag a high EWMA load (`86.9%`) down to `61.5%`, vetoing CPU scale-up during active starvation.

### 2. Missing LXC RRD Swap Telemetry, Cgroup v2 Semantics, & `zram` False Positives
* **Proxmox LXC RRD has no `swap` metric:** Querying `rrddata` on live nodes confirmed keys for `cpu`, `mem`, `disk*`, `net*`, and `pressure*`, with no `swap` key. Nightly training logged `No swap usage in training window` on every LXC every night, and inference always returned `0.0`.
* **Choked swap caps & 235k+ no-op flush loops:** `scaler.py` tightened container swap caps down to `swap_used + 32 MB`, then `flush_lxc_swap()` repeatedly attempted to lower `memory.swap.max`. Under Linux cgroup v2, tightening `memory.swap.max` cannot force swapped pages back into RAM; it only blocks new swap allocations. On one host, `Swap flush triggered` fired **235,809 times**; on the other, **3,492** config writes and **3,424** flush steps alternated every minute against `pmxcfs`.
* **`zram` misclassified as disk thrash:** Both hosts use compressed in-RAM `/dev/zram0` swap (`priority 100`), which was lumped into `MAX_HOST_SWAP_USAGE_PERCENT`.

### 3. 30× ML Train/Serve Time-Resolution Skew & Feature Mismatch
* **Granularity mismatch:** `train_models.py` fetched `timeframe="week"` (**1800s / 30-minute** intervals, 336 points), whereas live inference in `predictor.py` fetched `timeframe="hour"` (**60s / 1-minute** intervals). Models trained on 7.5-hour windows predicting +60 minutes ahead were evaluated on 15-minute windows predicting +2 minutes ahead, producing severe errors (e.g., MAE `±2,808 MB` on a 222 MB VM and `±721–1,246 MB` on busy LXCs).
* **Training/inference feature skew & overfitting:** `load_avg_1m`, `load_avg_5m`, and `ksm_sharing_mb` were hardcoded `0.0` during training but populated live; overcommit ratios were frozen constants across all training rows; and `dart` (`num_leaves=63`, `300` rounds) overfit ~319 rows.
* **Unaligned error penalties:** `get_prediction_errors()` compared $t+2\text{ min}$ predictions against actuals at time $t$ and keyed 1-minute buckets against 30-minute RRD timestamps.

### 4. VM Pending-Config Self-Escalation & Full-Table Scans
* **Self-escalation loop:** `apply_vm_pending_config()` read `config_cores` after `pending.get()` overlaid pending changes, then multiplied live `alloc_cpus`-based `cpu_basis` by pending `config_cores`. While a VM stayed running on 1 core without rebooting, pending `cores` ratcheted upward (`1 → 2 → 3 → 4 → 5`), generating **17,927** `vm_pending_config` writes for a single VM (`VM 105`) and bloating `pvedaemon` memory during write storms.
* **Per-minute 20k-row scans:** `get_vm_rolling_peaks()` pulled and sorted up to 20,160 SQLite rows in Python every 60 seconds for every VM even though pending configs only apply on reboot.

### 5. 0%-Overcommit Capacity Guard Deadlock
* Summing all running + stopped guest allocations and capping them at `85%` of physical CPU/RAM (`0%` overcommit) permanently blocked **100%** of CPU and RAM scale-ups on hosts with normal homelab overcommit (e.g., `22–40` configured vCPUs on 8-thread hosts), even when 5–17 GiB of RAM was free.

### 6. Daemon, API, SQLite, & Systemd Overhead
* **Redundant Proxmox API calls & backup-lock retries:** Every 60s cycle queried `/lxc` and `/qemu` twice, fetched `/config` for Notes on every entity without caching, and retried 3× with exponential sleep against `500 CT/VM is locked (backup)` during `vzdump` windows (**317 errors** in 2.5 days on one host).
* **Unbounded LightGBM threads & 3 AM backup collision:** Default OpenMP threading spawned 8 threads per inference call (contributing to **6h 16m** daemon CPU time) and ran unconstrained 3 AM DART training during `vzdump` (`load_avg` up to `30.10`).
* **SQLite lock contention & page bloat:** Per-entity commits in default rollback-journal mode without `busy_timeout` caused **45 `database is locked` failures** during training/logging. `cleanup_prediction_logs()` never reclaimed dead pages, leaving a `31 MB` DB with `0` rows.
* **Systemd crash-loop:** `Restart=on-failure` + `RestartSec=5` without `StartLimitIntervalSec` / `StartLimitBurst` produced **103,424 restarts** after a broken venv upgrade and filled `3.9 GB` of journal logs.

### 7. Fighting Manual Administrator Overrides
* Raising a container's resources manually (e.g., `4096 → 8192 MB` on `LXC 109`) was immediately reverted on the next 60s cycle.

---

## Fixes Implemented by Module

| File | Key Changes |
|---|---|
| [config.py](file:///home/des/Documents/GitHub/proxmox_ai_autoscaler/config.py) & [.env.example](file:///home/des/Documents/GitHub/proxmox_ai_autoscaler/.env.example) | Added `MAX_CPU_OVERCOMMIT_RATIO` (`4.0`), `MAX_RAM_OVERCOMMIT_RATIO` (`1.5`), `INCLUDE_STOPPED_IN_CAPACITY_GUARD` (`false`), `SCALE_DOWN_COOLDOWN_CYCLES` (`15`), `MANUAL_OVERRIDE_GRACE_SECONDS` (`3600`), `VM_PENDING_CHECK_INTERVAL_CYCLES` (`30`), `LXC_MANAGE_SWAP` (`false`), `LGB_INFERENCE_THREADS` (`1`), `LGB_TRAIN_THREADS` (`2`). |
| [scaler.py](file:///home/des/Documents/GitHub/proxmox_ai_autoscaler/scaler.py) | Uses `max(smoothed, blended)` for CPU scale-ups; gates CPU/RAM scale-downs with cooldowns, hysteresis, and saturation projection; honors manual override grace windows; removes `flush_lxc_swap()` calls and leaves LXC swap untouched by default; enforces live free-RAM reserve + configurable running overcommit budgets; sizes VM pending CPUs from **active** running vCPUs; downgrades per-minute steady logs to `DEBUG`. |
| [proxmox_api.py](file:///home/des/Documents/GitHub/proxmox_ai_autoscaler/proxmox_api.py) | Adds local `/proc/swaps` `zram` filtering (`disk_swap_percent`, `zram_active`); exposes `lock` state and fast-fails without sleeping on Proxmox lock errors; caches bulk `/lxc` and `/qemu` payloads for `get_all_committed_resources()` (`running_committed_*`); makes `swap` optional in `update_lxc_resources`; returns `active_*` alongside pending values in `get_vm_config()`. |
| [storage.py](file:///home/des/Documents/GitHub/proxmox_ai_autoscaler/storage.py) | Enables SQLite `WAL` mode, `synchronous=NORMAL`, and `busy_timeout=10000`; adds `log_predictions_batch()` and `get_recent_context_by_minute()`; aligns `get_prediction_errors()` to `t + horizon_seconds`; replaces 20k-row Python scans in `get_vm_rolling_peaks()` with SQL aggregates + `OFFSET`; runs `wal_checkpoint(TRUNCATE)` + `VACUUM` in `cleanup_prediction_logs()`. |
| [predictor.py](file:///home/des/Documents/GitHub/proxmox_ai_autoscaler/predictor.py) | Caps inference threads (`LGB_INFERENCE_THREADS`) and exposes Proxmox 9 PSI metrics (`recent_cpu_psi_some`, `recent_mem_psi_some`). |
| [train_models.py](file:///home/des/Documents/GitHub/proxmox_ai_autoscaler/train_models.py) | Trains on 1-minute RRD data (`timeframe="day"`), shares cluster context across entities, joins per-minute SQLite context (including `ctx_actual_swap`), filters non-contiguous downtime gaps (`> 180s`), runs under `os.nice(10)`, and uses regularised `gbdt` (`num_leaves=15`, `min_child_samples=20`, `LGB_TRAIN_THREADS`) with chronological early stopping. |
| [main.py](file:///home/des/Documents/GitHub/proxmox_ai_autoscaler/main.py) | Caches initial Notes allocations in memory, anchors dynamic `min_cpus` to initial cores, skips locked entities, batches `prediction_logs` writes once per cycle, and runs VM pending-config checks every `VM_PENDING_CHECK_INTERVAL_CYCLES` cycles. |
| [install.sh](file:///home/des/Documents/GitHub/proxmox_ai_autoscaler/install.sh) | Adds `StartLimitIntervalSec=300`, `StartLimitBurst=5`, `Nice=10`, and `IOSchedulingClass=best-effort` to the systemd service, and `nice -n 15 ionice -c 3` to the 3 AM trainer cron job. |
| [test_mock.py](file:///home/des/Documents/GitHub/proxmox_ai_autoscaler/test_mock.py) | Updated swap/overcommit tests and added 11 regression tests covering all findings above (37 tests total). |

---

## Upgrade Notes for Existing Hosts

1. **Pull and re-run `install.sh`** (or update the systemd unit and crontab manually) so `StartLimit*`, `Nice`, and `ionice` take effect.
2. **Delete stale `.lgb` / legacy `.json` weights** in `/opt/proxmox-ai-autoscaler/models/` and run `python train_models.py` once so models are trained on 1-minute resolution data instead of 30-minute `week` averages.
3. **Review `.env` and `[Proxmox AI Autoscaler - Initial Allocation]` Notes stamps** on guests you have manually tuned — stale Notes stamps or explicit `.env` ceilings will otherwise re-anchor dynamic baselines to old values.
4. **Tune `MAX_RAM_OVERCOMMIT_RATIO`** in `.env` if your host intentionally overcommits running RAM beyond `1.5×` usable memory (after `HOST_RAM_RESERVE_PERCENT`).
