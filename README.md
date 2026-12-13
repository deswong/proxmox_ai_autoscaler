# Proxmox Universal AI Autoscaler 🚀

**Stop reacting to server crashes. Start predicting them.**

A lightweight, pure-Python service that brings proactive AI autoscaling natively to your **Proxmox Virtual Machines (QEMU/KVM)** and **Linux Containers (LXC)**.

Instead of waiting for servers to hit 100% saturation and stall, this daemon polls Proxmox's native historical RRD telemetry APIs and uses a **LightGBM engine** (3–5× faster than XGBoost, ~50% smaller models) to forecast resource needs 2 minutes ahead. It hotplugs CPU cores and RAM for LXCs *before* the spike hits, and right-sizes VMs for their next reboot — all while actively protecting the host hypervisor from overload.

Zero database tuning, zero Prometheus stacks — just one service keeping your Proxmox instances fast and your host safe.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Proactive ML Scaling (LXC)** | Regularised LightGBM GBDT (`num_leaves=15`, early stopping, capped `LGB_INFERENCE_THREADS` / `LGB_TRAIN_THREADS`) trained on matching 1-minute RRD data (`timeframe="day"`) to forecast resource needs 2 minutes ahead |
| **VM Right-Sizing (next reboot)** | Computes optimal CPU/RAM from 14-day blended observed stats (P95/avg/peak) sized from active running vCPUs + 30% RAM headroom; writes pending Proxmox config without self-escalation |
| **108-Feature Prediction Engine** | Reads CPU, RAM, disk I/O, network I/O, host load averages, overcommit ratios, time-of-day (as native categoricals), and rate-of-change trends simultaneously |
| **Horizon-Aligned MAE Training** | Nightly retraining joins 1-minute RRD history with SQLite host context and evaluates errors at $t \to t + 2\text{ min}$ to boost sample weight (1×–3×) on past mistakes |
| **Stability & Override Guards** | Requires sustained idle confirmation + hysteresis (`SCALE_DOWN_COOLDOWN_CYCLES`) before shrinking, respects manual admin increases (`MANUAL_OVERRIDE_GRACE_SECONDS`), and skips backup-locked guests |
| **Performance Reporting** | Every scaling action is logged with before/after values. `report.py` shows savings (RAM freed, CPU freed), scale counts, and per-entity prediction accuracy |
| **Host-Aware Overcommit Guard** | Three-tier host pressure response (`80%` active idle reclaim) plus configurable running overcommit limits (`MAX_CPU_OVERCOMMIT_RATIO`, `MAX_RAM_OVERCOMMIT_RATIO`) |
| **WAL Telemetry Storage** | Batched SQLite writes (`WAL` mode + auto-`VACUUM`) capture 17 environment fields (`load_avg`, overcommit, actual CPU/RAM/swap) per cycle |
| **Zero-Config Discovery & Swap** | Dynamic baselines anchored to initial Notes allocation (`min_cpus` = initial cores); opt-in LXC swap cap management (`LXC_MANAGE_SWAP=false` default) and automatic host `zram` detection |
| **Boot Storm Protection** | 15-minute grace period after reboots prevents AI from learning from artificial startup spikes |
| **Universal LXC Hotplugging** | Adjusts CPU and RAM live on containers — no restarts required |

---

## 🧠 How it Works

### 1. The LightGBM Prediction Engine (108 Features)

The system learns *patterns*, not just thresholds. The feature vector fed to LightGBM has **108 inputs** per prediction:

```
[0-89]   Per-container history (15 intervals × 6 metrics):
          cpu%, ram_mb, disk_read_bps, disk_write_bps, net_in_bps, net_out_bps

[90-99]  Hypervisor health context:
          host_cpu%, host_ram%, host_swap%,
          load_avg_1m, load_avg_5m, ksm_sharing_mb,
          cpu_overcommit_ratio, ram_overcommit_ratio, container_count, (reserved)

[100-101] Temporal context:
           hour_of_day (0–23), day_of_week (0=Mon…6=Sun)

[102-107] Rate-of-change deltas (last − first of the 15-minute window):
           Δcpu%, Δram_mb, Δdiskread, Δdiskwrite, Δnetin, Δnetout
```

This means the model understands *not only* how loaded a container is right now, but whether that load is rising or falling, how stressed the overall hypervisor is, and whether it's 9AM Monday (typically high load) or 3AM Sunday (typically quiet).

### 2. LXC vs VM: Different Strategies

LXC containers and VMs are fundamentally different in how Proxmox handles live resource changes:

| | **LXC** | **VM** |
|---|---|---|
| **Scaling strategy** | Live hotplug (applies immediately) | Pending config (applies on next reboot, checked every `VM_PENDING_CHECK_INTERVAL_CYCLES` cycles) |
| **Basis** | 2-min LightGBM forecast + tapered RAM buffer (`max(smoothed, blended)` for CPU scale-up) | 14-day blended CPU (`0.50 × P95 + 0.30 × avg + 0.20 × peak`) + 14-day peak RAM + 30% headroom |
| **Scale down** | ✅ Cooldown-gated (`SCALE_DOWN_COOLDOWN_CYCLES` + saturation projection) | N/A — sized for next boot from **active** running vCPUs |
| **Swap management** | Opt-in (`LXC_MANAGE_SWAP=false` default; host `zram` aware) | N/A (VMs manage swap internally) |

**VM Right-Sizing formula:**
```
cpu_basis    = 0.50 × p95_cpu% + 0.30 × avg_cpu% + 0.20 × peak_cpu%
base_vcpus   = active_cores × active_sockets   (live running count, never pending)
needed_cores = clamp( ceil(min(cpu_basis, 100) / 100 × base_vcpus × 1.20), 1, base_vcpus + 2 )
target_cpus  = clamp( needed_cores, min_cpu, min(max_cpu, physical_cpus) )

peak_ram_mb  = MAX(ctx_actual_ram) over last 14 days
target_ram   = clamp( int(peak_ram_mb × 1.30), max(min_ram, 1024), max_ram )
```

The config is only written when the recommendation differs from the effective/pending config by > 5% RAM or ≥ 1 CPU core (or `sockets != 1`), preventing redundant API calls every cycle. On day one (no telemetry yet), it bootstraps from the current-cycle LightGBM prediction peaks.

### 3. Self-Correcting Training (1-Minute Alignment & MAE Penalty Weights)

Nightly training uses 1-minute resolution RRD data (`timeframe="day"`, 1,440 × 60s points) enriched with per-minute host/swap context from `prediction_logs`, filtering out reboot/downtime gaps > 180s so training features match live inference 1:1. Sample weights compound two signals:

1. **Time-recency** — exponential ramp from 1× (oldest) to ~20× (most recent), so the model weights current patterns over old history
2. **Horizon-aligned error penalty** — compares each logged prediction at time $t$ against the observed `ctx_actual_*` at $t + 2\text{ min}$, normalised to a multiplier of **1×–3×**

```
sample_weight[i] = time_weight[i] × error_penalty[i]   (normalised)

penalty = 1.0 + 2.0 × normalised_MAE
   0% error  →  1× (no boost)
   100% error →  3× (train 3× harder on this interval)
```

The training log shows: `342/1440 intervals boosted above 1× (max penalty: 2.73×)` so you can observe the reinforcement signal growing over time as the model self-corrects recurring prediction mistakes.

### 4. Two-Component Architecture

Training is computationally expensive. Inference is not. They are strictly separated:

1. **Live Inference Daemon (`main.py`)** — runs every 60 seconds (`Nice=10`). Reuses bulk `/lxc` and `/qemu` API responses, caches initial Notes allocations in memory, skips locked guests, runs single-threaded LightGBM inference (`LGB_INFERENCE_THREADS=1`), hotplugs LXC resources with cooldown/override protection, evaluates VM pending configs periodically (`VM_PENDING_CHECK_INTERVAL_CYCLES`), and flushes one batched SQLite WAL write per cycle. Systemd is rate-limited (`StartLimitBurst=5` per `300s`).
2. **Nightly Batch Trainer (`train_models.py`)** — runs at 3 AM via cron under `nice -n 15 ionice -c 3`. Fetches 1-minute RRD history (`timeframe="day"`), joins logged SQLite context and horizon-aligned MAE penalties, trains regularised LightGBM GBDT regressors (`num_leaves=15`, chronological early stopping, `LGB_TRAIN_THREADS=2`), and prunes/vacuums old SQLite rows.

### 5. Host-Aware Pressure & Overcommit Response

Every 60-second cycle, the daemon checks physical node CPU, RAM, physical disk swap (filtering out `/dev/zram*`), and running overcommit ratios. The response is *graduated*:

| Host RAM % | Action |
|---|---|
| `< 80%` | Normal operation (subject to `HOST_RAM_RESERVE_PERCENT` & overcommit budgets) |
| `80–85%` | **Active idle reclaim**: if a container uses `< 50%` of its RAM allocation, shrink it toward `usage × 1.5` (respecting `min_ram_mb`, active swap headroom, and manual override grace) |
| `>= 85%` | **Block all scale-ups** (`MAX_HOST_RAM_ALLOCATION_PERCENT`) **and** actively reclaim idle containers |

For a full breakdown of the production audit findings and architectural fixes behind these defaults, see [docs/PERFORMANCE_OPTIMIZATIONS.md](docs/PERFORMANCE_OPTIMIZATIONS.md).

---

## 🛠️ Step 1: Create a Proxmox API Token

1. Log into your Proxmox Web GUI.
2. Navigate to **Datacenter** → **Permissions** → **API Tokens**.
3. Click **Add**, select user `root@pam`, name the token (e.g. `autoscaler`).
4. Uncheck **Privilege Separation**.
5. Click **Add** and immediately **copy the Secret** — it is shown only once.

---

## 🚀 Step 2: One-Line Installation

```bash
curl -sL https://raw.githubusercontent.com/deswong/proxmox_ai_autoscaler/main/install.sh | bash
```

Installs to `/opt/proxmox-ai-autoscaler`, registers the systemd service, provisions the nightly training cron job, and offers to tune host kernel swappiness for optimal performance — all in one shot.

---

## ⚙️ Step 3: Configure and Start

Open the generated `.env` file:
```bash
nano /opt/proxmox-ai-autoscaler/.env
```

### Authentication
```env
PROXMOX_HOST=192.168.1.10
PROXMOX_USER=root@pam
PROXMOX_TOKEN_ID=autoscaler
PROXMOX_TOKEN_SECRET=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
NODE_NAME=pve
```

### Host Safety Limits & Overcommit Guard
```env
# Scale-up blocked when host CPU/RAM exceeds these thresholds (hard cap: 95%)
MAX_HOST_CPU_ALLOCATION_PERCENT=85
MAX_HOST_RAM_ALLOCATION_PERCENT=85
HOST_RAM_RESERVE_PERCENT=15

# Overcommit ceilings (relative to physical CPUs and usable host RAM after reserve)
MAX_CPU_OVERCOMMIT_RATIO=4.0
MAX_RAM_OVERCOMMIT_RATIO=1.5
INCLUDE_STOPPED_IN_CAPACITY_GUARD=false

# Scale-ups blocked when physical disk swap exceeds this (in-RAM zram is ignored)
MAX_HOST_SWAP_USAGE_PERCENT=20
```

> ⚠️ Never set the CPU/RAM thresholds to 100% — the hypervisor kernel needs headroom to operate.

### Scaling Stability & Thread Caps
```env
SCALE_DOWN_COOLDOWN_CYCLES=15         # Consecutive idle 60s cycles before normal shrink
MANUAL_OVERRIDE_GRACE_SECONDS=3600    # Hold scale-downs after manual admin increases
VM_PENDING_CHECK_INTERVAL_CYCLES=30   # Evaluate VM 14-day pending config every 30 min
LGB_INFERENCE_THREADS=1               # Threads per live LightGBM prediction
LGB_TRAIN_THREADS=2                   # Threads for nightly training
```

### Swap Management (LXC Only)
```env
# Opt-in only (false by default). Proxmox LXC RRD lacks swap telemetry and
# tightening cgroup v2 memory.swap.max cannot force swapped pages back into RAM.
LXC_MANAGE_SWAP=false
LXC_TARGET_SWAP_MB=-1        # -1 = auto-size from ML/observed peak, N = fixed MB
LXC_MIN_SWAP_MB=256          # Floor applied when LXC_MANAGE_SWAP=true
```

### Per-Container Baselines
```env
# Format: <TYPE>_<ID>=min_cpus,min_ram_mb,max_cpus,max_ram_mb
LXC_200=1,512,4,4096
VM_100=1,1024,4,8192

# Exclude from autoscaling entirely
EXCLUDED_LXCS=101,102
EXCLUDED_VMS=200
```

Containers without an explicit baseline get a **dynamic baseline** anchored to their *original* allocation (recorded in the Proxmox Notes on first detection as `[Proxmox AI Autoscaler - Initial Allocation]`):

| Bound | Dynamic value |
|---|---|
| `min_cpus` | original cores (floor 1) |
| `min_ram_mb` | original RAM (floor 128 MB LXC / 1024 MB VM) |
| `max_cpus` | original cores + 4 (never below current) |
| `max_ram_mb` | 2 × original RAM (never below current) |

Edit or remove the `[Proxmox AI Autoscaler - Initial Allocation]` Notes stamp (and update any explicit `.env` baselines) if you manually resize a container and want the new allocation to become its baseline.

> **Capacity guard:** scale-ups are refused or clamped if live free host RAM would drop below `HOST_RAM_RESERVE_PERCENT`, or if running allocations (or all allocations when `INCLUDE_STOPPED_IN_CAPACITY_GUARD=true`) would exceed `MAX_CPU_OVERCOMMIT_RATIO` / `MAX_RAM_OVERCOMMIT_RATIO`. Look for `AVAILABLE-RAM CAP`, `WORST-CASE CPU CAP`, or `WORST-CASE RAM CAP` in the log.

> **VM note:** Proxmox enforces a 1024 MB minimum for VM memory. The autoscaler does *not* live-hotplug VMs — it writes optimal sizing as a pending config that applies on the next reboot, based on the VM's observed peak usage over the last 14 days.

### Start the Service
```bash
systemctl start proxmox-ai-autoscaler
```

Watch the AI make decisions live:
```bash
tail -f /var/log/proxmox_ai_autoscaler.log
```

---

## 🔧 Step 4: Host Kernel Tuning

The installer will detect your current `vm.swappiness` value and offer to tune it automatically. If you skipped that step, you can apply it manually:

```bash
sudo bash /opt/proxmox-ai-autoscaler/tools/tune_host_swappiness.sh
```

This sets `vm.swappiness=1` and `vm.vfs_cache_pressure=50`, telling the kernel to only use swap as a last resort and keeping RAM available for your containers.

---

## 🗃️ Telemetry Database

Every prediction is logged in a single batched transaction per cycle to a local `WAL`-mode SQLite file (`autoscaler.db`) capturing:

| Column group | Fields |
|---|---|
| Predicted values | `predicted_cpu`, `predicted_ram`, `predicted_swap`, `pred_disk_*`, `pred_net_*` |
| Environment snapshot | `ctx_hour`, `ctx_dow`, `ctx_host_load_1m`, `ctx_host_load_5m`, `ctx_cpu_overcommit`, `ctx_ram_overcommit`, `ctx_container_count`, `ctx_ksm_sharing_mb` |
| Actual observed | `ctx_actual_cpu`, `ctx_actual_ram`, `ctx_actual_swap` |

The `ctx_actual_*` columns are the key feedback loop — the nightly trainer joins per-minute SQLite context (including `ctx_actual_swap`) into the 1-minute RRD training matrix and evaluates horizon-aligned `|predicted - actual|` penalties so accuracy improves over time.

**`scale_events` table** records every actual resource change the autoscaler makes:

| Column | Description |
|---|---|
| `action` | `scale_up`, `scale_down`, or `vm_pending_config` |
| `trigger` | `prediction`, `host_pressure`, or `vm_pending_config` |
| `cpus_before` / `cpus_after` | CPU core count before and after |
| `ram_before_mb` / `ram_after_mb` | RAM allocation before and after |
| `cpu_delta` / `ram_delta_mb` | Net change (negative = freed) |

`prediction_logs` is pruned after 14 days and automatically checkpointed/`VACUUM`ed when large deletions accumulate.

---

## 📈 Step 5: Performance Reporting

Check how much resource savings the autoscaler has achieved and track prediction accuracy over time:

```bash
cd /opt/proxmox-ai-autoscaler && source venv/bin/activate

python report.py            # last 24 hours
python report.py --days 7   # last 7 days
python report.py --json     # machine-readable JSON for monitoring tools
```

Example output:
```
════════════════════════════════════════════════════════════
  📊 Proxmox AI Autoscaler — Performance Report
  Period: Last 7 days
════════════════════════════════════════════════════════════

  ┌─ Scaling Activity ──────────────────────────────────
  │  Total events   : 84
  │  Scale-ups      : 51 events
  │  Scale-downs    : 30 events
  │  VM pending cfg : 3 updates (apply on next reboot)

  ┌─ Resource Savings (Realized - LXC) ─────────────────
  │  Net RAM freed  : 12288 MB  (12.00 GB)
  │  Net CPU freed  : 8.0 vCPU cores
  │
  ├─ Potential Savings (Pending Reboot - VM) ───────────
  │  Est. RAM freed : 2048 MB  (2.00 GB)
  │  Est. CPU freed : 4.0 vCPU cores

  ┌─ Prediction Accuracy (MAE per entity) ──────────────
  │  Entity        CPU MAE     RAM MAE   Samples
  │  ──────────────────────────────────────────────
  │  lxc_200        3.1%      148 MB      10080   ████████████
  │  lxc_201        1.8%       92 MB      10080   ███████░░░░░
```

A 24h performance snapshot is also emitted automatically to `/var/log/proxmox_ai_autoscaler.log` at the end of every nightly training run — no manual action required.

---

## 🗑️ Uninstallation

```bash
curl -sL https://raw.githubusercontent.com/deswong/proxmox_ai_autoscaler/main/uninstall.sh | bash
```

Stops the service, removes cron jobs, and deletes all files under `/opt/proxmox-ai-autoscaler/`.

---

## 🚑 Troubleshooting

**"No LightGBM models found yet… Falling back to live metrics"**
> Normal on day one — the nightly trainer hasn't run yet. The daemon uses the latest live RRD reading as a safe fallback. Bootstrap manually:
> ```bash
> cd /opt/proxmox-ai-autoscaler && source venv/bin/activate && python train_models.py
> ```

**A VM is not being live-scaled — only LXCs change**
> This is by design. VMs receive a pending-config update (CPU/RAM optimised for next reboot) rather than live hotplug, which avoids guest OS kernel instability. Check the log for `PENDING CONFIG` lines to confirm the autoscaler is working for your VMs.

**Scaling seems too conservative after host pressure events**
> The autoscaler holds back during host stress. Once host RAM drops below 85% normal operation resumes. Adjust `MAX_HOST_RAM_ALLOCATION_PERCENT` in `.env` if needed.

**A container was scaled down too aggressively**
> Check that `min_ram_mb` is configured in `.env`. By default the dynamic baseline anchors `min_ram_mb` to the container's original allocation (from the Notes stamp), so it never shrinks below what you provisioned.

**Scale-ups are blocked with `WORST-CASE CPU CAP` / `WORST-CASE RAM CAP`**
> Your running allocations exceed `MAX_CPU_OVERCOMMIT_RATIO` / `MAX_RAM_OVERCOMMIT_RATIO` (or `INCLUDE_STOPPED_IN_CAPACITY_GUARD=true` is counting stopped guests). Adjust the overcommit ratios in `.env` (or set to `0` to rely solely on live free RAM + `HOST_RAM_RESERVE_PERCENT`).

**Upgrading from an older version (models trained on 30-min `week` RRD data)**
> Clear stale models in `/opt/proxmox-ai-autoscaler/models/*.lgb` (and legacy `*.json` files), review any stale `.env` limits or `[Proxmox AI Autoscaler - Initial Allocation]` Notes stamps, re-run `install.sh` to update the systemd unit and cron job, and run `python train_models.py` once so fresh 1-minute models are built immediately.

---

## Acknowledgments
Inspired by [fabriziosalmi/proxmox-lxc-autoscale-ml](https://github.com/fabriziosalmi/proxmox-lxc-autoscale-ml).
