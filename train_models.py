import datetime
import os
import logging
import numpy as np
import lightgbm as lgb
from config import (
    EXCLUDED_LXCS,
    EXCLUDED_VMS,
    LGB_TRAIN_THREADS,
    MODELS_DIR,
    TRAINING_DAYS_LOOKBACK,
)
from proxmox_api import ProxmoxClient
import storage

# Setup Dedicated Logging for the Trainer
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - TRAINER - %(levelname)s - %(message)s"
)
logger = logging.getLogger("train_models")



def _build_shared_context(px_client) -> dict:
    """
    Fetches node-level RRD (1-minute resolution) and cluster overcommit metrics
    once per training run rather than repeating 4 API calls per entity.
    """
    node_rrd = px_client.get_node_rrd_history(timeframe="day")
    node_context_by_time = {}
    for n in node_rrd:
        ts = n.get("time", 0)
        if ts == 0:
            continue
        mem_total = n.get("memtotal", 0) or 1
        swap_total = n.get("swaptotal", 0) or 1
        node_context_by_time[ts] = {
            "cpu_pct": float(n.get("cpu", 0.0) * 100),
            "ram_pct": float(n.get("memused", 0.0) / mem_total * 100),
            "swap_pct": float(n.get("swapused", 0.0) / swap_total * 100),
        }

    all_lxc = px_client.get_all_lxc_metrics()
    all_vm = px_client.get_all_vm_metrics()
    all_containers = {**all_lxc, **all_vm}
    host_info = px_client.get_host_usage()
    physical_cpus = max(host_info.get("physical_cpus", 1), 1)
    total_ram_mb = max(host_info.get("total_ram_mb", 1.0), 1.0)
    total_alloc_cpus = sum(m.get("allocated_cpus", 0) for m in all_containers.values())
    total_alloc_ram = sum(m.get("allocated_ram_mb", 0.0) for m in all_containers.values())

    return {
        "node_context_by_time": node_context_by_time,
        "cpu_overcommit": total_alloc_cpus / physical_cpus,
        "ram_overcommit": total_alloc_ram / total_ram_mb,
        "container_count": float(len(all_containers)),
    }


def _is_contiguous_window(window_slice: list, max_gap_sec: int = 180) -> bool:
    """Returns False if consecutive samples have a downtime/reboot gap > max_gap_sec."""
    for idx in range(1, len(window_slice)):
        prev_ts = window_slice[idx - 1].get("time", 0)
        curr_ts = window_slice[idx].get("time", 0)
        if prev_ts and curr_ts and (curr_ts - prev_ts) > max_gap_sec:
            return False
    return True


MIN_BOOST_ROUNDS = 50
MAX_BOOST_ROUNDS = 150


def _train_regressor(X_matrix, y_target, sample_weights, categorical_features):
    """
    Trains a regularised LightGBM GBDT regressor.

    When >= 100 samples are available, uses a chronological 85/15 split with
    early stopping solely to select the boosting round count (floored at
    MIN_BOOST_ROUNDS), then refits on 100% of samples so recent workload shifts
    in the trailing 15% are learned instead of truncated out of leaf bounds.
    """
    lgb_params = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "num_leaves": 15,
        "min_child_samples": 20,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "num_threads": LGB_TRAIN_THREADS,
        "verbose": -1,
    }
    n_samples = len(X_matrix)
    weights = sample_weights
    if weights is not None and len(weights) > 0:
        weights_arr = np.asarray(weights, dtype=float)
        mean_w = float(np.mean(weights_arr))
        if mean_w > 0:
            weights = weights_arr / mean_w

    num_rounds = 80
    if n_samples >= 100:
        split_idx = max(1, int(n_samples * 0.85))
        ds_train = lgb.Dataset(
            X_matrix[:split_idx],
            label=y_target[:split_idx],
            weight=weights[:split_idx] if weights is not None else None,
            categorical_feature=categorical_features,
            free_raw_data=True,
        )
        ds_val = lgb.Dataset(
            X_matrix[split_idx:],
            label=y_target[split_idx:],
            weight=weights[split_idx:] if weights is not None else None,
            categorical_feature=categorical_features,
            reference=ds_train,
            free_raw_data=True,
        )
        val_model = lgb.train(
            lgb_params,
            ds_train,
            num_boost_round=MAX_BOOST_ROUNDS,
            valid_sets=[ds_val],
            callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
        )
        num_rounds = min(
            max(int(val_model.best_iteration or 0), MIN_BOOST_ROUNDS),
            MAX_BOOST_ROUNDS,
        )

    ds_all = lgb.Dataset(
        X_matrix,
        label=y_target,
        weight=weights,
        categorical_feature=categorical_features,
        free_raw_data=True,
    )
    return lgb.train(lgb_params, ds_all, num_boost_round=num_rounds)


def train_for_entity(
    px_client, entity_id, entity_type, models_dir=None, shared_context=None
):
    """
    Pulls 1-minute resolution RRD data (timeframe="day", matching live inference),
    joins logged SQLite context (load, KSM, overcommit, swap), and trains
    LightGBM regressors for CPU%, RAM MB, and swap MB (LXC only).
    """
    if models_dir is None:
        models_dir = MODELS_DIR
    # Always train on 1-minute RRD resolution ("day" = 1440 x 60s samples) so
    # lookback (15 min), prediction horizon (+2 min), and deltas match predictor.py 1:1.
    timeframe = "day"

    logger.info(
        f"Fetching 1-minute RRD data ({timeframe}; lookback={TRAINING_DAYS_LOOKBACK}d) "
        f"for {entity_type} {entity_id}..."
    )

    if entity_type == "LXC":
        rrd_data = px_client.get_lxc_rrd_history(entity_id, timeframe=timeframe)
    else:
        rrd_data = px_client.get_vm_rrd_history(entity_id, timeframe=timeframe)

    # Load error penalties from prediction_logs BEFORE building the matrix.
    # Maps {minute_ts: penalty_multiplier (1.0-3.0)} — empty on day one.
    error_penalties = storage.get_prediction_errors(entity_id)
    if error_penalties:
        logger.info(
            f"[{entity_type} {entity_id}] Loaded {len(error_penalties)} error-penalty "
            f"buckets (avg penalty: {sum(error_penalties.values())/len(error_penalties):.2f}×)."
        )
    else:
        logger.info(
            f"[{entity_type} {entity_id}] No logged prediction errors yet — "
            "using pure time-based weights for this training run."
        )

    if shared_context is None:
        shared_context = _build_shared_context(px_client)

    node_context_by_time = shared_context["node_context_by_time"]
    default_cpu_overcommit = shared_context["cpu_overcommit"]
    default_ram_overcommit = shared_context["ram_overcommit"]
    default_container_count = shared_context["container_count"]

    context_by_minute = storage.get_recent_context_by_minute(entity_id, hours=26)

    valid_metrics = [
        m
        for m in rrd_data
        if m.get("cpu") is not None and m.get("mem") is not None
    ]
    if len(valid_metrics) < 30:
        logger.warning(
            f"Not enough historical data to train {entity_type} {entity_id}. Needs at least 30 intervals."
        )
        return

    logger.info(f"Building supervised dataset from {len(valid_metrics)} data points...")

    X_matrix = []
    y_cpu = []
    y_ram = []
    y_swap = []          # LXC only; stays empty for VMs
    window_timestamps = []  # end-timestamp of each training window (for error-penalty lookup)

    # We need 15 past data points to predict 2 points into the future.
    # Full feature vector layout — MUST stay in sync with Predictor._build_context_features():
    #   [0-89]   Per-interval history: cpu%, mem_mb, diskread, diskwrite, netin, netout (6 × 15)
    #   [90-99]  Node health: host_cpu%, host_ram%, host_swap%, load_1m, load_5m, ksm,
    #            cpu_overcommit, ram_overcommit, container_count, reserved
    #   [100-101] Temporal: hour_of_day, day_of_week
    #   [102-107] Deltas: Δcpu%, Δmem_mb, Δdiskread, Δdiskwrite, Δnetin, Δnetout
    #   Total: 108 features
    PREDICTION_HORIZON = 2
    LOOKBACK = 15

    for i in range(LOOKBACK, len(valid_metrics) - PREDICTION_HORIZON + 1):
        target_idx = i + PREDICTION_HORIZON - 1
        window_with_target = valid_metrics[i - LOOKBACK : target_idx + 1]
        if not _is_contiguous_window(window_with_target):
            continue

        past_window = valid_metrics[i - LOOKBACK : i]
        target = valid_metrics[target_idx]

        # Flatten the 15 past intervals into 90 features (6 per interval).
        # Disk and network fields default to 0.0 when absent from historical RRD data.
        features = []
        for m in past_window:
            features.append(m.get("cpu", 0.0) * 100)
            features.append(m.get("mem", 0.0) / (1024 * 1024))
            features.append(m.get("diskread", 0.0))
            features.append(m.get("diskwrite", 0.0))
            features.append(m.get("netin", 0.0))
            features.append(m.get("netout", 0.0))

        # Append 18 global context features to match the predictor layout exactly.
        # Feature order MUST stay in sync with Predictor._build_context_features().
        window_ts = past_window[-1].get("time", 0)
        minute_ts = int(window_ts) - (int(window_ts) % 60) if window_ts else 0
        host_snap = node_context_by_time.get(
            window_ts,
            node_context_by_time.get(minute_ts, {}),
        )
        logged_snap = context_by_minute.get(minute_ts, {})

        # [90-99] Node health (10 values)
        features.append(host_snap.get("cpu_pct", 0.0))
        features.append(host_snap.get("ram_pct", 0.0))
        features.append(host_snap.get("swap_pct", 0.0))
        features.append(logged_snap.get("load_avg_1m", 0.0))
        features.append(logged_snap.get("load_avg_5m", 0.0))
        features.append(logged_snap.get("ksm_sharing_mb", 0.0))
        features.append(logged_snap.get("cpu_overcommit_ratio", default_cpu_overcommit))
        features.append(logged_snap.get("ram_overcommit_ratio", default_ram_overcommit))
        features.append(logged_snap.get("container_count", default_container_count))
        features.append(0.0)  # reserved
        # [100-101] Temporal context (2 values)
        window_dt = datetime.datetime.fromtimestamp(window_ts) if window_ts else datetime.datetime.now()
        features.append(float(window_dt.hour))     # hour_of_day
        features.append(float(window_dt.weekday())) # day_of_week
        # [102-107] Rate-of-change deltas (6 values: last - first of window)
        first, last = past_window[0], past_window[-1]
        features.append((last.get("cpu", 0.0) - first.get("cpu", 0.0)) * 100)
        features.append((last.get("mem", 0.0) - first.get("mem", 0.0)) / (1024 * 1024))
        features.append(last.get("diskread", 0.0) - first.get("diskread", 0.0))
        features.append(last.get("diskwrite", 0.0) - first.get("diskwrite", 0.0))
        features.append(last.get("netin", 0.0) - first.get("netin", 0.0))
        features.append(last.get("netout", 0.0) - first.get("netout", 0.0))

        X_matrix.append(features)
        window_timestamps.append(window_ts)
        y_cpu.append(target.get("cpu", 0.0) * 100)
        y_ram.append(target.get("mem", 0.0) / (1024 * 1024))
        # Proxmox LXC RRD lacks swap; fall back to logged ctx_actual_swap when absent
        if target.get("swap") is not None:
            y_swap.append(float(target["swap"]) / (1024 * 1024))
        else:
            target_ts = int(target.get("time", 0) or 0)
            target_min = target_ts - (target_ts % 60)
            y_swap.append(float(context_by_minute.get(target_min, {}).get("swap_mb", 0.0)))

    if len(X_matrix) < 10:
        logger.warning(
            f"Not enough contiguous windows to train {entity_type} {entity_id} "
            f"({len(X_matrix)} windows)."
        )
        return

    X_matrix = np.array(X_matrix)
    y_cpu = np.array(y_cpu)
    y_ram = np.array(y_ram)
    y_swap = np.array(y_swap)

    # Sample weights: compound time-recency with prediction-error penalties.
    n_samples = len(X_matrix)
    time_weights = np.exp(np.linspace(0, 3, n_samples))  # e^0 → e^3 ≈ 20

    error_multipliers = np.ones(n_samples)
    for i, window_ts in enumerate(window_timestamps):
        minute_ts = int(window_ts) - (int(window_ts) % 60)
        penalty = error_penalties.get(
            minute_ts,
            error_penalties.get(minute_ts - 60, 1.0),  # ±1 minute tolerance
        )
        error_multipliers[i] = penalty

    sample_weights = time_weights * error_multipliers
    sample_weights /= sample_weights.mean()  # normalise to mean 1.0 so LightGBM reg_lambda/hessian scales with sample count

    if error_penalties:
        boosted = int((error_multipliers > 1.05).sum())
        logger.info(
            f"[{entity_type} {entity_id}] Error-penalty weighting applied: "
            f"{boosted}/{n_samples} intervals boosted above 1× "
            f"(max penalty: {error_multipliers.max():.2f}×)."
        )

    logger.info(f"Training LightGBM regressors for {entity_type} {entity_id}...")

    # Feature indices of temporals — declared categorical so LightGBM
    # groups hours and weekdays into ordered buckets rather than treating them as floats.
    _categorical_features = [100, 101]

    os.makedirs(models_dir, exist_ok=True)

    prefix = entity_type.lower()

    model_cpu = _train_regressor(X_matrix, y_cpu, sample_weights, _categorical_features)
    model_cpu.save_model(os.path.join(models_dir, f"{prefix}_{entity_id}_cpu.lgb"))

    model_ram = _train_regressor(X_matrix, y_ram, sample_weights, _categorical_features)
    model_ram.save_model(os.path.join(models_dir, f"{prefix}_{entity_id}_ram.lgb"))

    # Swap predictor is LXC-only (VMs manage swap inside the guest OS)
    if entity_type == "LXC" and y_swap.sum() > 0:
        model_swap = _train_regressor(X_matrix, y_swap, sample_weights, _categorical_features)
        model_swap.save_model(
            os.path.join(models_dir, f"{prefix}_{entity_id}_swap.lgb")
        )
        logger.info(
            f"[LXC {entity_id}] Swap predictor trained "
            f"(peak observed: {y_swap.max():.0f} MB)."
        )
    elif entity_type == "LXC":
        logger.info(
            f"[LXC {entity_id}] No swap usage in training window — "
            "skipping swap model (will use LXC_MIN_SWAP_MB floor)."
        )

    logger.info(
        f"Successfully saved LightGBM models for {entity_type} {entity_id}."
    )


def run():
    try:
        os.nice(10)
    except OSError:
        pass

    logger.info("Starting Nightly LightGBM Batch Training Daemon...")
    px_client = ProxmoxClient()
    if not px_client.proxmox:
        logger.error("Failed to connect to Proxmox API.")
        return

    storage.init_db()
    shared_context = _build_shared_context(px_client)

    # Discover and train all LXCs then all VMs on this node.
    all_lxc_ids = px_client.get_all_lxc_ids()

    if not all_lxc_ids:
        # Don't return here — VMs still need training and logs still need pruning.
        logger.warning("No LXCs found on this node. Skipping LXC training.")

    for lxc_id in all_lxc_ids:
        if lxc_id in EXCLUDED_LXCS:
            logger.debug(
                f"Skipping training for LXC {lxc_id} (Listed in EXCLUDED_LXCS)."
            )
            continue

        try:
            train_for_entity(px_client, lxc_id, "LXC", shared_context=shared_context)
        except Exception as e:
            logger.error(f"Fatal error training LXC {lxc_id}: {e}")

    # 3. Discover all VMs on the node
    all_vm_ids = px_client.get_all_vm_ids()

    if not all_vm_ids:
        logger.warning("No VMs found on this node. Nothing to train.")
    else:
        for vm_id in all_vm_ids:
            if vm_id in EXCLUDED_VMS:
                logger.debug(
                    f"Skipping training for VM {vm_id} (Listed in EXCLUDED_VMS)."
                )
                continue

            try:
                train_for_entity(px_client, vm_id, "VM", shared_context=shared_context)
            except Exception as e:
                logger.error(f"Fatal error training VM {vm_id}: {e}")

    # Clean up old offline logs so the DB doesn't grow infinitely
    storage.cleanup_prediction_logs(retention_days=14)

    # Emit a 24-hour performance snapshot to the training log so the operator
    # can see savings and accuracy trends without running report.py manually.
    try:
        summary = storage.get_performance_summary(days=1)
        ev = summary["scale_events"]
        logger.info(
            "=== 24h Performance Snapshot === "
            f"Scale events: {ev['total']} total "
            f"({ev['scale_up_count']} up / {ev['scale_down_count']} down / "
            f"{ev['vm_pending_count']} VM pending). "
            f"Net RAM freed: {ev['net_ram_freed_mb']:.0f} MB. "
            f"Host-pressure events: {ev['host_pressure_count']}."
        )
        for a in summary["prediction_accuracy"]:
            logger.info(
                f"  Accuracy [{a['entity_id']}]: "
                f"CPU MAE ±{a['mae_cpu_pct']:.1f}%, "
                f"RAM MAE ±{a['mae_ram_mb']:.0f} MB  "
                f"({a['samples']} samples)"
            )
    except Exception as report_err:
        logger.warning(f"Performance summary failed: {report_err}")

    logger.info("Batch training complete. Service will now use the new weights.")


if __name__ == "__main__":
    run()
