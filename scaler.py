import math
import time
import logging
import config
import storage
from proxmox_api import ProxmoxClient

logger = logging.getLogger("scaler")

# Host RAM % above which we actively push idle containers down to reclaim headroom.
# Lowered from 90% → 80% so reclaiming starts well before the host is critically stressed.
HOST_RAM_ACTIVE_SCALEDOWN_THRESHOLD = 80.0
# A container is "idle relative to allocation" when it uses less than this fraction.
CONTAINER_IDLE_ALLOCATION_RATIO = 0.5
# Target: scale idle containers to this multiple of current usage (+ 30% buffer).
ACTIVE_SCALEDOWN_HEADROOM_RATIO = 1.5


def _resolve_physical_cpus(host_metrics: dict, fallback: int) -> int:
    """Returns host physical CPU count, ignoring missing/empty-fallback sentinel values."""
    raw = host_metrics.get("physical_cpus")
    if raw is None:
        return max(int(fallback), 1)
    if int(raw) == 1 and host_metrics.get("total_ram_mb", -1) == 0.0:
        return max(int(fallback), 1)
    return max(int(raw), 1)


def _round_to_step(val: int, step: int, floor_val: int, ceiling: int = None) -> int:
    """Rounds val up to step (or down if rounding up exceeds ceiling while staying >= floor_val)."""
    if step <= 1:
        return max(val, floor_val)
    up = ((val + step - 1) // step) * step
    if ceiling is not None and up > ceiling:
        down = (ceiling // step) * step
        if down >= floor_val:
            return down
    return up


def _align_vm_memory_mb(
    ram_mb: int, vm_config: dict, target_sockets: int, max_ram_ceiling: int = None
) -> int:
    """Aligns VM RAM to Proxmox DIMM/hugepages/NUMA step requirements when enabled."""
    val = int(ram_mb)
    if vm_config.get("hotplug_memory"):
        val = max(val, 1024)
        step = 512 if val <= 16384 else 1024
        return _round_to_step(val, step, 1024, max_ram_ceiling)
    if vm_config.get("hugepages"):
        hp_step = 1024 if str(vm_config["hugepages"]) == "1024" else 2
        step = math.lcm(hp_step, max(int(target_sockets), 1))
        return _round_to_step(val, step, 1024, max_ram_ceiling)
    if vm_config.get("numa") and target_sockets > 1:
        return _round_to_step(val, int(target_sockets), 1024, max_ram_ceiling)
    return val


class Scaler:
    def __init__(self, proxmox_client: ProxmoxClient):
        self.px = proxmox_client

        # Buffer percentages applied to the prediction to ensure we don't scale
        # too tightly to the absolute exact predicted Mb/Cpu, leaving overhead.
        self.ram_buffer_percent = 30.0
        self.cpu_buffer_percent = 20.0

        # Per-entity state for scale-down cooldowns and manual override grace periods.
        self._idle_cpu_cycles = {}
        self._idle_ram_cycles = {}
        self._last_seen_alloc = {}
        self._manual_override_until = {}

    def _check_manual_override(
        self,
        key: str,
        entity_type: str,
        entity_id: str,
        alloc_cpus: int,
        alloc_ram_mb: float,
    ) -> bool:
        """
        Detects when an administrator manually raised an entity's CPU or RAM
        outside the autoscaler and enters a grace period so we do not immediately
        revert the manual change.
        """
        now = time.time()
        prev = self._last_seen_alloc.get(key)
        if prev is not None and (
            alloc_cpus > prev[0] or alloc_ram_mb > prev[1] + 32
        ):
            self._manual_override_until[key] = now + config.MANUAL_OVERRIDE_GRACE_SECONDS
            self._idle_cpu_cycles[key] = 0
            self._idle_ram_cycles[key] = 0
            logger.info(
                f"[{entity_type} {entity_id}] Manual allocation increase detected "
                f"({prev[0]}→{alloc_cpus} cores, {prev[1]:.0f}→{alloc_ram_mb:.0f} MB). "
                f"Holding scale-downs for {config.MANUAL_OVERRIDE_GRACE_SECONDS}s."
            )
        self._last_seen_alloc[key] = (alloc_cpus, alloc_ram_mb)
        return now < self._manual_override_until.get(key, 0.0)

    def _compute_desired_cpus(
        self,
        key: str,
        predicted: dict,
        current_metrics: dict,
        baseline: dict,
        physical_cpus: int,
        in_override_grace: bool,
    ) -> tuple:
        """
        Computes desired CPU cores using smoothed/blended demand, preventing low
        ML forecasts from vetoing real CPU spikes and requiring sustained idle
        confirmation + post-drop saturation projection before removing a core.
        """
        alloc_cpus = int(current_metrics["allocated_cpus"])
        smoothed_cpu = predicted.get("smoothed_cpu_percent", predicted["cpu_percent"])
        blended_cpu = 0.6 * smoothed_cpu + 0.4 * predicted["cpu_percent"]
        # Never let a stale/under-predicting ML model block a real sustained CPU spike
        effective_up_cpu = max(smoothed_cpu, blended_cpu)

        desired_cpus = alloc_cpus
        if effective_up_cpu > 85.0:
            overshoot = effective_up_cpu - 85.0
            cores_to_add = max(1, int(overshoot / 15))
            desired_cpus += cores_to_add
            self._idle_cpu_cycles[key] = 0
        else:
            idle_now = (
                blended_cpu < 25.0
                and smoothed_cpu < 25.0
                and current_metrics["cpu_percent"] < 25.0
            )
            peak_observed_cpu = max(
                blended_cpu, smoothed_cpu, current_metrics["cpu_percent"]
            )
            projected_after_drop = (
                peak_observed_cpu * alloc_cpus / max(alloc_cpus - 1, 1)
            )
            if (
                idle_now
                and alloc_cpus > baseline["min_cpus"]
                and alloc_cpus > 1
                and projected_after_drop < 50.0
                and not in_override_grace
            ):
                self._idle_cpu_cycles[key] = self._idle_cpu_cycles.get(key, 0) + 1
                if self._idle_cpu_cycles[key] >= max(1, config.SCALE_DOWN_COOLDOWN_CYCLES):
                    desired_cpus = max(1, alloc_cpus - 1)
            else:
                self._idle_cpu_cycles[key] = 0

        desired_cpus = min(desired_cpus, physical_cpus)
        return desired_cpus, blended_cpu, smoothed_cpu

    def _compute_target_swap(self, entity_id: str, predicted: dict, swap_used: float) -> int:
        """Computes target swap cap (only used when LXC_MANAGE_SWAP is enabled)."""
        if config.LXC_TARGET_SWAP_MB == -1:
            peak_swap = max(
                predicted.get("predicted_swap_mb", 0.0),
                predicted.get("recent_peak_swap", 0.0),
            )
            target_swap = max(
                int(peak_swap * (1 + self.ram_buffer_percent / 100.0)),
                config.LXC_MIN_SWAP_MB,
            )
        else:
            target_swap = max(config.LXC_TARGET_SWAP_MB, config.LXC_MIN_SWAP_MB)

        if swap_used > 5:
            safe_floor = max(config.LXC_MIN_SWAP_MB, int(swap_used * 1.5) + 64)
            if target_swap < safe_floor:
                logger.debug(
                    f"[LXC {entity_id}] Raising target swap from {target_swap} MB "
                    f"to safe headroom floor {safe_floor} MB."
                )
                target_swap = safe_floor
        return target_swap

    def _apply_capacity_guards(  # pylint: disable=unused-argument
        self,
        entity_type: str,
        entity_id: str,
        target_cpus: int,
        target_ram: int,
        current_metrics: dict,
        baseline: dict,
        host_metrics: dict,
    ) -> tuple:
        """Enforces physical host limits, live free-RAM reserve, and overcommit budgets."""
        alloc_cpus = int(current_metrics["allocated_cpus"])
        alloc_ram_mb = float(current_metrics["allocated_ram_mb"])
        physical_cpus = _resolve_physical_cpus(host_metrics, max(alloc_cpus, target_cpus))
        total_ram_mb = host_metrics.get("total_ram_mb", 0.0)
        host_ram_pct = host_metrics.get("ram_percent", 0.0)
        host_cpu_pct = host_metrics["cpu_percent"]
        effective_host_swap_pct = host_metrics.get(
            "disk_swap_percent", host_metrics.get("swap_percent", 0.0)
        )

        safe_cpu_limit = min(config.MAX_HOST_CPU_ALLOCATION_PERCENT, 95.0)
        safe_ram_limit = min(config.MAX_HOST_RAM_ALLOCATION_PERCENT, 95.0)
        safe_swap_limit = min(config.MAX_HOST_SWAP_USAGE_PERCENT, 95.0)

        if effective_host_swap_pct > safe_swap_limit and (
            target_cpus > alloc_cpus or target_ram > alloc_ram_mb
        ):
            logger.warning(
                f"[{entity_type} {entity_id}] SAFETY CAP: Cannot scale up. Host Node disk swap "
                f"is over threshold ({effective_host_swap_pct:.1f}% > {safe_swap_limit}%)."
            )
            target_cpus = min(target_cpus, alloc_cpus)
            target_ram = min(target_ram, int(alloc_ram_mb))

        if host_cpu_pct > safe_cpu_limit and target_cpus > alloc_cpus:
            logger.warning(
                f"[{entity_type} {entity_id}] SAFETY CAP: Cannot scale CPU up. Host Node CPU is over "
                f"threshold ({host_cpu_pct:.1f}% > {safe_cpu_limit}%)."
            )
            target_cpus = alloc_cpus

        if host_ram_pct > safe_ram_limit and target_ram > alloc_ram_mb:
            logger.warning(
                f"[{entity_type} {entity_id}] SAFETY CAP: Cannot scale RAM up. Host Node RAM is over "
                f"threshold ({host_ram_pct:.1f}% > {safe_ram_limit}%)."
            )
            target_ram = min(target_ram, int(alloc_ram_mb))

        if total_ram_mb > 0 and target_ram > alloc_ram_mb:
            reserved_mb = total_ram_mb * (config.HOST_RAM_RESERVE_PERCENT / 100.0)
            single_entity_max_ram = max(int(alloc_ram_mb), int(total_ram_mb - reserved_mb))
            if target_ram > single_entity_max_ram:
                logger.warning(
                    f"[{entity_type} {entity_id}] SINGLE-ENTITY RAM CAP: Scaling to {target_ram} MB "
                    f"exceeds physical usable RAM ({single_entity_max_ram} MB after "
                    f"{config.HOST_RAM_RESERVE_PERCENT:.0f}% reserve). Clamping to {single_entity_max_ram} MB."
                )
                target_ram = single_entity_max_ram

            host_free_mb = total_ram_mb * (1.0 - host_ram_pct / 100.0)
            cycle_ram_used = float(host_metrics.get("_cycle_ram_allocated_mb", 0.0))
            available_for_scale = host_free_mb - reserved_mb - cycle_ram_used
            if available_for_scale <= 0:
                logger.warning(
                    f"[{entity_type} {entity_id}] AVAILABLE-RAM CAP: No headroom left after "
                    f"{config.HOST_RAM_RESERVE_PERCENT:.0f}% reserve ({reserved_mb:.0f} MB). "
                    "Blocking scale-up."
                )
                target_ram = int(alloc_ram_mb)
            else:
                ram_ceiling_mb = max(
                    int(alloc_ram_mb),
                    int(alloc_ram_mb + available_for_scale),
                )
                target_ram = min(target_ram, ram_ceiling_mb)

        use_all = (
            config.INCLUDE_STOPPED_IN_CAPACITY_GUARD
            or "running_committed_cpus" not in host_metrics
        )
        cap_cpus = (
            host_metrics.get("committed_cpus", 0)
            if use_all
            else host_metrics.get("running_committed_cpus", 0)
        )
        cap_ram = (
            host_metrics.get("committed_ram_mb", 0.0)
            if use_all
            else host_metrics.get("running_committed_ram_mb", 0.0)
        )

        if total_ram_mb > 0 and cap_cpus > 0 and config.MAX_CPU_OVERCOMMIT_RATIO > 0:
            cpu_delta = target_cpus - alloc_cpus
            if cpu_delta > 0:
                if config.MAX_CPU_OVERCOMMIT_RATIO <= 1.0:
                    max_committable_cpus = int(
                        physical_cpus * min(config.MAX_CPU_OVERCOMMIT_RATIO, safe_cpu_limit / 100.0)
                    )
                else:
                    max_committable_cpus = max(
                        physical_cpus, int(physical_cpus * config.MAX_CPU_OVERCOMMIT_RATIO)
                    )
                projected_committed_cpus = cap_cpus + cpu_delta
                if projected_committed_cpus > max_committable_cpus:
                    available_cpu_budget = max(0, max_committable_cpus - cap_cpus)
                    clamped_cpus = max(
                        alloc_cpus,
                        min(alloc_cpus + available_cpu_budget, target_cpus),
                    )
                    if clamped_cpus < target_cpus:
                        logger.warning(
                            f"[{entity_type} {entity_id}] WORST-CASE CPU CAP: "
                            f"Scaling to {target_cpus} cores would push committed "
                            f"to {projected_committed_cpus} (budget: {max_committable_cpus} "
                            f"of {physical_cpus} physical). Clamping to {clamped_cpus}."
                        )
                        target_cpus = clamped_cpus

        if total_ram_mb > 0 and cap_ram > 0 and config.MAX_RAM_OVERCOMMIT_RATIO > 0:
            ram_delta = target_ram - alloc_ram_mb
            if ram_delta > 0:
                reserved_mb = total_ram_mb * (config.HOST_RAM_RESERVE_PERCENT / 100.0)
                max_committable_ram = (
                    (total_ram_mb - reserved_mb) * config.MAX_RAM_OVERCOMMIT_RATIO
                )
                projected_committed_ram = cap_ram + ram_delta
                if projected_committed_ram > max_committable_ram:
                    available_ram_budget = max(0.0, max_committable_ram - cap_ram)
                    ram_ceiling_mb = max(
                        int(alloc_ram_mb),
                        min(int(alloc_ram_mb + available_ram_budget), target_ram),
                    )
                    if ram_ceiling_mb < target_ram:
                        logger.warning(
                            f"[{entity_type} {entity_id}] WORST-CASE RAM CAP: "
                            f"Scaling to {target_ram} MB would push committed "
                            f"to {projected_committed_ram:.0f} MB "
                            f"(budget: {max_committable_ram:.0f} MB, "
                            f"reserve: {reserved_mb:.0f} MB of {total_ram_mb:.0f} MB total). "
                            f"Clamping to {ram_ceiling_mb} MB."
                        )
                        target_ram = ram_ceiling_mb

        target_cpus = max(1, min(target_cpus, physical_cpus))
        return target_cpus, target_ram

    def evaluate_and_scale(
        self,
        entity_id: str,
        entity_type: str,
        baseline: dict,
        predicted: dict,
        current_metrics: dict,
        host_metrics: dict = None,
    ):
        """
        Evaluates predictions against max/min baselines and overall node health.
        Triggers a scaling action if requirements change.
        """
        if not current_metrics:
            logger.warning(
                f"[{entity_type} {entity_id}] No current metrics to base scaling on. Skipping."
            )
            return

        if current_metrics.get("lock"):
            logger.debug(
                f"[{entity_type} {entity_id}] Entity is locked ({current_metrics['lock']}). Skipping."
            )
            return

        if host_metrics is None:
            host_metrics = self.px.get_host_usage()

        host_ram_pct = host_metrics.get("ram_percent", 0.0)
        safe_ram_limit = min(config.MAX_HOST_RAM_ALLOCATION_PERCENT, 95.0)
        alloc_cpus = int(current_metrics["allocated_cpus"])
        physical_cpus = _resolve_physical_cpus(
            host_metrics, max(alloc_cpus, int(baseline.get("max_cpus", alloc_cpus)))
        )
        alloc_ram_mb = float(current_metrics["allocated_ram_mb"])
        key = f"{entity_type}:{entity_id}"
        in_override_grace = self._check_manual_override(
            key, entity_type, entity_id, alloc_cpus, alloc_ram_mb
        )

        swap_used = current_metrics.get("swap_mb", 0.0) if entity_type == "LXC" else 0.0
        swap_alloc = (
            current_metrics.get("allocated_swap_mb", 0.0) if entity_type == "LXC" else 0.0
        )

        # 1. Calculate raw desired RAM from forecast, recent peak, and current usage.
        current_usage_mb = current_metrics.get("ram_usage_mb", 0.0)
        peak_ram_mb = max(
            predicted["ram_usage_mb"],
            predicted.get("recent_peak_ram", 0.0),
            current_usage_mb,
        )

        if swap_used > 5 and entity_type == "LXC":
            needed_for_swap = (current_usage_mb + swap_used) * 1.15
            if peak_ram_mb < needed_for_swap:
                logger.debug(
                    f"[{entity_type} {entity_id}] Boosting target RAM to {needed_for_swap:.0f} MB "
                    f"to allow natural reclaim of {swap_used:.0f} MB swap."
                )
                peak_ram_mb = needed_for_swap

        host_ram_pressure_ratio = min(host_ram_pct / max(safe_ram_limit, 1.0), 1.0)
        effective_ram_buffer = max(
            5.0, self.ram_buffer_percent * (1.0 - host_ram_pressure_ratio)
        )
        desired_ram_mb = peak_ram_mb * (1 + effective_ram_buffer / 100.0)

        desired_cpus, blended_cpu, smoothed_cpu = self._compute_desired_cpus(
            key, predicted, current_metrics, baseline, physical_cpus, in_override_grace
        )

        logger.debug(
            f"[{entity_type} {entity_id}] Analyzing... Current State: "
            f"{alloc_cpus} Cores, {alloc_ram_mb} MB RAM. "
            f"Predicted Need: {desired_cpus} Cores "
            f"(blended CPU: {blended_cpu:.1f}%, smoothed: {smoothed_cpu:.1f}%, "
            f"raw: {predicted['cpu_percent']:.1f}%), {predicted['ram_usage_mb']:.0f} MB RAM."
        )

        # 2. Bound against configured baselines
        system_floor = 64 if entity_type == "LXC" else 1024
        target_ram = max(
            baseline["min_ram_mb"],
            system_floor,
            min(int(desired_ram_mb), baseline["max_ram_mb"]),
        )

        if swap_used > 5 and entity_type == "LXC":
            target_ram = max(target_ram, int(current_usage_mb + swap_used + 128))
            if host_ram_pct < 95.0:
                target_ram = max(target_ram, int(alloc_ram_mb))
            target_ram = min(target_ram, baseline["max_ram_mb"])

        target_cpus = max(
            1,
            min(max(baseline["min_cpus"], min(desired_cpus, baseline["max_cpus"])), physical_cpus),
        )

        # Normal RAM scale-down cooldown + hysteresis + manual override protection
        if target_ram < alloc_ram_mb:
            ram_shrink_threshold = max(64, int(alloc_ram_mb * 0.10))
            if in_override_grace:
                target_ram = int(alloc_ram_mb)
                self._idle_ram_cycles[key] = 0
            elif (alloc_ram_mb - target_ram) >= ram_shrink_threshold:
                self._idle_ram_cycles[key] = self._idle_ram_cycles.get(key, 0) + 1
                if self._idle_ram_cycles[key] < max(1, config.SCALE_DOWN_COOLDOWN_CYCLES):
                    target_ram = int(alloc_ram_mb)
            else:
                self._idle_ram_cycles[key] = 0
                target_ram = int(alloc_ram_mb)
        else:
            self._idle_ram_cycles[key] = 0

        # 3. Physical node limits & committed overcommit guards
        target_cpus, target_ram = self._apply_capacity_guards(
            entity_type,
            entity_id,
            target_cpus,
            target_ram,
            current_metrics,
            baseline,
            host_metrics,
        )

        # 3b. Active host-pressure reclaim: bypasses normal cooldown when host RAM is high
        if (
            entity_type == "LXC"
            and host_ram_pct > HOST_RAM_ACTIVE_SCALEDOWN_THRESHOLD
            and (not in_override_grace or host_ram_pct >= 95.0)
        ):
            if (
                alloc_ram_mb > 0
                and current_usage_mb / alloc_ram_mb < CONTAINER_IDLE_ALLOCATION_RATIO
            ):
                reclaimed_target = max(
                    int(current_usage_mb * ACTIVE_SCALEDOWN_HEADROOM_RATIO),
                    baseline["min_ram_mb"],
                )
                if swap_used > 5:
                    reclaimed_target = max(
                        reclaimed_target, int(current_usage_mb + swap_used + 128)
                    )
                if reclaimed_target < alloc_ram_mb:
                    logger.warning(
                        f"[{entity_type} {entity_id}] HOST PRESSURE RECLAIM: Host RAM at "
                        f"{host_ram_pct:.1f}% (>{HOST_RAM_ACTIVE_SCALEDOWN_THRESHOLD:.0f}%). "
                        f"Container idle ({current_usage_mb:.0f}/{alloc_ram_mb:.0f} MB used). "
                        f"Actively reducing RAM to {reclaimed_target} MB to ease host pressure."
                    )
                    target_ram = reclaimed_target

        if entity_type == "LXC" and swap_used > 5:
            logger.debug(
                f"[LXC {entity_id}] Natural Reclaim active ({swap_used:.0f}/{swap_alloc:.0f} MB used)."
            )

        # 5. Swap cap management (opt-in only)
        if entity_type == "LXC" and config.LXC_MANAGE_SWAP:
            target_swap = self._compute_target_swap(entity_id, predicted, swap_used)
            swap_diff = abs(target_swap - swap_alloc)
            swap_changed = swap_diff >= 64
        else:
            target_swap = None
            swap_changed = False

        # 6. Apply changes if significantly different from current allocation
        ram_diff = abs(target_ram - alloc_ram_mb)
        if target_cpus != alloc_cpus or ram_diff >= 32 or swap_changed:
            cpu_action = (
                "UP"
                if target_cpus > alloc_cpus
                else ("DOWN" if target_cpus < alloc_cpus else "UNCHANGED")
            )
            ram_action = (
                "UP"
                if target_ram > alloc_ram_mb
                else ("DOWN" if target_ram < alloc_ram_mb else "UNCHANGED")
            )
            swap_desc = f"{target_swap} MB" if target_swap is not None else "untouched"

            logger.info(
                f"[{entity_type} {entity_id}] Scaling Required. "
                f"CPU: {cpu_action} to {target_cpus} (was {alloc_cpus}), "
                f"RAM: {ram_action} to {target_ram} MB (was {alloc_ram_mb} MB), "
                f"Swap: {swap_desc}"
            )

            if entity_type == "LXC":
                ok = self.px.update_lxc_resources(
                    entity_id, target_cpus, target_ram, swap_mb=target_swap
                )
            else:
                ok = self.px.update_vm_resources(entity_id, target_cpus, target_ram)

            if ok:
                self._last_seen_alloc[key] = (target_cpus, float(target_ram))
                if target_cpus < alloc_cpus:
                    self._idle_cpu_cycles[key] = 0
                if target_ram < alloc_ram_mb:
                    self._idle_ram_cycles[key] = 0

                self._consume_committed_budget(
                    host_metrics,
                    target_cpus - alloc_cpus,
                    target_ram - alloc_ram_mb,
                )

            if entity_type == "LXC" and ok:
                trigger = (
                    "host_pressure"
                    if host_ram_pct > HOST_RAM_ACTIVE_SCALEDOWN_THRESHOLD
                    else "prediction"
                )
                try:
                    storage.log_scale_event(
                        entity_id=entity_id,
                        entity_type="LXC",
                        cpus_before=alloc_cpus,
                        cpus_after=target_cpus,
                        ram_before_mb=alloc_ram_mb,
                        ram_after_mb=target_ram,
                        trigger=trigger,
                        swap_before_mb=float(swap_alloc),
                        swap_after_mb=float(
                            target_swap if target_swap is not None else swap_alloc
                        ),
                    )
                except Exception as log_err:
                    logger.debug(f"[LXC {entity_id}] Scale event log failed: {log_err}")
        else:
            logger.debug(
                f"[{entity_type} {entity_id}] Resources adequate, no significant scaling required."
            )

    @staticmethod
    def _consume_committed_budget(host_metrics: dict, cpu_delta: float, ram_delta_mb: float):
        """
        Reflects a successful resize in the shared per-cycle committed totals so the
        next entity evaluated in the same cycle cannot spend the same headroom.
        """
        for cpu_key in ("committed_cpus", "running_committed_cpus"):
            if cpu_key in host_metrics:
                host_metrics[cpu_key] += cpu_delta
        for ram_key in ("committed_ram_mb", "running_committed_ram_mb"):
            if ram_key in host_metrics:
                host_metrics[ram_key] += ram_delta_mb
        if ram_delta_mb > 0:
            host_metrics["_cycle_ram_allocated_mb"] = (
                float(host_metrics.get("_cycle_ram_allocated_mb", 0.0)) + float(ram_delta_mb)
            )

    def apply_vm_pending_config(
        self,
        vm_id: str,
        baseline: dict,
        predicted: dict,
        current_metrics: dict,
        rolling_peaks: dict,
        host_metrics: dict = None,
    ):
        """
        Computes the optimal CPU / RAM sizing for a VM using a blended 14-day
        statistic from the telemetry log plus safety headroom, then writes that
        as a *pending* Proxmox config entry. The change takes effect on the next
        reboot — no live hotplug is ever attempted.
        """
        if not current_metrics:
            logger.warning(f"[VM {vm_id}] No current metrics. Skipping pending config.")
            return

        if current_metrics.get("lock"):
            logger.debug(
                f"[VM {vm_id}] VM is locked ({current_metrics['lock']}). Skipping pending config."
            )
            return

        sample_count = rolling_peaks.get("sample_count", 0)
        alloc_cpus = current_metrics["allocated_cpus"]
        alloc_ram_mb = current_metrics["allocated_ram_mb"]

        if host_metrics is None:
            host_metrics = self.px.get_host_usage()
        physical_cpus = _resolve_physical_cpus(
            host_metrics, max(int(alloc_cpus), int(baseline.get("max_cpus", alloc_cpus)))
        )

        if hasattr(self.px, "get_vm_config"):
            current_config = self.px.get_vm_config(vm_id) or {}
        else:
            current_config = {}
        config_ram_mb = current_config.get("ram_mb", alloc_ram_mb)

        if sample_count > 0:
            p95_cpu = rolling_peaks.get("p95_cpu_pct", rolling_peaks["peak_cpu_pct"])
            avg_cpu = rolling_peaks.get("avg_cpu_pct", rolling_peaks["peak_cpu_pct"])
            peak_cpu = rolling_peaks["peak_cpu_pct"]
            cpu_basis = 0.50 * p95_cpu + 0.30 * avg_cpu + 0.20 * peak_cpu

            peak_ram_mb = rolling_peaks["peak_ram_mb"]
            source_label = (
                f"{sample_count} telemetry samples "
                f"(P95={p95_cpu:.1f}%, avg={avg_cpu:.1f}%, peak={peak_cpu:.1f}%)"
            )
        else:
            smoothed = predicted.get("smoothed_cpu_percent", None)
            avg_pred = predicted.get("recent_avg_cpu", None)
            raw_peak = max(predicted["cpu_percent"], predicted.get("recent_peak_cpu", 0.0))

            if smoothed is not None and avg_pred is not None:
                cpu_basis = 0.50 * smoothed + 0.30 * avg_pred + 0.20 * raw_peak
            else:
                cpu_basis = raw_peak

            peak_ram_mb = max(
                predicted["ram_usage_mb"],
                predicted.get("recent_peak_ram", 0.0),
            )
            source_label = "ML prediction (no log data yet)"

        logger.debug(
            f"[VM {vm_id}] CPU basis for sizing: {cpu_basis:.1f}% "
            f"({source_label}). Host physical CPUs: {physical_cpus}."
        )

        # Apply RAM headroom above peak
        headroom = 1 + self.ram_buffer_percent / 100.0
        target_ram = int(peak_ram_mb * headroom)
        target_ram = max(target_ram, 1024)
        target_ram = max(target_ram, baseline["min_ram_mb"])
        target_ram = min(target_ram, baseline["max_ram_mb"])

        config_balloon = int(current_config.get("balloon", 0) or 0)
        if config_balloon > 0:
            target_ram = max(target_ram, config_balloon)

        config_sockets = current_config.get("sockets", 1)
        config_cores = current_config.get("cores", alloc_cpus)

        if current_config.get("has_custom_numa"):
            logger.warning(
                f"[VM {vm_id}] Custom numaX topology detected; keeping RAM at {config_ram_mb} MB."
            )
            target_ram = int(config_ram_mb)

        # Size CPU from the LIVE running vCPU count that actually produced cpu_basis,
        # NEVER from pending config_cores (feeding pending back in causes self-escalation).
        active_cores = current_config.get("active_cores")
        active_sockets = current_config.get("active_sockets")
        if active_cores is not None and active_sockets is not None:
            base_vcpus = max(int(active_cores) * int(active_sockets), 1)
        else:
            base_vcpus = max(int(alloc_cpus), 1)

        effective_cpu_pct = min(cpu_basis, 100.0)
        needed_cores = max(
            1,
            math.ceil((effective_cpu_pct / 100.0) * base_vcpus * (1 + self.cpu_buffer_percent / 100.0)),
        )

        step_capped = min(needed_cores, base_vcpus + 2)
        if step_capped < needed_cores:
            logger.debug(
                f"[VM {vm_id}] Step cap applied: needed {needed_cores} cores "
                f"but limiting to base_vcpus ({base_vcpus}) + 2 = {step_capped}."
            )
        needed_cores = step_capped

        target_cpus = max(
            1,
            min(max(baseline["min_cpus"], min(needed_cores, baseline["max_cpus"])), physical_cpus),
        )
        if needed_cores > physical_cpus:
            logger.warning(
                f"[VM {vm_id}] CPU ceiling enforced: needed {needed_cores} cores "
                f"but host only has {physical_cpus} physical CPUs. Clamping to {target_cpus}."
            )

        target_sockets = 1

        guard_current = {
            "allocated_cpus": int(config_cores),
            "allocated_ram_mb": float(config_ram_mb),
        }
        target_cpus, target_ram = self._apply_capacity_guards(
            "VM", vm_id, target_cpus, target_ram, guard_current, baseline, host_metrics
        )
        if config_balloon > 0:
            target_ram = max(target_ram, min(config_balloon, int(config_ram_mb)))

        total_ram_mb = host_metrics.get("total_ram_mb", 0.0)
        max_ram_ceiling = (
            int(total_ram_mb * (1.0 - config.HOST_RAM_RESERVE_PERCENT / 100.0))
            if total_ram_mb > 0
            else None
        )
        if not current_config.get("has_custom_numa"):
            target_ram = _align_vm_memory_mb(
                target_ram, current_config, target_sockets, max_ram_ceiling=max_ram_ceiling
            )

        ram_delta_pct = abs(target_ram - config_ram_mb) / max(config_ram_mb, 1) * 100
        cpu_changed = (target_cpus != config_cores) or (target_sockets != config_sockets)

        if ram_delta_pct < 5.0 and not cpu_changed:
            logger.debug(
                f"[VM {vm_id}] Pending config unchanged "
                f"(delta {ram_delta_pct:.1f}% RAM, CPU same). Skipping write."
            )
            return

        logger.info(
            f"[VM {vm_id}] PENDING CONFIG (applies on next reboot): "
            f"{target_cpus} CPUs/cores (was {config_cores}), "
            f"{target_sockets} sockets (was {config_sockets}), "
            f"{target_ram} MB RAM (was {config_ram_mb:.0f} MB). "
            f"Basis: {source_label} — "
            f"blended cpu_basis {cpu_basis:.1f}% + {self.cpu_buffer_percent:.0f}% buffer, "
            f"14-day peak RAM {peak_ram_mb:.0f} MB + {self.ram_buffer_percent:.0f}% headroom."
        )
        needs_sockets_fix = config_sockets != target_sockets
        ok = self.px.update_vm_resources(
            vm_id, target_cpus, target_ram,
            sockets=target_sockets if needs_sockets_fix else None,
        )
        if not ok:
            return
        self._consume_committed_budget(
            host_metrics, target_cpus - config_cores, target_ram - config_ram_mb
        )
        try:
            storage.log_scale_event(
                entity_id=vm_id,
                entity_type="VM",
                cpus_before=float(alloc_cpus),
                cpus_after=float(target_cpus),
                ram_before_mb=float(alloc_ram_mb),
                ram_after_mb=float(target_ram),
                trigger="vm_pending_config",
            )
        except Exception as log_err:
            logger.debug(f"[VM {vm_id}] Scale event log failed: {log_err}")
