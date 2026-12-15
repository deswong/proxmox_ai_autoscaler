import logging
import socket
import time
from proxmoxer import ProxmoxAPI
import urllib3
from config import (
    PROXMOX_HOST,
    PROXMOX_USER,
    PROXMOX_TOKEN_ID,
    PROXMOX_TOKEN_SECRET,
    NODE_NAME,
    SWAP_STEP_REDUCTION_MB,
    SWAP_DRAIN_MB,
)

# Suppress insecure request warnings if Proxmox uses self-signed certs
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger("proxmox_api")


class ProxmoxClient:
    def __init__(self):
        self._last_raw_lxcs = None
        self._last_raw_vms = None
        self._last_raw_ts = 0.0
        self._physical_cpus = None
        try:
            self.proxmox = ProxmoxAPI(
                PROXMOX_HOST,
                user=PROXMOX_USER,
                token_name=PROXMOX_TOKEN_ID,
                token_value=PROXMOX_TOKEN_SECRET,
                verify_ssl=False,
                timeout=30,
            )
            self.node = self.proxmox.nodes(NODE_NAME)
            logger.info(
                f"Successfully connected to Proxmox node {NODE_NAME} at {PROXMOX_HOST}"
            )
        except Exception as e:
            logger.error(f"Failed to connect to Proxmox API: {e}")
            self.proxmox = None

    @staticmethod
    def _is_lock_error(err: Exception) -> bool:
        """Returns True when Proxmox rejected an operation because the guest is locked."""
        return "is locked" in str(err).lower()

    @staticmethod
    def _parse_memory_mb(raw, default: int = 512) -> int:
        """Parses Proxmox memory config values (int, numeric string, or PVE9 property string)."""
        result = default
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            result = int(raw)
        elif raw is not None and not isinstance(raw, bool):
            text = str(raw).strip()
            if text.isdigit():
                result = int(text)
            elif text:
                for part in text.split(","):
                    part = part.strip()
                    if part.startswith("current="):
                        val = part.split("=", 1)[1].strip()
                        if val.isdigit():
                            result = int(val)
                            break
                    elif "=" not in part and part.isdigit():
                        result = int(part)
                        break
        return result

    @staticmethod
    def _read_local_disk_swap_percent(fallback_swap_percent: float) -> tuple:
        """
        When running directly on the target Proxmox node, inspects /proc/swaps
        to distinguish physical disk swap from compressed in-RAM zram swap.
        Returns (disk_swap_percent, zram_active).
        """
        is_local = (
            PROXMOX_HOST in ("127.0.0.1", "localhost")
            or socket.gethostname() == NODE_NAME
        )
        if not is_local:
            return float(fallback_swap_percent), False

        try:
            disk_total_kb = 0
            disk_used_kb = 0
            zram_active = False
            with open("/proc/swaps", "r", encoding="utf-8") as f:
                lines = f.readlines()[1:]  # skip header
            for line in lines:
                parts = line.split()
                if len(parts) < 4:
                    continue
                device, _, size_kb, used_kb = parts[0], parts[1], int(parts[2]), int(parts[3])
                if device.startswith("/dev/zram"):
                    zram_active = True
                else:
                    disk_total_kb += size_kb
                    disk_used_kb += used_kb
            disk_swap_pct = (disk_used_kb / disk_total_kb * 100.0) if disk_total_kb > 0 else 0.0
            return float(disk_swap_pct), zram_active
        except Exception:
            return float(fallback_swap_percent), False

    def get_host_usage(self) -> dict:
        """
        Fetches CPU, RAM, swap, load averages, KSM activity, and physical CPU
        count from the host node. All data from a single node.status.get() call.
        """
        _empty = {
            "cpu_percent": 0.0, "ram_percent": 0.0, "swap_percent": 0.0,
            "disk_swap_percent": 0.0, "zram_active": False,
            "total_ram_mb": 0.0, "physical_cpus": 1,
            "load_avg_1m": 0.0, "load_avg_5m": 0.0, "ksm_sharing_mb": 0.0,
        }
        if not self.proxmox:
            return _empty

        try:
            status = self.node.status.get()

            # memory
            mem_total = status.get("memory", {}).get("total", 0)
            mem_used = status.get("memory", {}).get("used", 0)
            ram_percent = (mem_used / mem_total * 100) if mem_total > 0 else 0

            # cpu
            cpu_percent = status.get("cpu", 0) * 100

            # swap
            swap_total = status.get("swap", {}).get("total", 0)
            swap_used = status.get("swap", {}).get("used", 0)
            swap_percent = (swap_used / swap_total * 100) if swap_total > 0 else 0
            disk_swap_percent, zram_active = self._read_local_disk_swap_percent(swap_percent)

            # load averages (1-min, 5-min) — list of strings
            loadavg = status.get("loadavg", ["0", "0", "0"])
            load_1m = float(loadavg[0]) if len(loadavg) > 0 else 0.0
            load_5m = float(loadavg[1]) if len(loadavg) > 1 else 0.0

            # KSM — bytes of memory currently shared by Kernel Same-Page Merging
            ksm_sharing_mb = float(
                status.get("ksm", {}).get("shared", 0) / (1024 * 1024)
            )

            # Physical CPU count for overcommit ratio computation
            physical_cpus = int(status.get("cpuinfo", {}).get("cpus", 1)) or 1
            self._physical_cpus = physical_cpus

            return {
                "cpu_percent": float(cpu_percent),
                "ram_percent": float(ram_percent),
                "swap_percent": float(swap_percent),
                "disk_swap_percent": float(disk_swap_percent),
                "zram_active": zram_active,
                "total_ram_mb": float(mem_total / (1024 * 1024)),
                "physical_cpus": physical_cpus,
                "load_avg_1m": load_1m,
                "load_avg_5m": load_5m,
                "ksm_sharing_mb": ksm_sharing_mb,
            }
        except Exception as e:
            logger.error(f"Failed to fetch host usage: {e}")
            return _empty


    def update_lxc_resources(self, lxc_id: str, cpus: int, ram_mb: int, swap_mb: int = None):
        """Updates the CPU cores, RAM allocation, and optionally swap cap of a running LXC."""
        if not self.proxmox:
            return False

        if int(cpus) < 1 or int(ram_mb) < 16 or (swap_mb is not None and int(swap_mb) < 0):
            logger.error(
                f"[LXC {lxc_id}] Refusing invalid resource config: "
                f"cpus={cpus}, ram_mb={ram_mb}, swap_mb={swap_mb}"
            )
            return False

        max_retries = 3
        kwargs = {"cores": int(cpus), "memory": int(ram_mb)}
        if swap_mb is not None:
            kwargs["swap"] = int(swap_mb)

        for attempt in range(max_retries):
            try:
                # Proxmox config API expects memory and swap in MB
                self.node.lxc(lxc_id).config.put(**kwargs)
                logger.info(
                    f"[LXC {lxc_id}] Successfully hotplugged resources: {cpus} cores, {ram_mb} MB RAM"
                )
                return True
            except Exception as e:
                if self._is_lock_error(e):
                    logger.warning(
                        f"[LXC {lxc_id}] Skipping update: container is locked ({e})"
                    )
                    return False
                logger.error(
                    f"Failed to update resources for LXC {lxc_id} (Attempt {attempt + 1}/{max_retries}): {e}"
                )
                if attempt < max_retries - 1:
                    time.sleep(2**attempt)
                else:
                    return False

    def flush_lxc_swap(self, lxc_id: str) -> bool:
        """
        DEPRECATED: No longer invoked by Scaler (tightening cgroup v2 memory.swap.max
        cannot force swapped pages back into RAM). Retained for backward compatibility.

        Nudges the LXC swap cap down by one step (SWAP_STEP_REDUCTION_MB) to create
        gentle cgroup back-pressure, encouraging the kernel to page active swap blocks
        back into RAM without forcing a hard synchronous reclaim.

        Safety constraint: the cap is never lowered below current swap usage + 32 MB,
        preventing the cgroup wall from dropping below live usage (which would cause
        a stalling kernel reclaim and I/O spike).

        This is safe to call every polling cycle; once swap usage drops below the
        target, the method becomes a no-op and normal auto-sizing takes over.
        """
        if not self.proxmox:
            return False

        try:
            config = self.node.lxc(lxc_id).config.get()
            current_swap_cap = int(config.get("swap", 0))

            # Nothing to drain if already at the drain floor
            if current_swap_cap <= SWAP_DRAIN_MB:
                return False

            # Read live swap usage from the status endpoint (more current than bulk list)
            try:
                status = self.node.lxc(lxc_id).status.current.get()
                live_swap_used_mb = int(status.get("swap", 0)) // (1024 * 1024)
            except Exception:
                # Fall back to config-only path — skip if we can't read live usage safely
                logger.debug(f"[LXC {lxc_id}] Swap flush: could not read live swap status, skipping.")
                return False

            # Hard floor: never go below usage + 32 MB (prevents synchronous kernel stall)
            safe_floor_mb = max(live_swap_used_mb + 32, SWAP_DRAIN_MB)
            new_swap_cap = max(current_swap_cap - SWAP_STEP_REDUCTION_MB, safe_floor_mb)

            if new_swap_cap >= current_swap_cap:
                # Already at or below the safe floor — nothing to reduce
                logger.debug(
                    f"[LXC {lxc_id}] Swap flush: cap already at safe floor "
                    f"({current_swap_cap} MB, usage {live_swap_used_mb} MB). Skipping."
                )
                return False

            self.node.lxc(lxc_id).config.put(swap=new_swap_cap)
            logger.info(
                f"[LXC {lxc_id}] Swap flush step: cap {current_swap_cap} → {new_swap_cap} MB "
                f"(usage: {live_swap_used_mb} MB, floor: {safe_floor_mb} MB, "
                f"step: -{SWAP_STEP_REDUCTION_MB} MB)."
            )
            return True

        except Exception as e:
            logger.error(f"[LXC {lxc_id}] Swap flush failed: {e}")
            return False

    def get_lxc_rrd_history(self, lxc_id: str, timeframe: str = "hour") -> list:
        """
        Fetches the RRD historical graph data for an LXC.
        timeframe can be: hour, day, week, month, year.
        Returns a list of dicts: [{'time': UNIX_EPOCH, 'cpu': 0.05, 'mem': bytes, ...}]
        """
        if not self.proxmox:
            return []

        try:
            # Proxmox API returns an array of data points for the given timeframe.
            rrd_data = self.node.lxc(lxc_id).rrddata.get(timeframe=timeframe)
            return rrd_data
        except Exception as e:
            logger.error(f"Failed to fetch RRD history for LXC {lxc_id}: {e}")
            return []

    def get_all_lxc_ids(self) -> list:
        """
        Returns a list of all LXC IDs on the node, regardless of running status.
        """
        if not self.proxmox:
            return []

        try:
            lxcs = self.node.lxc.get()
            return [str(lxc["vmid"]) for lxc in lxcs]
        except Exception as e:
            logger.error(f"Failed to fetch LXC IDs from node {NODE_NAME}: {e}")
            return []

    def get_entity_notes(self, entity_id: str, entity_type: str):
        """
        Retrieves the 'description' field (Notes in UI) for an LXC or VM.

        Returns "" when the entity has no notes, or None when the notes could
        not be read. Callers MUST NOT write notes back after a None result —
        doing so would overwrite the user's existing notes.
        """
        if not self.proxmox:
            return None

        try:
            if entity_type == "LXC":
                config = self.node.lxc(entity_id).config.get()
            else:
                config = self.node.qemu(entity_id).config.get()

            return config.get("description", "")
        except Exception as e:
            logger.error(f"Failed to fetch notes for {entity_type} {entity_id}: {e}")
            return None

    def set_entity_notes(self, entity_id: str, entity_type: str, notes: str) -> bool:
        """
        Updates the 'description' field (Notes in UI) for an LXC or VM.
        """
        if not self.proxmox:
            return False

        try:
            if entity_type == "LXC":
                self.node.lxc(entity_id).config.put(description=notes)
            else:
                self.node.qemu(entity_id).config.put(description=notes)
            return True
        except Exception as e:
            if self._is_lock_error(e):
                logger.warning(
                    f"[{entity_type} {entity_id}] Skipping notes update: entity is locked ({e})"
                )
            else:
                logger.error(f"Failed to set notes for {entity_type} {entity_id}: {e}")
            return False

    def get_all_lxc_metrics(self) -> dict:
        """
        Returns a dictionary mapping LXC IDs to their parsed current telemetry.
        Eliminates the need to sequentially API ping every single LXC for baseline status.
        """
        if not self.proxmox:
            return {}

        try:
            lxcs = self.node.lxc.get()
            self._last_raw_lxcs = lxcs
            self._last_raw_ts = time.time()
            metrics_dict = {}
            for lxc in lxcs:
                if lxc.get("status") != "running":
                    continue

                vmid = str(lxc["vmid"])
                metrics_dict[vmid] = {
                    "cpu_percent": float(lxc.get("cpu", 0) * 100),
                    "ram_usage_mb": float(lxc.get("mem", 0) / (1024 * 1024)),
                    "allocated_cpus": int(lxc.get("cpus", 1)),
                    "allocated_ram_mb": float(lxc.get("maxmem", 0) / (1024 * 1024)),
                    "swap_mb": float(lxc.get("swap", 0) / (1024 * 1024)),
                    "allocated_swap_mb": float(lxc.get("maxswap", 0) / (1024 * 1024)),
                    "uptime": int(lxc.get("uptime", 0)),
                    "disk_read_bps": float(lxc.get("diskread", 0)),
                    "disk_write_bps": float(lxc.get("diskwrite", 0)),
                    "net_in_bps": float(lxc.get("netin", 0)),
                    "net_out_bps": float(lxc.get("netout", 0)),
                    "lock": lxc.get("lock"),
                }
            return metrics_dict
        except Exception as e:
            logger.error(
                f"Failed to fetch bulk telemetry for LXCs from node {NODE_NAME}: {e}"
            )
            return {}

    def update_vm_resources(
        self, vm_id: str, cpus: int, ram_mb: int, sockets: int = None
    ):
        """Updates the CPU cores, RAM allocation, and optionally sockets of a VM."""
        if not self.proxmox:
            return False

        if int(cpus) < 1 or int(ram_mb) < 16 or (sockets is not None and int(sockets) < 1):
            logger.error(
                f"[VM {vm_id}] Refusing invalid resource config: "
                f"cpus={cpus}, ram_mb={ram_mb}, sockets={sockets}"
            )
            return False

        max_retries = 3
        vm_cfg = self.get_vm_config(vm_id) or {}
        effective_sockets = (
            int(sockets)
            if sockets is not None
            else int(vm_cfg.get("sockets", 1) or 1)
        )
        total_vcpus = int(cpus) * effective_sockets

        physical_cpus = getattr(self, "_physical_cpus", None)
        if physical_cpus and total_vcpus > physical_cpus:
            logger.error(
                f"[VM {vm_id}] Refusing VM config: {total_vcpus} vCPUs "
                f"exceeds host physical_cpus ({physical_cpus})."
            )
            return False

        balloon = int(vm_cfg.get("balloon", 0) or 0)
        if balloon > 0 and int(ram_mb) < balloon:
            logger.warning(
                f"[VM {vm_id}] Clamping memory {ram_mb} MB up to balloon floor {balloon} MB."
            )
            ram_mb = balloon

        for attempt in range(max_retries):
            try:
                # Only write `vcpus` when CPU hotplug is active; otherwise let Proxmox
                # derive sockets * cores and clear any stale `vcpus` to prevent boot traps.
                kwargs = {"cores": int(cpus), "memory": int(ram_mb)}
                if sockets is not None:
                    kwargs["sockets"] = int(sockets)
                if vm_cfg.get("hotplug_cpu"):
                    kwargs["vcpus"] = total_vcpus
                elif vm_cfg.get("vcpus") is not None:
                    kwargs["delete"] = "vcpus"
                self.node.qemu(vm_id).config.put(**kwargs)
                log_msg = (
                    f"[VM {vm_id}] Successfully updated resources: "
                    f"{cpus} cores, {ram_mb} MB RAM, {total_vcpus} vcpus"
                )
                if sockets is not None:
                    log_msg += f", {sockets} sockets"
                logger.info(log_msg)
                return True
            except Exception as e:
                if self._is_lock_error(e):
                    logger.warning(
                        f"[VM {vm_id}] Skipping update: VM is locked ({e})"
                    )
                    return False
                logger.error(
                    f"Failed to update resources for VM {vm_id} (Attempt {attempt + 1}/{max_retries}): {e}"
                )
                if attempt < max_retries - 1:
                    time.sleep(2**attempt)
                else:
                    return False

    def get_vm_config(self, vm_id: str) -> dict:
        """
        Retrieves the exact configuration (CPU cores, RAM, sockets, balloon, hotplug, NUMA)
        of a VM, checking both active and pending settings to avoid redundant API write loops.
        """
        if not self.proxmox:
            return {}
        try:
            config = self.node.qemu(vm_id).config.get()
            active_cores = int(config.get("cores", 1))
            active_ram_mb = self._parse_memory_mb(config.get("memory", 512))
            active_sockets = int(config.get("sockets", 1))

            cpus = active_cores
            ram_mb = active_ram_mb
            sockets = active_sockets
            balloon = int(config.get("balloon", 0) or 0)
            hotplug = str(config.get("hotplug", "disk,network,usb"))
            numa = bool(int(config.get("numa", 0) or 0))
            has_custom_numa = any(
                bool(config.get(f"numa{i}")) for i in range(8)
            )
            hugepages = config.get("hugepages")
            vcpus = int(config["vcpus"]) if config.get("vcpus") else None

            # Query pending configuration changes if available
            try:
                pending_items = self.node.qemu(vm_id).pending.get()
                for item in pending_items:
                    key = item.get("key")
                    if key == "vcpus" and item.get("delete"):
                        vcpus = None
                    if key and key.startswith("numa") and len(key) == 5 and key[4].isdigit():
                        if item.get("delete"):
                            has_custom_numa = False
                        elif item.get("pending") is not None:
                            has_custom_numa = True
                    if "pending" in item and item["pending"] is not None:
                        pend = item["pending"]
                        if key == "cores":
                            cpus = int(pend)
                        elif key == "memory":
                            ram_mb = self._parse_memory_mb(pend, default=ram_mb)
                        elif key == "sockets":
                            sockets = int(pend)
                        elif key == "balloon":
                            balloon = int(pend or 0)
                        elif key == "hotplug":
                            hotplug = str(pend)
                        elif key == "numa":
                            numa = bool(int(pend or 0))
                        elif key == "hugepages":
                            hugepages = pend
                        elif key == "vcpus":
                            vcpus = int(pend) if pend else None
            except Exception as pending_err:
                logger.warning(
                    f"[VM {vm_id}] Could not query pending config "
                    f"(will use active config as baseline): {pending_err}"
                )

            hotplug_tokens = (
                set()
                if hotplug.strip() in ("", "0")
                else {t.strip().lower() for t in hotplug.split(",") if t.strip()}
            )
            return {
                "cores": cpus,       # cores per socket (from 'cores' or pending config key)
                "ram_mb": ram_mb,
                "sockets": sockets,
                "total_vcpus": cpus * sockets,
                "active_cores": active_cores,
                "active_ram_mb": active_ram_mb,
                "active_sockets": active_sockets,
                "active_total_vcpus": active_cores * active_sockets,
                "balloon": balloon,
                "hotplug": hotplug,
                "hotplug_cpu": "cpu" in hotplug_tokens,
                "hotplug_memory": "memory" in hotplug_tokens,
                "numa": numa,
                "has_custom_numa": has_custom_numa,
                "hugepages": hugepages,
                "vcpus": vcpus,
            }
        except Exception as e:
            logger.error(f"Failed to fetch config for VM {vm_id}: {e}")
            return {}

    def get_vm_rrd_history(self, vm_id: str, timeframe: str = "hour") -> list:
        """
        Fetches the RRD historical graph data for a VM.
        """
        if not self.proxmox:
            return []

        try:
            rrd_data = self.node.qemu(vm_id).rrddata.get(timeframe=timeframe)
            return rrd_data
        except Exception as e:
            logger.error(f"Failed to fetch RRD history for VM {vm_id}: {e}")
            return []

    def get_node_rrd_history(self, timeframe: str = "hour") -> list:
        """
        Fetches the RRD historical graph data for the host node itself.
        Returns a list of dicts with keys: time, cpu, memtotal, memused,
        swaptotal, swapused — used by the trainer to correlate host pressure
        with each container's training window.
        """
        if not self.proxmox:
            return []

        try:
            rrd_data = self.node.rrddata.get(timeframe=timeframe)
            return rrd_data
        except Exception as e:
            logger.error(f"Failed to fetch RRD history for host node: {e}")
            return []

    def get_all_vm_ids(self) -> list:
        """
        Returns a list of all VM IDs on the node, regardless of running status.
        """
        if not self.proxmox:
            return []

        try:
            vms = self.node.qemu.get()
            return [str(vm["vmid"]) for vm in vms]
        except Exception as e:
            logger.error(f"Failed to fetch VM IDs from node {NODE_NAME}: {e}")
            return []

    def get_all_committed_resources(self) -> dict:
        """
        Returns the total CPU cores and RAM *configured* across ALL LXCs and VMs
        on the node, regardless of whether they are currently running or stopped.

        This represents the worst-case scenario: if every entity were started
        simultaneously the host would need to service all of these allocations.
        The autoscaler uses this to ensure it never proposes a scale-up that would
        make the host unable to start all tenants at once.

        Returns:
            {
                "committed_cpus":     int    — sum of configured cores (all entities)
                "committed_ram_mb":   float  — sum of configured RAM MB (all entities)
                "total_entity_count": int    — total number of LXCs + VMs (any state)
                "stopped_entity_count": int  — entities not currently running
            }
        """
        _empty = {
            "committed_cpus": 0,
            "committed_ram_mb": 0.0,
            "running_committed_cpus": 0,
            "running_committed_ram_mb": 0.0,
            "total_entity_count": 0,
            "stopped_entity_count": 0,
        }
        if not self.proxmox:
            return _empty

        total_cpus = 0
        total_ram_mb = 0.0
        running_cpus = 0
        running_ram_mb = 0.0
        total_count = 0
        stopped_count = 0

        use_cache = (
            self._last_raw_lxcs is not None
            and self._last_raw_vms is not None
            and (time.time() - self._last_raw_ts) < 5.0
        )

        try:
            lxcs = self._last_raw_lxcs if use_cache else self.node.lxc.get()
            for lxc in lxcs:
                cpus = int(lxc.get("cpus", 0))
                ram_mb = float(lxc.get("maxmem", 0) / (1024 * 1024))
                total_cpus += cpus
                total_ram_mb += ram_mb
                total_count += 1
                if lxc.get("status") == "running":
                    running_cpus += cpus
                    running_ram_mb += ram_mb
                else:
                    stopped_count += 1
        except Exception as e:
            logger.error(f"Failed to fetch committed LXC resources: {e}")

        try:
            vms = self._last_raw_vms if use_cache else self.node.qemu.get()
            for vm in vms:
                cpus = int(vm.get("cpus", 0))
                ram_mb = float(vm.get("maxmem", 0) / (1024 * 1024))
                total_cpus += cpus
                total_ram_mb += ram_mb
                total_count += 1
                if vm.get("status") == "running":
                    running_cpus += cpus
                    running_ram_mb += ram_mb
                else:
                    stopped_count += 1
        except Exception as e:
            logger.error(f"Failed to fetch committed VM resources: {e}")

        return {
            "committed_cpus": total_cpus,
            "committed_ram_mb": total_ram_mb,
            "running_committed_cpus": running_cpus,
            "running_committed_ram_mb": running_ram_mb,
            "total_entity_count": total_count,
            "stopped_entity_count": stopped_count,
        }

    def get_all_vm_metrics(self) -> dict:
        """
        Returns a dictionary mapping VM IDs to their parsed current telemetry.
        """
        if not self.proxmox:
            return {}

        try:
            # Request full=1 so Proxmox reports guest-adjusted balloon `mem`
            # matching rrddata rather than host QEMU RSS (`memhost`).
            try:
                vms = self.node.qemu.get(full=1)
            except TypeError:
                vms = self.node.qemu.get()
            self._last_raw_vms = vms
            self._last_raw_ts = time.time()
            metrics_dict = {}
            for vm in vms:
                if vm.get("status") != "running":
                    continue

                vmid = str(vm["vmid"])
                metrics_dict[vmid] = {
                    "cpu_percent": float(vm.get("cpu", 0) * 100),
                    "ram_usage_mb": float(vm.get("mem", 0) / (1024 * 1024)),
                    "allocated_cpus": int(vm.get("cpus", 1)),
                    "allocated_ram_mb": float(vm.get("maxmem", 0) / (1024 * 1024)),
                    "uptime": int(vm.get("uptime", 0)),
                    "disk_read_bps": float(vm.get("diskread", 0)),
                    "disk_write_bps": float(vm.get("diskwrite", 0)),
                    "net_in_bps": float(vm.get("netin", 0)),
                    "net_out_bps": float(vm.get("netout", 0)),
                    "lock": vm.get("lock"),
                }
            return metrics_dict
        except Exception as e:
            logger.error(
                f"Failed to fetch bulk telemetry for VMs from node {NODE_NAME}: {e}"
            )
            return {}
