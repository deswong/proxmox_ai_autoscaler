import os
import re
import logging
import logging.handlers
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

LOG_FILE_PATH = "/var/log/proxmox_ai_autoscaler.log"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

logger = logging.getLogger("config")


def setup_file_logging():
    """
    Attaches a rotating file handler to the ROOT logger so that every module
    logger (main, scaler, proxmox_api, predictor, storage, ...) is captured.

    Only the long-running daemon should call this. The nightly trainer is run
    from cron with stdout/stderr already redirected into the same file, so
    attaching a handler there would duplicate every line.
    """
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    try:
        file_handler = logging.handlers.RotatingFileHandler(
            LOG_FILE_PATH, maxBytes=5 * 1024 * 1024, backupCount=3
        )
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        root.addHandler(file_handler)
    except PermissionError:
        logger.warning(
            f"Permission denied to write to {LOG_FILE_PATH}. Logging to console only "
            "until permissions are fixed by install script."
        )
    except Exception as e:
        logger.error(f"Failed to setup file logging at {LOG_FILE_PATH}: {e}")


# Proxmox Credentials
PROXMOX_HOST = os.getenv("PROXMOX_HOST", "127.0.0.1")
PROXMOX_USER = os.getenv("PROXMOX_USER", "root@pam")
PROXMOX_TOKEN_ID = os.getenv("PROXMOX_TOKEN_ID", "autoscaler")
PROXMOX_TOKEN_SECRET = os.getenv("PROXMOX_TOKEN_SECRET", "")
NODE_NAME = os.getenv("NODE_NAME", "pve")

# Scaling Settings
MAX_HOST_CPU_ALLOCATION_PERCENT = min(
    float(os.getenv("MAX_HOST_CPU_ALLOCATION_PERCENT", 85.0)), 95.0
)
MAX_HOST_RAM_ALLOCATION_PERCENT = min(
    float(os.getenv("MAX_HOST_RAM_ALLOCATION_PERCENT", 85.0)), 95.0
)
MAX_HOST_SWAP_USAGE_PERCENT = min(
    float(os.getenv("MAX_HOST_SWAP_USAGE_PERCENT", 20.0)), 95.0
)

# Swap cap applied to every managed LXC on each resource update.
# -1 = auto (ML-driven dynamic sizing per container, recommended default)
#  0 = disable swap entirely (only safe once models have sufficient data)
#  N = fixed swap cap in MB applied identically to every managed LXC
LXC_TARGET_SWAP_MB = int(os.getenv("LXC_TARGET_SWAP_MB", -1))

# Minimum swap cap in auto mode (-1). Prevents every LXC from being left
# completely swapless during the model cold-start period.
LXC_MIN_SWAP_MB = int(os.getenv("LXC_MIN_SWAP_MB", 256))

# Minimum percentage of total host RAM to always keep free (never allocated to containers).
# This permanent buffer covers the hypervisor OS itself and absorbs unexpected spikes
# across all tenants simultaneously. Applies as a hard ceiling on per-container scale-ups.
# Example: 15% on a 64 GB host reserves ~9.6 GB for the hypervisor at all times.
HOST_RAM_RESERVE_PERCENT = min(
    float(os.getenv("HOST_RAM_RESERVE_PERCENT", 15.0)), 50.0
)

# Overcommit & capacity guard settings
MAX_CPU_OVERCOMMIT_RATIO = float(os.getenv("MAX_CPU_OVERCOMMIT_RATIO", 4.0))
MAX_RAM_OVERCOMMIT_RATIO = float(os.getenv("MAX_RAM_OVERCOMMIT_RATIO", 1.5))
INCLUDE_STOPPED_IN_CAPACITY_GUARD = os.getenv(
    "INCLUDE_STOPPED_IN_CAPACITY_GUARD", "false"
).lower() in ("1", "true", "yes")

# Scaling stability & cadence
SCALE_DOWN_COOLDOWN_CYCLES = int(os.getenv("SCALE_DOWN_COOLDOWN_CYCLES", 15))
MANUAL_OVERRIDE_GRACE_SECONDS = int(os.getenv("MANUAL_OVERRIDE_GRACE_SECONDS", 3600))
VM_PENDING_CHECK_INTERVAL_CYCLES = int(
    os.getenv("VM_PENDING_CHECK_INTERVAL_CYCLES", 30)
)

# Opt-in LXC swap cap management (default off: Proxmox LXC RRD lacks swap telemetry,
# and tightening cgroup v2 memory.swap.max cannot force swap pages back into RAM).
LXC_MANAGE_SWAP = os.getenv("LXC_MANAGE_SWAP", "false").lower() in (
    "1",
    "true",
    "yes",
)

# LightGBM thread caps (avoid waking all host threads during inference / 3 AM backups)
LGB_INFERENCE_THREADS = int(os.getenv("LGB_INFERENCE_THREADS", 1))
LGB_TRAIN_THREADS = int(os.getenv("LGB_TRAIN_THREADS", 2))

# Flush active swap inside an LXC when its swap usage exceeds this
# percentage of its current swap cap. Only flushes when RAM headroom
# is sufficient to safely absorb the pages back.
SWAP_FLUSH_THRESHOLD_PERCENT = float(os.getenv("SWAP_FLUSH_THRESHOLD_PERCENT", 50.0))

# Minimal swap limit to keep the Proxmox UI active (avoids "N/A" status)
SWAP_DRAIN_MB = int(os.getenv("SWAP_DRAIN_MB", 8))

# Maximum amount of swap to reclaim per cycle (60s) during a flush.
# Prevents aggressive synchronous kernel reclaim from stalling the container.
SWAP_STEP_REDUCTION_MB = int(os.getenv("SWAP_STEP_REDUCTION_MB", 128))

# Training Settings
TRAINING_DAYS_LOOKBACK = int(os.getenv("TRAINING_DAYS_LOOKBACK", 7))

# Initial Baselines
INITIAL_LXC_CONFIGS = {}
INITIAL_VM_CONFIGS = {}

# Only keys of the form LXC_<numeric id> / VM_<numeric id> are entity baselines.
# Settings such as LXC_TARGET_SWAP_MB / LXC_MIN_SWAP_MB share the prefix and must
# not be parsed (they previously produced a spurious warning on every start).
_ENTITY_KEY_RE = re.compile(r"^(LXC|VM)_(\d+)$")

for key, value in os.environ.items():
    if _ENTITY_KEY_RE.match(key):
        try:
            parts = value.split(",")
            if len(parts) == 4:
                prefix, entity_id = key.split("_", 1)
                config_dict = {
                    "min_cpus": int(parts[0].strip()),
                    "min_ram_mb": int(parts[1].strip()),
                    "max_cpus": int(parts[2].strip()),
                    "max_ram_mb": int(parts[3].strip()),
                }
                if prefix == "LXC":
                    INITIAL_LXC_CONFIGS[entity_id] = config_dict
                else:
                    INITIAL_VM_CONFIGS[entity_id] = config_dict
            else:
                logger.warning(
                    f"Skipping {key}: Must have exactly 4 values (min_cpu, min_ram, max_cpu, max_ram)"
                )
        except Exception as e:
            logger.error(
                f"Failed to parse environment variable {key}={value}. Error: {e}"
            )

# Excluded Containers and VMs
# Comma-separated list of IDs to never autoscale
_excluded_lxc_str = os.getenv("EXCLUDED_LXCS", "")
EXCLUDED_LXCS = [x.strip() for x in _excluded_lxc_str.split(",") if x.strip()]

_excluded_vm_str = os.getenv("EXCLUDED_VMS", "")
EXCLUDED_VMS = [x.strip() for x in _excluded_vm_str.split(",") if x.strip()]

_raw_db_path = os.getenv("DATABASE_PATH", "autoscaler.db")
DATABASE_PATH = (
    _raw_db_path
    if os.path.isabs(_raw_db_path)
    else os.path.join(BASE_DIR, _raw_db_path)
)
_raw_models_dir = os.getenv("MODELS_DIR", "models")
MODELS_DIR = (
    _raw_models_dir
    if os.path.isabs(_raw_models_dir)
    else os.path.join(BASE_DIR, _raw_models_dir)
)
POLL_INTERVAL_SECONDS = 60
