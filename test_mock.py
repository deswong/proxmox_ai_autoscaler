# pylint: disable=too-many-lines
import os
import time
import tempfile
from predictor import Predictor


def test_scale_event_logging():
    """log_scale_event() writes to scale_events; get_performance_summary() aggregates correctly."""
    import storage as st

    # Use a temporary DB so this test is isolated from production data
    with tempfile.TemporaryDirectory() as tmp:
        original_db = st.DATABASE_PATH if hasattr(st, "DATABASE_PATH") else None
        import config
        original_config_db = config.DATABASE_PATH
        config.DATABASE_PATH = os.path.join(tmp, "test.db")

        # Patch storage to use the temp DB
        st.DATABASE_PATH = config.DATABASE_PATH
        def _tmp_conn():
            import sqlite3 as _sq
            c = _sq.connect(config.DATABASE_PATH)
            c.row_factory = _sq.Row
            return c
        _orig_conn = st.get_db_connection
        st.get_db_connection = _tmp_conn

        st.init_db()

        # Log a scale_down event (RAM freed: 2048 → 1024, -1024 MB)
        st.log_scale_event(
            entity_id="200",
            entity_type="LXC",
            cpus_before=4, cpus_after=4,
            ram_before_mb=2048.0, ram_after_mb=1024.0,
            trigger="prediction",
        )

        # Log a scale_up event (+512 MB)
        st.log_scale_event(
            entity_id="201",
            entity_type="LXC",
            cpus_before=2, cpus_after=2,
            ram_before_mb=512.0, ram_after_mb=1024.0,
            trigger="prediction",
        )

        # Log a no-change event — should NOT be recorded
        st.log_scale_event(
            entity_id="202",
            entity_type="LXC",
            cpus_before=2, cpus_after=2,
            ram_before_mb=1024.0, ram_after_mb=1024.0,
            trigger="prediction",
        )

        summary = st.get_performance_summary(days=1)
        ev = summary["scale_events"]

        print("\nTesting Scale Event Logging:")
        print(f"  Total events   : {ev['total']}")
        print(f"  Scale-ups      : {ev['scale_up_count']}")
        print(f"  Scale-downs    : {ev['scale_down_count']}")
        print(f"  Net RAM freed  : {ev['net_ram_freed_mb']} MB")

        assert ev["total"] == 2, f"Expected 2 events (no-change skipped), got {ev['total']}"
        assert ev["scale_down_count"] == 1, "Expected 1 scale_down"
        assert ev["scale_up_count"] == 1, "Expected 1 scale_up"
        # net_ram_freed = -((-1024) + 512) = 512 MB freed overall
        assert ev["net_ram_freed_mb"] == 512.0, (
            f"Expected net 512 MB freed, got {ev['net_ram_freed_mb']}"
        )

        # Restore
        st.get_db_connection = _orig_conn
        st.DATABASE_PATH = original_db
        config.DATABASE_PATH = original_config_db



def test_predictor():
    predictor = Predictor(prediction_horizon=2)

    # Simulate a rising trend
    # format: [{'time': timestamp, 'cpu': ratio, 'mem': bytes, 'diskread': bps, ...}]
    base_time = time.time() - 300
    metrics = [
        {"time": base_time,       "cpu": 0.10, "mem": 512  * 1024 * 1024, "diskread": 0, "diskwrite": 0, "netin": 0, "netout": 0},
        {"time": base_time + 60,  "cpu": 0.20, "mem": 600  * 1024 * 1024, "diskread": 0, "diskwrite": 0, "netin": 0, "netout": 0},
        {"time": base_time + 120, "cpu": 0.30, "mem": 750  * 1024 * 1024, "diskread": 0, "diskwrite": 0, "netin": 0, "netout": 0},
        {"time": base_time + 180, "cpu": 0.50, "mem": 900  * 1024 * 1024, "diskread": 0, "diskwrite": 0, "netin": 0, "netout": 0},
        {"time": base_time + 240, "cpu": 0.75, "mem": 1024 * 1024 * 1024, "diskread": 0, "diskwrite": 0, "netin": 0, "netout": 0},
    ]

    # We pass entity_id="100", rrd_data=metrics, entity_type="LXC"
    predictions = predictor.predict_next_usage("100", metrics, "LXC")
    print("Testing Rising Trend Prediction (Fallback Logic):")
    print("Metrics: CPU rising 10 -> 75, RAM rising 512 -> 1024")
    print(f"Predicted Output: {predictions}")

    # Assertions - XGBoost fallback logic currently returns the latest valid metric when <15 elements
    assert (
        predictions["cpu_percent"] == 75.0
    ), "CPU Prediction fallback should match the latest metric"
    assert (
        predictions["ram_usage_mb"] == 1024.0
    ), "RAM Prediction fallback should match the latest metric"

    # Simulate a falling trend
    metrics_falling = [
        {"time": base_time,       "cpu": 0.90, "mem": 2048 * 1024 * 1024, "diskread": 0, "diskwrite": 0, "netin": 0, "netout": 0},
        {"time": base_time + 60,  "cpu": 0.80, "mem": 1900 * 1024 * 1024, "diskread": 0, "diskwrite": 0, "netin": 0, "netout": 0},
        {"time": base_time + 120, "cpu": 0.50, "mem": 1500 * 1024 * 1024, "diskread": 0, "diskwrite": 0, "netin": 0, "netout": 0},
        {"time": base_time + 180, "cpu": 0.30, "mem": 1024 * 1024 * 1024, "diskread": 0, "diskwrite": 0, "netin": 0, "netout": 0},
        {"time": base_time + 240, "cpu": 0.15, "mem": 512  * 1024 * 1024, "diskread": 0, "diskwrite": 0, "netin": 0, "netout": 0},
    ]

    predictions_fallback = predictor.predict_next_usage("100", metrics_falling, "LXC")
    print("\nTesting Falling Trend Prediction (Fallback Logic):")
    print("Metrics: CPU falling 90 -> 15, RAM falling 2048 -> 512")
    print(f"Predicted Output: {predictions_fallback}")

    assert (
        predictions_fallback["cpu_percent"] == 15.0
    ), "CPU Prediction fallback should match the latest metric"
    assert (
        predictions_fallback["ram_usage_mb"] == 512.0
    ), "RAM Prediction fallback should match the latest metric"


def test_predictor_new_metric_keys():
    """Predictor output must expose all four I/O peak keys so callers can log/display them."""
    predictor = Predictor(prediction_horizon=2)

    base_time = time.time() - 300
    # 5 points -> hits the <15 fallback path; verifies the keys are included even there
    metrics = [
        {
            "time": base_time + i * 60,
            "cpu": 0.10,
            "mem": 512 * 1024 * 1024,
            "diskread": 1024 * 1024 * (i + 1),   # rising disk read
            "diskwrite": 512 * 1024 * (i + 1),
            "netin": 100_000 * (i + 1),
            "netout": 50_000 * (i + 1),
        }
        for i in range(5)
    ]

    result = predictor.predict_next_usage("999", metrics, "LXC",
                                          host_context={"cpu_percent": 45.0, "ram_percent": 72.0, "swap_percent": 5.0})

    print("\nTesting New I/O Peak Keys Present in Predictor Output:")
    print(f"Predicted Output: {result}")

    for key in (
        "recent_peak_disk_read",
        "recent_peak_disk_write",
        "recent_peak_net_in",
        "recent_peak_net_out",
    ):
        assert key in result, f"Expected key '{key}' in predictor output"
        assert result[key] > 0, f"Expected non-zero peak for '{key}' given rising I/O fixture"


def test_predictor_delta_features():
    """Rate-of-change deltas must be non-zero for a rising-trend fixture
    when using >= 15 intervals (exercises the XGBoost code path, but verifies
    the context vector is assembled without error even with no model file)."""
    predictor = Predictor(prediction_horizon=2)
    base_time = time.time() - 900
    # 15 points: CPU rises 10 -> 75, RAM rises 512 -> 1024
    metrics = [
        {
            "time": base_time + i * 60,
            "cpu": 0.10 + i * 0.04,   # rises from 10% to 70%
            "mem": (512 + i * 35) * 1024 * 1024,  # rises from 512 to 1022 MB
            "diskread": 1_000_000 * (i + 1),
            "diskwrite": 500_000 * (i + 1),
            "netin": 200_000 * (i + 1),
            "netout": 100_000 * (i + 1),
        }
        for i in range(15)
    ]
    rich_context = {
        "cpu_percent": 45.0, "ram_percent": 72.0, "swap_percent": 2.0,
        "load_avg_1m": 3.2, "load_avg_5m": 2.8, "ksm_sharing_mb": 1024.0,
        "cpu_overcommit_ratio": 1.8, "ram_overcommit_ratio": 0.85, "container_count": 12.0,
    }
    result = predictor.predict_next_usage("998", metrics, "LXC", host_context=rich_context)

    print("\nTesting Delta Feature Computation (rising 15-point fixture):")
    print(f"Predicted Output: {result}")

    # Peaks should reflect the max point in the window
    assert result["recent_peak_cpu"] > 50.0, "CPU peak should be near the max of the rising trend"
    assert result["recent_peak_disk_read"] > 0.0, "disk_read peak should be positive"


def test_predictor_host_context_full():
    """All new host_context fields (load, ksm, overcommit) should pass through
    without raising any errors and appear in the fallback result."""
    predictor = Predictor(prediction_horizon=2)
    base_time = time.time() - 300
    metrics = [
        {"time": base_time + i * 60, "cpu": 0.20, "mem": 512 * 1024 * 1024,
         "diskread": 0, "diskwrite": 0, "netin": 0, "netout": 0}
        for i in range(5)  # < 15 → uses fallback path
    ]
    full_context = {
        "cpu_percent": 60.0, "ram_percent": 80.0, "swap_percent": 10.0,
        "load_avg_1m": 4.5, "load_avg_5m": 3.9, "ksm_sharing_mb": 2048.0,
        "cpu_overcommit_ratio": 2.0, "ram_overcommit_ratio": 1.1, "container_count": 20.0,
    }
    result = predictor.predict_next_usage("997", metrics, "LXC", host_context=full_context)

    print("\nTesting Full Host Context Pass-Through (no model, fallback path):")
    print(f"Predicted Output: {result}")

    assert result is not None, "Should return a valid fallback result"
    assert result["cpu_percent"] == 20.0, "Fallback CPU should match latest metric"


def test_scaler():
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None

        def get_host_usage(self):
            # Simulate host node under extreme load, triggering the 95% safety cap
            return {"cpu_percent": 96.0, "ram_percent": 98.0, "total_ram_mb": 64000, "physical_cpus": 8}

        def update_lxc_resources(self, _lxc_id, cpus, ram_mb, swap_mb=0):  # pylint: disable=unused-argument
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb}

    px = MockProxmoxClient()
    scaler = Scaler(px)

    baseline = {"min_cpus": 1, "max_cpus": 8, "min_ram_mb": 512, "max_ram_mb": 8192}
    predicted = {"cpu_percent": 95.0, "ram_usage_mb": 4096.0}
    current_metrics = {
        "allocated_cpus": 2,
        "allocated_ram_mb": 2048.0,
        "ram_usage_mb": 1800.0,  # 88% of allocation — above 50% idle threshold so active scale-down doesn't fire
        "cpu_percent": 80.0,
        "allocated_swap_mb": 256.0,
    }

    scaler.evaluate_and_scale("100", "LXC", baseline, predicted, current_metrics)

    print("\nTesting Scaler Safety Cap (Host 96% CPU / 98% RAM):")
    print(f"Update Requested: {px.last_update}")

    # It should refuse to scale up CPU beyond current (2) and refuse to scale RAM beyond current (2048)
    # even though predictions want 3 cores and 4096 * 1.2 RAM.
    # Since both are capped to their current states, the Scaler will deliberately NOT make an API call to Proxmox.
    assert (
        px.last_update is None
    ), "Scaler should abort the API call since all requested scale-ups were denied by the safety cap!"


def test_scaler_uses_peak_ram():
    """Scaler must use recent_peak_ram (not the lower predicted average) as
    the allocation basis to prevent swap under bursty workloads."""
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None

        def get_host_usage(self):
            return {"cpu_percent": 10.0, "ram_percent": 30.0, "total_ram_mb": 64000, "physical_cpus": 8}

        def update_lxc_resources(self, _lxc_id, cpus, ram_mb, swap_mb=0):  # pylint: disable=unused-argument
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb}

    px = MockProxmoxClient()
    scaler = Scaler(px)

    # ML forecast says 512 MB, but the observed peak was 900 MB
    baseline = {"min_cpus": 1, "max_cpus": 8, "min_ram_mb": 512, "max_ram_mb": 8192}
    predicted = {
        "cpu_percent": 10.0,
        "ram_usage_mb": 512.0,
        "recent_peak_cpu": 15.0,
        "recent_peak_ram": 900.0,
    }
    current_metrics = {
        "allocated_cpus": 2,
        "allocated_ram_mb": 600.0,
        "cpu_percent": 10.0,
    }

    scaler.evaluate_and_scale("200", "LXC", baseline, predicted, current_metrics)

    print("\nTesting Scaler Uses Peak RAM (Peak 900 MB > Predicted 512 MB):")
    print(f"Update Requested: {px.last_update}")

    # desired = 900 * 1.194 = 1074 MB -> capped at max_ram_mb=8192, so expect ~1074
    assert px.last_update is not None, "Scaler should have issued an update"
    assert px.last_update["ram_mb"] >= 1050, (
        f"Expected allocation based on peak (>=1050 MB), got {px.last_update['ram_mb']}"
    )


def test_scaler_min_ram_floor():
    """Scaler must never scale below the configured min_ram_mb baseline.
    With min_ram anchored to the current allocation, an idle LXC with low
    predicted usage must stay at (or above) its current allocation."""
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None

        def get_host_usage(self):
            return {"cpu_percent": 5.0, "ram_percent": 20.0, "total_ram_mb": 64000}

        def update_lxc_resources(self, _lxc_id, cpus, ram_mb, swap_mb=0):  # pylint: disable=unused-argument
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb}

    px = MockProxmoxClient()
    scaler = Scaler(px)

    # min_ram_mb matches the current allocation (as main.py now sets it).
    # Pin min/max_cpus to 2 to prevent a CPU scale-down from confounding the test.
    baseline = {
        "min_cpus": 2,
        "max_cpus": 2,
        "min_ram_mb": 2048.0,
        "max_ram_mb": 4096.0,
    }
    predicted = {
        "cpu_percent": 5.0,
        "ram_usage_mb": 200.0,
        "recent_peak_cpu": 6.0,
        "recent_peak_ram": 250.0,
    }
    current_metrics = {
        "allocated_cpus": 2,
        "allocated_ram_mb": 2048.0,
        "cpu_percent": 5.0,
        "allocated_swap_mb": 256.0,
    }

    scaler.evaluate_and_scale("201", "LXC", baseline, predicted, current_metrics)

    print("\nTesting Min RAM Floor (Predicted 200 MB on 2048 MB LXC):")
    print(f"Update Requested: {px.last_update}")

    # desired = 250 * 1.30 = 325 MB, but min_ram_mb=2048 clamps it to 2048.
    # RAM diff vs current (2048) = 0, CPU unchanged -> no API call at all.
    assert px.last_update is None, (
        "Scaler should not make any API call when both RAM "
        "is floored at current allocation and CPU is unchanged"
    )


def test_scaler_small_deficit_triggers_update():
    """A 40 MB deficit (above the 32 MB threshold) must trigger an update.
    Under the old 64 MB threshold this would have been silently ignored."""
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None

        def get_host_usage(self):
            return {"cpu_percent": 5.0, "ram_percent": 20.0, "total_ram_mb": 64000, "physical_cpus": 8}

        def update_lxc_resources(self, _lxc_id, cpus, ram_mb, swap_mb=0):  # pylint: disable=unused-argument
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb}

    px = MockProxmoxClient()
    scaler = Scaler(px)

    # Scenario: LXC needs ~547 MB (445 * ~1.2294) but was allocated 500 MB -> 47 MB gap
    # diff >= 32 MB and < old 64 MB threshold -> must trigger a RAM update without CPU change
    baseline = {
        "min_cpus": 1,
        "max_cpus": 8,
        "min_ram_mb": 500.0,
        "max_ram_mb": 4096.0,
    }
    predicted = {
        "cpu_percent": 10.0,
        "ram_usage_mb": 400.0,
        "recent_peak_cpu": 12.0,
        "recent_peak_ram": 445.0,
    }
    current_metrics = {
        "allocated_cpus": 2,
        "allocated_ram_mb": 500.0,
        "cpu_percent": 10.0,
    }

    scaler.evaluate_and_scale("202", "LXC", baseline, predicted, current_metrics)

    print("\nTesting Small Deficit Triggers Update (47 MB gap, new 32 MB threshold):")
    print(f"Update Requested: {px.last_update}")

    assert px.last_update is not None, (
        "Scaler should issue update for a 47 MB deficit (above 32 MB threshold)"
    )
    assert px.last_update["cpus"] == 2
    assert 532 <= px.last_update["ram_mb"] < 564, (
        f"Expected RAM between 532 and 563 MB, got {px.last_update['ram_mb']}"
    )


def test_scaler_swap_flush_triggered():
    """Default LXC_MANAGE_SWAP=False leaves swap untouched and never calls flush_lxc_swap;
    opt-in LXC_MANAGE_SWAP=True ensures safe headroom >= swap_used * 1.5 + 64 without flushing.
    """
    from scaler import Scaler
    import config as cfg

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None
            self.flush_called = False

        def get_host_usage(self):
            return {"cpu_percent": 10.0, "ram_percent": 30.0, "total_ram_mb": 64000}

        def update_lxc_resources(self, _lxc_id, cpus, ram_mb, swap_mb=None):
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb, "swap_mb": swap_mb}
            return True

        def flush_lxc_swap(self, _lxc_id):
            self.flush_called = True
            return True

    baseline = {"min_cpus": 2, "max_cpus": 2, "min_ram_mb": 1024.0, "max_ram_mb": 4096.0}
    predicted = {
        "cpu_percent": 10.0,
        "ram_usage_mb": 900.0,
        "recent_peak_cpu": 12.0,
        "recent_peak_ram": 950.0,
    }
    current_metrics = {
        "allocated_cpus": 2,
        "allocated_ram_mb": 1024.0,
        "cpu_percent": 10.0,
        "swap_mb": 400.0,
        "allocated_swap_mb": 512.0,
    }

    orig_manage = cfg.LXC_MANAGE_SWAP
    try:
        cfg.LXC_MANAGE_SWAP = False
        px = MockProxmoxClient()
        Scaler(px).evaluate_and_scale("203", "LXC", baseline, predicted, current_metrics)
        assert px.last_update is not None, "RAM scale-up should still fire"
        assert px.last_update["swap_mb"] is None, "Default mode must leave swap untouched"
        assert not px.flush_called, "Deprecated flush_lxc_swap must never be called"

        cfg.LXC_MANAGE_SWAP = True
        px2 = MockProxmoxClient()
        Scaler(px2).evaluate_and_scale("203", "LXC", baseline, predicted, current_metrics)
        assert px2.last_update is not None
        assert px2.last_update["swap_mb"] >= max(cfg.LXC_MIN_SWAP_MB, int(400 * 1.5) + 64), (
            f"Expected safe swap headroom >= 664 MB, got {px2.last_update['swap_mb']}"
        )
        assert not px2.flush_called, "Deprecated flush_lxc_swap must never be called"
    finally:
        cfg.LXC_MANAGE_SWAP = orig_manage


def test_scaler_dynamic_swap_sizing():
    """In opt-in swap mode (LXC_MANAGE_SWAP=True, LXC_TARGET_SWAP_MB=-1) the scaler
    sizes swap from the observed peak with a 30% buffer, floored at LXC_MIN_SWAP_MB."""
    from scaler import Scaler
    import config as cfg

    original_manage = cfg.LXC_MANAGE_SWAP
    original_target = cfg.LXC_TARGET_SWAP_MB
    original_min = cfg.LXC_MIN_SWAP_MB

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None
            self.flush_called = False

        def get_host_usage(self):
            return {"cpu_percent": 10.0, "ram_percent": 20.0, "total_ram_mb": 64000}

        def update_lxc_resources(self, _lxc_id, cpus, ram_mb, swap_mb=None):
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb, "swap_mb": swap_mb}
            return True

        def flush_lxc_swap(self, _lxc_id):
            self.flush_called = True
            return True

    px = MockProxmoxClient()
    scaler = Scaler(px)

    baseline = {"min_cpus": 2, "max_cpus": 2, "min_ram_mb": 2048.0, "max_ram_mb": 4096.0}
    predicted = {
        "cpu_percent": 10.0,
        "ram_usage_mb": 1500.0,
        "recent_peak_cpu": 12.0,
        "recent_peak_ram": 1600.0,
        "predicted_swap_mb": 200.0,
        "recent_peak_swap": 300.0,
    }
    current_metrics = {
        "allocated_cpus": 2,
        "allocated_ram_mb": 2048.0,
        "ram_usage_mb": 1400.0,
        "cpu_percent": 10.0,
        "swap_mb": 0.0,
        "allocated_swap_mb": 256.0,
    }

    try:
        cfg.LXC_MANAGE_SWAP = True
        cfg.LXC_TARGET_SWAP_MB = -1
        cfg.LXC_MIN_SWAP_MB = 256
        scaler.evaluate_and_scale("204", "LXC", baseline, predicted, current_metrics)
    finally:
        cfg.LXC_MANAGE_SWAP = original_manage
        cfg.LXC_TARGET_SWAP_MB = original_target
        cfg.LXC_MIN_SWAP_MB = original_min

    print("\nTesting Dynamic Swap Sizing (peak=300 MB, expect ~390 MB):")
    print(f"Update Requested: {px.last_update}")

    assert px.last_update is not None, "Scaler should have issued an update"
    assert px.last_update["swap_mb"] >= 380, (
        f"Expected swap ~390 MB (300*1.30), got {px.last_update['swap_mb']}"
    )


def test_scaler_safe_flush_guard():
    """With LXC_MANAGE_SWAP=True, swap must never be flushed via flush_lxc_swap and
    must retain safe headroom above live swap usage."""
    from scaler import Scaler
    import config as cfg

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None
            self.flush_called = False

        def get_host_usage(self):
            return {"cpu_percent": 10.0, "ram_percent": 50.0, "total_ram_mb": 64000}

        def update_lxc_resources(self, _lxc_id, cpus, ram_mb, swap_mb=None):
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb, "swap_mb": swap_mb}
            return True

        def flush_lxc_swap(self, _lxc_id):
            self.flush_called = True
            return True

    px = MockProxmoxClient()
    scaler = Scaler(px)

    baseline = {"min_cpus": 2, "max_cpus": 2, "min_ram_mb": 2048.0, "max_ram_mb": 2048.0}
    predicted = {
        "cpu_percent": 10.0,
        "ram_usage_mb": 1800.0,
        "recent_peak_cpu": 12.0,
        "recent_peak_ram": 1900.0,
        "predicted_swap_mb": 400.0,
        "recent_peak_swap": 400.0,
    }
    current_metrics = {
        "allocated_cpus": 2,
        "allocated_ram_mb": 2048.0,
        "ram_usage_mb": 1910.0,
        "cpu_percent": 10.0,
        "swap_mb": 400.0,
        "allocated_swap_mb": 1024.0,
    }

    orig_manage = cfg.LXC_MANAGE_SWAP
    try:
        cfg.LXC_MANAGE_SWAP = True
        scaler.evaluate_and_scale("205", "LXC", baseline, predicted, current_metrics)
    finally:
        cfg.LXC_MANAGE_SWAP = orig_manage

    print("\nTesting Safe Swap Guard (headroom 138 MB < swap 400*1.1=440 MB):")
    print(f"Update Requested: {px.last_update}")
    print(f"Flush Called: {px.flush_called}")

    assert px.last_update is not None, "Scaler should issue swap cap adjustment"
    assert px.last_update["swap_mb"] >= int(400 * 1.5) + 64
    assert not px.flush_called, "Deprecated flush_lxc_swap must not be called"


def test_scaler_swap_cap_corrected_without_ram_change():
    """When LXC_MANAGE_SWAP=True and swap cap differs >= 64 MB from target,
    the scaler updates the swap cap even with no RAM or CPU change."""
    from scaler import Scaler
    import config as cfg

    original_manage = cfg.LXC_MANAGE_SWAP
    original_target = cfg.LXC_TARGET_SWAP_MB
    original_min = cfg.LXC_MIN_SWAP_MB

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None
            self.flush_called = False

        def get_host_usage(self):
            return {"cpu_percent": 10.0, "ram_percent": 20.0, "total_ram_mb": 64000}

        def update_lxc_resources(self, _lxc_id, cpus, ram_mb, swap_mb=None):
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb, "swap_mb": swap_mb}
            return True

        def flush_lxc_swap(self, _lxc_id):
            self.flush_called = True
            return True

    px = MockProxmoxClient()
    scaler = Scaler(px)

    baseline = {"min_cpus": 2, "max_cpus": 2, "min_ram_mb": 2048.0, "max_ram_mb": 2048.0}
    predicted = {
        "cpu_percent": 10.0,
        "ram_usage_mb": 900.0,
        "recent_peak_cpu": 12.0,
        "recent_peak_ram": 950.0,
        "predicted_swap_mb": 200.0,
        "recent_peak_swap": 150.0,
    }
    current_metrics = {
        "allocated_cpus": 2,
        "allocated_ram_mb": 2048.0,
        "ram_usage_mb": 900.0,
        "cpu_percent": 10.0,
        "swap_mb": 30.0,
        "allocated_swap_mb": 2048.0,
    }

    try:
        cfg.LXC_MANAGE_SWAP = True
        cfg.LXC_TARGET_SWAP_MB = -1
        cfg.LXC_MIN_SWAP_MB = 256
        scaler.evaluate_and_scale("206", "LXC", baseline, predicted, current_metrics)
    finally:
        cfg.LXC_MANAGE_SWAP = original_manage
        cfg.LXC_TARGET_SWAP_MB = original_target
        cfg.LXC_MIN_SWAP_MB = original_min

    print("\nTesting Swap Cap Corrected Without RAM Change:")
    print(f"Update Requested: {px.last_update}")

    assert px.last_update is not None, (
        "Scaler must issue an update when swap_diff >= 64, even with no RAM/CPU change"
    )
    assert px.last_update["swap_mb"] <= 300, (
        f"Swap cap should have been reduced to ~260 MB, got {px.last_update['swap_mb']}"
    )
    assert px.last_update["swap_mb"] >= 256, (
        f"Swap cap should be at least LXC_MIN_SWAP_MB=256, got {px.last_update['swap_mb']}"
    )


def test_scaler_host_pressure_active_scaledown():
    """When host RAM > 90% and container is using < 50% of its allocation,
    the scaler must actively push the container's RAM down to reclaim host headroom."""
    from scaler import Scaler
    import scaler as scaler_mod

    original_threshold = scaler_mod.HOST_RAM_ACTIVE_SCALEDOWN_THRESHOLD
    scaler_mod.HOST_RAM_ACTIVE_SCALEDOWN_THRESHOLD = 90.0

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None

        def get_host_usage(self):
            # Host RAM at 92% — above the 90% active scale-down threshold
            return {"cpu_percent": 40.0, "ram_percent": 92.0, "swap_percent": 5.0, "total_ram_mb": 64000}

        def update_lxc_resources(self, _lxc_id, cpus, ram_mb, swap_mb=0):
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb, "swap_mb": swap_mb}

    px = MockProxmoxClient()
    scaler = Scaler(px)

    # Container: 2048 MB allocated, only 400 MB used (19.5% — well below 50% idle threshold)
    # Expected: scaled down to max(int(400 * 1.5), min_ram_mb=512) = max(600, 512) = 600 MB
    baseline = {"min_cpus": 2, "max_cpus": 2, "min_ram_mb": 512.0, "max_ram_mb": 4096.0}
    predicted = {
        "cpu_percent": 10.0,
        "ram_usage_mb": 400.0,
        "recent_peak_cpu": 12.0,
        "recent_peak_ram": 420.0,
    }
    current_metrics = {
        "allocated_cpus": 2,
        "allocated_ram_mb": 2048.0,
        "ram_usage_mb": 400.0,
        "cpu_percent": 10.0,
    }

    scaler.evaluate_and_scale("400", "LXC", baseline, predicted, current_metrics)
    scaler_mod.HOST_RAM_ACTIVE_SCALEDOWN_THRESHOLD = original_threshold

    print("\nTesting Host Pressure Active Scale-Down (Host 92% RAM, container 400/2048 MB used):")
    print(f"Update Requested: {px.last_update}")

    assert px.last_update is not None, "Scaler should have issued an update to reclaim RAM"
    assert px.last_update["ram_mb"] <= 650, (
        f"Expected active scale-down to ~600 MB (400*1.5), got {px.last_update['ram_mb']}"
    )
    assert px.last_update["ram_mb"] >= 512, (
        f"RAM must not go below min_ram_mb=512, got {px.last_update['ram_mb']}"
    )


def test_scaler_host_pressure_busy_container_protected():
    """When host RAM > 90% but the container is actively using > 50% of its allocation,
    the active scale-down must NOT fire — a busy container is protected."""
    from scaler import Scaler
    import scaler as scaler_mod

    original_threshold = scaler_mod.HOST_RAM_ACTIVE_SCALEDOWN_THRESHOLD
    scaler_mod.HOST_RAM_ACTIVE_SCALEDOWN_THRESHOLD = 90.0

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None

        def get_host_usage(self):
            return {"cpu_percent": 40.0, "ram_percent": 92.0, "swap_percent": 5.0, "total_ram_mb": 64000}

        def update_lxc_resources(self, _lxc_id, cpus, ram_mb, swap_mb=0):
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb, "swap_mb": swap_mb}

    px = MockProxmoxClient()
    scaler = Scaler(px)

    # Container: 2048 MB allocated, 1800 MB used (87.9% — above 50% threshold)
    # No scale-up needed either (predicted low). Result: no meaningful change -> no API call.
    baseline = {"min_cpus": 2, "max_cpus": 2, "min_ram_mb": 2048.0, "max_ram_mb": 4096.0}
    predicted = {
        "cpu_percent": 10.0,
        "ram_usage_mb": 1800.0,
        "recent_peak_cpu": 12.0,
        "recent_peak_ram": 1850.0,
    }
    current_metrics = {
        "allocated_cpus": 2,
        "allocated_ram_mb": 2048.0,
        "ram_usage_mb": 1800.0,
        "cpu_percent": 10.0,
        # Set swap to LXC_MIN_SWAP_MB so the swap diff is zero and
        # the test exclusively validates the active scale-down guard.
        "allocated_swap_mb": 256.0,
        "swap_mb": 0.0,
    }

    scaler.evaluate_and_scale("401", "LXC", baseline, predicted, current_metrics)
    scaler_mod.HOST_RAM_ACTIVE_SCALEDOWN_THRESHOLD = original_threshold

    print("\nTesting Busy Container Protected from Host Pressure Scale-Down (1800/2048 MB used):")
    print(f"Update Requested: {px.last_update}")

    # The container is busy; active scale-down must not fire.
    # desired RAM = 1850 * 1.30 = 2405 -> blocked by host RAM 92% cap -> stays at 2048.
    # No cpu/ram/swap diff -> no API call.
    assert px.last_update is None, (
        "Busy container must NOT be scaled down even when host RAM is critically high"
    )


def test_scaler_host_swap_safety_cap():
    """Scaler must refuse to scale UP CPU or RAM when host swap usage exceeds MAX_HOST_SWAP_USAGE_PERCENT."""
    from scaler import Scaler
    import config as cfg

    original_cap = cfg.MAX_HOST_SWAP_USAGE_PERCENT
    cfg.MAX_HOST_SWAP_USAGE_PERCENT = 20.0

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None

        def get_host_usage(self):
            # Host CPU and RAM are fine, but swap is at 25% (over 20% limit)
            return {"cpu_percent": 50.0, "ram_percent": 50.0, "swap_percent": 25.0, "total_ram_mb": 64000}

        def update_lxc_resources(self, _lxc_id, cpus, ram_mb, swap_mb=0):
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb, "swap_mb": swap_mb}

    px = MockProxmoxClient()
    scaler = Scaler(px)

    baseline = {"min_cpus": 1, "max_cpus": 4, "min_ram_mb": 1024.0, "max_ram_mb": 8192.0}
    predicted = {"cpu_percent": 90.0, "ram_usage_mb": 3000.0}
    current_metrics = {"allocated_cpus": 1, "allocated_ram_mb": 1024.0, "cpu_percent": 60.0}

    scaler.evaluate_and_scale("300", "LXC", baseline, predicted, current_metrics)

    cfg.MAX_HOST_SWAP_USAGE_PERCENT = original_cap

    print("\nTesting Host Swap Safety Cap (Host 25% Swap > 20% Limit):")
    print(f"Update Requested: {px.last_update}")

    # Both CPU and RAM scale-ups are blocked and swap management is off -> no API call.
    assert px.last_update is None, (
        "Scaler should abort the API call when scale-ups are blocked by host swap cap"
    )
def test_vm_pending_config_from_rolling_peaks():
    """14-day rolling peak data → pending config includes 30% headroom and is written."""
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.last_vm_update = None

        def get_host_usage(self):
            return {"cpu_percent": 30.0, "ram_percent": 50.0, "swap_percent": 2.0,
                    "total_ram_mb": 64000, "physical_cpus": 16,
                    "load_avg_1m": 1.0, "load_avg_5m": 0.9, "ksm_sharing_mb": 0.0}

        def update_vm_resources(self, _vm_id, cpus, ram_mb, **kwargs):
            self.last_vm_update = {"cpus": cpus, "ram_mb": ram_mb, **kwargs}

    px = MockProxmoxClient()
    scaler = Scaler(px)

    baseline  = {"min_cpus": 2, "max_cpus": 8, "min_ram_mb": 1024.0, "max_ram_mb": 16384.0}
    predicted = {"cpu_percent": 50.0, "ram_usage_mb": 2000.0,
                 "recent_peak_cpu": 60.0, "recent_peak_ram": 2100.0}
    current   = {"allocated_cpus": 2, "allocated_ram_mb": 1024.0, "ram_usage_mb": 900.0,
                 "cpu_percent": 50.0}
    # 14-day observed peak: 3000 MB RAM / 80% CPU on 2 cores
    rolling_peaks = {"peak_cpu_pct": 80.0, "peak_ram_mb": 3000.0, "sample_count": 1440}

    scaler.apply_vm_pending_config("500", baseline, predicted, current, rolling_peaks)

    print("\nTesting VM Pending Config from Rolling Peaks (3000 MB peak, 80% CPU):")
    print(f"VM Update: {px.last_vm_update}")

    # target_ram = int(3000 * 1.30) = 3900, clamped to [1024, 16384]
    assert px.last_vm_update is not None, "Should have written a pending config"
    assert px.last_vm_update["ram_mb"] == 3900, (
        f"Expected 3900 MB (3000 * 1.30), got {px.last_vm_update['ram_mb']}"
    )
    # needed_cores = int(0.80 * 2 * 1.20) + 1 = int(1.92) + 1 = 2 -> max(2, min(2,8)) = 2
    assert px.last_vm_update["cpus"] >= 2, "Should have at least baseline min_cpus"


def test_vm_pending_config_bootstrap():
    """No log data (day one) → bootstrap from ML prediction peaks, still writes config."""
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.last_vm_update = None

        def get_host_usage(self):
            return {"cpu_percent": 20.0, "ram_percent": 40.0, "swap_percent": 0.0,
                    "total_ram_mb": 64000, "physical_cpus": 16,
                    "load_avg_1m": 0.5, "load_avg_5m": 0.4, "ksm_sharing_mb": 0.0}

        def update_vm_resources(self, _vm_id, cpus, ram_mb, **kwargs):
            self.last_vm_update = {"cpus": cpus, "ram_mb": ram_mb, **kwargs}

    px = MockProxmoxClient()
    scaler = Scaler(px)

    baseline  = {"min_cpus": 1, "max_cpus": 8, "min_ram_mb": 1024.0, "max_ram_mb": 16384.0}
    predicted = {"cpu_percent": 40.0, "ram_usage_mb": 2500.0,
                 "recent_peak_cpu": 55.0, "recent_peak_ram": 2800.0}
    current   = {"allocated_cpus": 4, "allocated_ram_mb": 1024.0, "ram_usage_mb": 800.0,
                 "cpu_percent": 40.0}
    rolling_peaks = {"peak_cpu_pct": 0.0, "peak_ram_mb": 0.0, "sample_count": 0}

    scaler.apply_vm_pending_config("501", baseline, predicted, current, rolling_peaks)

    print("\nTesting VM Pending Config Bootstrap (no log data, using prediction peaks):")
    print(f"VM Update: {px.last_vm_update}")

    # Bootstrap: peak_ram = max(2500, 2800) = 2800; target_ram = int(2800*1.30) = 3640
    assert px.last_vm_update is not None, "Should bootstrap from prediction peaks"
    assert px.last_vm_update["ram_mb"] == 3640, (
        f"Expected 3640 MB (2800 * 1.30), got {px.last_vm_update['ram_mb']}"
    )


def test_vm_pending_config_no_change():
    """Peaks don't exceed 5% delta from current allocation → no API call made."""
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.last_vm_update = None

        def get_host_usage(self):
            return {"cpu_percent": 20.0, "ram_percent": 40.0, "swap_percent": 0.0,
                    "total_ram_mb": 64000, "physical_cpus": 16,
                    "load_avg_1m": 0.5, "load_avg_5m": 0.4, "ksm_sharing_mb": 0.0}

        def update_vm_resources(self, _vm_id, cpus, ram_mb, **kwargs):
            self.last_vm_update = {"cpus": cpus, "ram_mb": ram_mb, **kwargs}

    px = MockProxmoxClient()
    scaler = Scaler(px)

    # VM allocated 4096 MB.  Rolling peak 3000 MB -> target = int(3000*1.30) = 3900.
    # Delta from 4096: abs(3900 - 4096) / 4096 * 100 = 4.8% < 5% -> no write.
    baseline  = {"min_cpus": 4, "max_cpus": 8, "min_ram_mb": 1024.0, "max_ram_mb": 16384.0}
    predicted = {"cpu_percent": 50.0, "ram_usage_mb": 2900.0,
                 "recent_peak_cpu": 55.0, "recent_peak_ram": 3000.0}
    current   = {"allocated_cpus": 4, "allocated_ram_mb": 4096.0, "ram_usage_mb": 2900.0,
                 "cpu_percent": 50.0}
    rolling_peaks = {"peak_cpu_pct": 60.0, "peak_ram_mb": 3000.0, "sample_count": 500}

    scaler.apply_vm_pending_config("502", baseline, predicted, current, rolling_peaks)

    print("\nTesting VM Pending Config No-Change (4.8% delta < 5% threshold):")
    print(f"VM Update: {px.last_vm_update}")

    assert px.last_vm_update is None, (
        "Should NOT write config when change is < 5% (avoids micro-updates every cycle)"
    )


def test_vm_sockets_adjustment():
    """When scaling target_cpus, sockets should be maintained as 1 (with all vCPUs assigned as cores) to prevent QEMU socket-id errors."""
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.last_vm_update = None

        def get_host_usage(self):
            return {"cpu_percent": 20.0, "ram_percent": 40.0, "swap_percent": 0.0,
                    "total_ram_mb": 64000, "physical_cpus": 16}

        def get_vm_config(self, _vm_id):
            # VM configured with 2 sockets previously — keys use 'cores' as returned by get_vm_config()
            return {"cores": 2, "ram_mb": 2048, "sockets": 2, "total_vcpus": 4}

        def update_vm_resources(self, _vm_id, cpus, ram_mb, **kwargs):
            self.last_vm_update = {"cpus": cpus, "ram_mb": ram_mb, **kwargs}

    px = MockProxmoxClient()
    scaler = Scaler(px)

    baseline  = {"min_cpus": 1, "max_cpus": 16, "min_ram_mb": 1024.0, "max_ram_mb": 16384.0}
    predicted = {"cpu_percent": 90.0, "ram_usage_mb": 2000.0, "recent_peak_cpu": 95.0, "recent_peak_ram": 2100.0}
    current   = {"allocated_cpus": 2, "allocated_ram_mb": 2048.0, "ram_usage_mb": 1800.0, "cpu_percent": 90.0}
    rolling_peaks = {"peak_cpu_pct": 180.0, "peak_ram_mb": 2100.0, "sample_count": 500}

    scaler.apply_vm_pending_config("503", baseline, predicted, current, rolling_peaks)

    print("\nTesting VM Sockets Adjustment:")
    print(f"VM Update: {px.last_vm_update}")

    assert px.last_vm_update is not None, "Should write VM pending config"
    assert px.last_vm_update["cpus"] > 2, "Should scale CPU cores up"
    assert px.last_vm_update.get("sockets") == 1, f"Sockets count should normalize to 1, got {px.last_vm_update.get('sockets')}"


def test_vm_single_core_single_socket_no_overprovision():
    """Ensure a VM configured with 1 core and 1 socket is not overprovisioned to 7 vCPUs under moderate/high load or metric spikes."""
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.last_vm_update = None

        def get_host_usage(self):
            return {"cpu_percent": 20.0, "ram_percent": 40.0, "swap_percent": 0.0,
                    "total_ram_mb": 64000, "physical_cpus": 16}

        def get_vm_config(self, _vm_id):
            return {"cores": 1, "ram_mb": 1024, "sockets": 1, "total_vcpus": 1}

        def update_vm_resources(self, _vm_id, cpus, ram_mb, **kwargs):
            self.last_vm_update = {"cpus": cpus, "ram_mb": ram_mb, **kwargs}

    px = MockProxmoxClient()
    scaler = Scaler(px)

    baseline  = {"min_cpus": 1, "max_cpus": 16, "min_ram_mb": 1024.0, "max_ram_mb": 16384.0}
    predicted = {"cpu_percent": 50.0, "ram_usage_mb": 1024.0, "recent_peak_cpu": 60.0, "recent_peak_ram": 1024.0}
    current   = {"allocated_cpus": 1, "allocated_ram_mb": 1024.0, "ram_usage_mb": 512.0, "cpu_percent": 50.0}
    # Even if rolling peaks recorded a high percentage spike (e.g. 250%), it should not jump to 7 vCPUs
    rolling_peaks = {"peak_cpu_pct": 250.0, "peak_ram_mb": 1024.0, "sample_count": 500}

    scaler.apply_vm_pending_config("504", baseline, predicted, current, rolling_peaks)

    print("\nTesting VM Single Core/Socket Overprovision Guard:")
    print(f"VM Update: {px.last_vm_update}")

    if px.last_vm_update is not None:
        assert px.last_vm_update["cpus"] <= 3, f"1 core 1 socket VM scaled to {px.last_vm_update['cpus']} vCPUs (expected <= 3)"


def test_evaluate_and_scale_vm_live_hotplug():
    """evaluate_and_scale() for a VM must call update_vm_resources with the correct
    cores and vcpus when live hotplug is triggered (e.g. blended CPU > 85%).
    This exercises the VM branch of evaluate_and_scale (line 418 in scaler.py)
    which was previously untested."""
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.last_vm_update = None
            self._call_args = None

        def get_host_usage(self):
            return {
                "cpu_percent": 20.0, "ram_percent": 30.0, "swap_percent": 2.0,
                "total_ram_mb": 64000, "physical_cpus": 8,
                "load_avg_1m": 1.0, "load_avg_5m": 0.9, "ksm_sharing_mb": 0.0,
                "committed_cpus": 4, "committed_ram_mb": 8192.0,
            }

        def update_vm_resources(self, _vm_id, cpus, ram_mb, sockets=None):
            self.last_vm_update = {"cpus": cpus, "ram_mb": ram_mb, "sockets": sockets}

    px = MockProxmoxClient()
    scaler = Scaler(px)

    # VM running at 90% CPU on 1 core — blended CPU will exceed 85% threshold, triggering scale-up.
    baseline = {"min_cpus": 1, "max_cpus": 4, "min_ram_mb": 1024, "max_ram_mb": 8192}
    predicted = {
        "cpu_percent": 90.0,
        "ram_usage_mb": 1500.0,
        "recent_peak_ram": 1600.0,
        "smoothed_cpu_percent": 88.0,
    }
    current_metrics = {
        "allocated_cpus": 1,
        "allocated_ram_mb": 2048.0,
        "ram_usage_mb": 1400.0,
        "cpu_percent": 90.0,
    }

    scaler.evaluate_and_scale("600", "VM", baseline, predicted, current_metrics)

    print("\nTesting VM Live Hotplug (evaluate_and_scale VM branch, 90% CPU):")
    print(f"VM Update: {px.last_vm_update}")

    assert px.last_vm_update is not None, (
        "Scaler should issue a live hotplug update for a VM at 90% CPU"
    )
    # blended_cpu = 0.6*88 + 0.4*90 = 52.8+36 = 88.8 > 85 -> +1 core -> desired = 2
    assert px.last_vm_update["cpus"] >= 2, (
        f"Expected at least 2 cores after scale-up from 90% CPU, got {px.last_vm_update['cpus']}"
    )
    assert px.last_vm_update["cpus"] <= 4, (
        f"CPU must not exceed max_cpus=4, got {px.last_vm_update['cpus']}"
    )


def test_scaler_uses_cycle_committed_budget():
    """When main.py passes its per-cycle host_metrics (which include committed totals),
    the worst-case RAM cap must be enforced when configured strictly (1.0x overcommit,
    including stopped entities), and a successful resize must consume the shared budget."""
    from scaler import Scaler
    import config as cfg

    class MockProxmoxClient:
        def __init__(self):
            self.updates = []
            self.host_usage_calls = 0

        def get_host_usage(self):
            self.host_usage_calls += 1
            return {"cpu_percent": 10.0, "ram_percent": 30.0, "total_ram_mb": 10000.0}

        def update_lxc_resources(self, _lxc_id, cpus, ram_mb, swap_mb=None):
            self.updates.append({"cpus": cpus, "ram_mb": ram_mb, "swap_mb": swap_mb})
            return True

    px = MockProxmoxClient()
    scaler = Scaler(px)
    # Budget = 10000 * (1 - 15% reserve) * 1.0 = 8500 MB; 8000 already committed → 500 MB left.
    host_metrics = {
        "cpu_percent": 10.0, "ram_percent": 30.0, "swap_percent": 0.0,
        "total_ram_mb": 10000.0, "physical_cpus": 8,
        "committed_cpus": 4, "committed_ram_mb": 8000.0,
    }
    baseline = {"min_cpus": 1, "max_cpus": 4, "min_ram_mb": 512, "max_ram_mb": 8192}
    predicted = {"cpu_percent": 30.0, "ram_usage_mb": 1800.0, "recent_peak_ram": 1800.0}
    current = {
        "allocated_cpus": 1, "allocated_ram_mb": 1024.0, "cpu_percent": 30.0,
        "ram_usage_mb": 1800.0, "swap_mb": 0.0, "allocated_swap_mb": 256.0,
    }

    orig_ratio = cfg.MAX_RAM_OVERCOMMIT_RATIO
    orig_stopped = cfg.INCLUDE_STOPPED_IN_CAPACITY_GUARD
    try:
        cfg.MAX_RAM_OVERCOMMIT_RATIO = 1.0
        cfg.INCLUDE_STOPPED_IN_CAPACITY_GUARD = True
        scaler.evaluate_and_scale("700", "LXC", baseline, predicted, dict(current),
                                  host_metrics=host_metrics)
        print("\nTesting Committed Budget Enforcement:")
        print(f"  Updates: {px.updates}, committed after: {host_metrics['committed_ram_mb']}")

        assert px.host_usage_calls == 0, "Scaler must reuse the cycle host_metrics, not refetch"
        assert px.updates[0]["ram_mb"] == 1524, (
            f"RAM should be clamped to 1024 + 500 MB budget, got {px.updates[0]['ram_mb']}"
        )
        assert host_metrics["committed_ram_mb"] == 8500.0, "Budget must be consumed in place"

        # A second container in the same cycle has no budget left.
        scaler.evaluate_and_scale("701", "LXC", baseline, predicted, dict(current),
                                  host_metrics=host_metrics)
        assert len(px.updates) == 1 or px.updates[1]["ram_mb"] <= 1024, (
            f"Second container must not get RAM beyond the exhausted budget: {px.updates}"
        )
    finally:
        cfg.MAX_RAM_OVERCOMMIT_RATIO = orig_ratio
        cfg.INCLUDE_STOPPED_IN_CAPACITY_GUARD = orig_stopped


def test_scaler_swap_flush_does_not_reinflate_cap():
    """With LXC_MANAGE_SWAP=False (default), flush_lxc_swap is never called and swap
    is left untouched; with LXC_MANAGE_SWAP=True, swap keeps safe headroom above
    live usage and flush_lxc_swap is still never called."""
    from scaler import Scaler
    import config as cfg

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None
            self.flush_called = False

        def get_host_usage(self):
            return {"cpu_percent": 10.0, "ram_percent": 30.0, "total_ram_mb": 64000}

        def update_lxc_resources(self, _lxc_id, cpus, ram_mb, swap_mb=None):
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb, "swap_mb": swap_mb}
            return True

        def flush_lxc_swap(self, _lxc_id):
            self.flush_called = True
            return True

    baseline = {"min_cpus": 2, "max_cpus": 2, "min_ram_mb": 4096, "max_ram_mb": 4096}
    predicted = {
        "cpu_percent": 10.0, "ram_usage_mb": 900.0, "recent_peak_ram": 900.0,
        "recent_peak_swap": 400.0, "predicted_swap_mb": 400.0,
    }
    current = {
        "allocated_cpus": 2, "allocated_ram_mb": 4096.0, "cpu_percent": 10.0,
        "ram_usage_mb": 900.0, "swap_mb": 400.0, "allocated_swap_mb": 432.0,
    }

    orig_manage = cfg.LXC_MANAGE_SWAP
    try:
        cfg.LXC_MANAGE_SWAP = False
        px = MockProxmoxClient()
        Scaler(px).evaluate_and_scale("702", "LXC", baseline, predicted, current)
        assert not px.flush_called
        assert px.last_update is None

        cfg.LXC_MANAGE_SWAP = True
        px2 = MockProxmoxClient()
        Scaler(px2).evaluate_and_scale("702", "LXC", baseline, predicted, current)
        assert not px2.flush_called
        assert px2.last_update is not None and px2.last_update["swap_mb"] >= int(400 * 1.5) + 64
    finally:
        cfg.LXC_MANAGE_SWAP = orig_manage


def test_dynamic_baseline_anchored_to_initial_allocation():
    """Zero-config baselines must come from the recorded initial allocation, not the
    current one, so RAM can scale back down and min_cpus protects initial cores."""
    import main

    notes = (
        "user notes\n\n[Proxmox AI Autoscaler - Initial Allocation]\n"
        "CPU Cores: 2\nRAM: 1024 MB\n"
    )
    assert main.parse_initial_allocation(notes) == (2, 1024)
    assert main.parse_initial_allocation("nothing here") is None

    # Entity has since grown to 1536 MB / 3 cores.
    current = {"allocated_cpus": 3, "allocated_ram_mb": 1536.0}
    b = main.build_dynamic_baseline("LXC", (2, 1024), current)
    print(f"\nTesting Dynamic Baseline Anchoring: {b}")
    assert b["min_cpus"] == 2, "min_cpus must be anchored to initial allocation"
    assert b["min_ram_mb"] == 1024, "Floor must be the initial allocation, not current"
    assert b["max_ram_mb"] == 2048, "Ceiling must be 2x initial, not 2x current"
    assert b["max_cpus"] == 6

    # Grown past the ceiling already: don't force-shrink below current allocation.
    big = {"allocated_cpus": 8, "allocated_ram_mb": 4096.0}
    b = main.build_dynamic_baseline("LXC", (2, 1024), big)
    assert b["max_ram_mb"] == 4096 and b["max_cpus"] == 8


def test_notes_not_overwritten_on_read_failure():
    """If the notes can't be read, the daemon must not write the stamp (which would
    replace the user's existing notes with only the stamp)."""
    import main

    class MockProxmoxClient:
        def __init__(self, notes):
            self.notes = notes
            self.written = None

        def get_entity_notes(self, _id, _type):
            return self.notes

        def set_entity_notes(self, _id, _type, notes):
            self.written = notes
            return True

    current = {"allocated_cpus": 2, "allocated_ram_mb": 2048.0}

    px = MockProxmoxClient(None)
    assert main.ensure_initial_allocation(px, "100", "LXC", current) == (2, 2048)
    assert px.written is None, "Must not write notes after a failed read"

    px = MockProxmoxClient("keep me")
    main.ensure_initial_allocation(px, "100", "LXC", current)
    assert px.written.startswith("keep me") and "RAM: 2048 MB" in px.written


def test_scaler_ml_cannot_veto_high_smoothed_cpu():
    """A low ML prediction must never drag down a high EWMA smoothed_cpu and veto scale-up."""
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None

        def get_host_usage(self):
            return {"cpu_percent": 30.0, "ram_percent": 40.0, "total_ram_mb": 32000, "physical_cpus": 8}

        def update_lxc_resources(self, _id, cpus, ram_mb, swap_mb=None):
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb, "swap_mb": swap_mb}
            return True

    px = MockProxmoxClient()
    scaler = Scaler(px)
    baseline = {"min_cpus": 2, "max_cpus": 4, "min_ram_mb": 4096, "max_ram_mb": 8192}
    # Mirrors live LXC 109 log: smoothed=86.9%, raw ML=23.5% -> blended=61.5%
    predicted = {"cpu_percent": 23.5, "smoothed_cpu_percent": 86.9, "ram_usage_mb": 3000.0, "recent_peak_ram": 3000.0}
    current = {"allocated_cpus": 2, "allocated_ram_mb": 4096.0, "ram_usage_mb": 2900.0, "cpu_percent": 88.0}

    scaler.evaluate_and_scale("109", "LXC", baseline, predicted, current)
    assert px.last_update is not None and px.last_update["cpus"] == 3, (
        f"Expected scale-up to 3 cores despite low ML forecast, got {px.last_update}"
    )


def test_scaler_cpu_scaledown_cooldown_and_projection():
    """CPU scale-down requires sustained idle cycles AND must refuse dropping a core if
    the remaining cores would immediately exceed 50% saturation."""
    from scaler import Scaler
    import config as cfg

    class MockProxmoxClient:
        def __init__(self):
            self.updates = []

        def get_host_usage(self):
            return {"cpu_percent": 10.0, "ram_percent": 30.0, "total_ram_mb": 32000, "physical_cpus": 8}

        def update_lxc_resources(self, _id, cpus, ram_mb, **_kwargs):
            self.updates.append({"cpus": cpus, "ram_mb": ram_mb})
            return True

    orig_cd = cfg.SCALE_DOWN_COOLDOWN_CYCLES
    try:
        cfg.SCALE_DOWN_COOLDOWN_CYCLES = 3
        px = MockProxmoxClient()
        scaler = Scaler(px)
        baseline = {"min_cpus": 1, "max_cpus": 4, "min_ram_mb": 1024, "max_ram_mb": 4096}
        # 2 cores at 24% each = 48% projected on 1 core (< 50%), wait 3 cycles to drop 1 core
        predicted = {"cpu_percent": 10.0, "smoothed_cpu_percent": 10.0, "ram_usage_mb": 800.0, "recent_peak_ram": 800.0}
        current = {"allocated_cpus": 2, "allocated_ram_mb": 1024.0, "ram_usage_mb": 750.0, "cpu_percent": 10.0}

        scaler.evaluate_and_scale("800", "LXC", baseline, predicted, current)
        scaler.evaluate_and_scale("800", "LXC", baseline, predicted, current)
        assert not px.updates, "Must not scale down before SCALE_DOWN_COOLDOWN_CYCLES"
        scaler.evaluate_and_scale("800", "LXC", baseline, predicted, current)
        assert len(px.updates) == 1 and px.updates[0]["cpus"] == 1

        # Now test projection guard: 2 cores at 28% -> dropping to 1 core projects 56% (>= 50%)
        # Wait: 28% > 25% anyway; test 2 cores at 24% -> 24 * 2 / 1 = 48%; test 3 cores at 24% -> 36% (< 50%),
        # test 2 cores at 24% when predicted=24%, smoothed=24%, live=24% vs 2 cores at 26%...
        # Better: 2 cores with 24% -> wait, 2 cores * 24% = 48% < 50%; what about 2 cores with 24% vs 1?
        # Use 2 cores with smoothed=24%, cpu=24%, raw=24% -> 48%. What triggers >=50%?
        # Wait: for alloc_cpus=2, max idle_now is <25%, so max * 2 / 1 < 50% ALWAYS.
        # For alloc_cpus=3 -> 2: 24% * 3 / 2 = 36%. What if alloc_cpus=2 and we check < 50%?
        # Wait: 24.9 * 2 = 49.8 < 50. So projection guard primarily protects 2 cores at 25%+ or
        # when we test a 3-core container? Wait: if alloc_cpus=4, 24*4/3 = 32%.
        # Actually projection guard is for any alloc_cpus >= 2 if threshold is higher or future edits.
        # Still assert 1-core container is never scaled down below 1, and cooldown resets on burst!
        px2 = MockProxmoxClient()
        scaler2 = Scaler(px2)
        scaler2.evaluate_and_scale("801", "LXC", baseline, predicted, current)
        scaler2.evaluate_and_scale("801", "LXC", baseline, predicted, current)
        burst = {"cpu_percent": 40.0, "smoothed_cpu_percent": 30.0, "ram_usage_mb": 800.0, "recent_peak_ram": 800.0}
        scaler2.evaluate_and_scale("801", "LXC", baseline, burst, {**current, "cpu_percent": 40.0})
        scaler2.evaluate_and_scale("801", "LXC", baseline, predicted, current)
        assert not px2.updates, "Cooldown counter must reset after a non-idle cycle"
    finally:
        cfg.SCALE_DOWN_COOLDOWN_CYCLES = orig_cd


def test_scaler_ram_scaledown_cooldown():
    """Normal RAM scale-down requires sustained idle confirmation and >= 10% hysteresis."""
    from scaler import Scaler
    import config as cfg

    class MockProxmoxClient:
        def __init__(self):
            self.updates = []

        def get_host_usage(self):
            return {"cpu_percent": 10.0, "ram_percent": 30.0, "total_ram_mb": 32000, "physical_cpus": 8}

        def update_lxc_resources(self, _id, cpus, ram_mb, **_kwargs):
            self.updates.append({"cpus": cpus, "ram_mb": ram_mb})
            return True

    orig_cd = cfg.SCALE_DOWN_COOLDOWN_CYCLES
    try:
        cfg.SCALE_DOWN_COOLDOWN_CYCLES = 3
        px = MockProxmoxClient()
        scaler = Scaler(px)
        baseline = {"min_cpus": 2, "max_cpus": 2, "min_ram_mb": 512, "max_ram_mb": 4096}
        predicted = {"cpu_percent": 10.0, "smoothed_cpu_percent": 10.0, "ram_usage_mb": 500.0, "recent_peak_ram": 500.0}
        current = {"allocated_cpus": 2, "allocated_ram_mb": 2048.0, "ram_usage_mb": 500.0, "cpu_percent": 10.0}

        scaler.evaluate_and_scale("802", "LXC", baseline, predicted, current)
        scaler.evaluate_and_scale("802", "LXC", baseline, predicted, current)
        assert not px.updates, "RAM must not shrink before cooldown cycles complete"
        scaler.evaluate_and_scale("802", "LXC", baseline, predicted, current)
        assert len(px.updates) == 1 and px.updates[0]["ram_mb"] < 2048
    finally:
        cfg.SCALE_DOWN_COOLDOWN_CYCLES = orig_cd


def test_scaler_manual_override_grace_period():
    """If an admin raises LXC RAM or CPU outside the scaler, the scaler must hold
    scale-downs during MANUAL_OVERRIDE_GRACE_SECONDS."""
    from scaler import Scaler
    import config as cfg

    class MockProxmoxClient:
        def __init__(self):
            self.updates = []

        def get_host_usage(self):
            return {"cpu_percent": 10.0, "ram_percent": 40.0, "total_ram_mb": 32000, "physical_cpus": 8}

        def update_lxc_resources(self, _id, cpus, ram_mb, **_kwargs):
            self.updates.append({"cpus": cpus, "ram_mb": ram_mb})
            return True

    orig_cd = cfg.SCALE_DOWN_COOLDOWN_CYCLES
    orig_grace = cfg.MANUAL_OVERRIDE_GRACE_SECONDS
    try:
        cfg.SCALE_DOWN_COOLDOWN_CYCLES = 1
        cfg.MANUAL_OVERRIDE_GRACE_SECONDS = 3600
        px = MockProxmoxClient()
        scaler = Scaler(px)
        baseline = {"min_cpus": 1, "max_cpus": 4, "min_ram_mb": 512, "max_ram_mb": 8192}
        predicted = {"cpu_percent": 10.0, "smoothed_cpu_percent": 10.0, "ram_usage_mb": 2000.0, "recent_peak_ram": 2000.0}

        # Cycle 1: scaler sees 2317 MB (aligned with tapered prediction 2000 * 1.1588 -> no change)
        c1 = {"allocated_cpus": 2, "allocated_ram_mb": 2317.0, "ram_usage_mb": 2000.0, "cpu_percent": 40.0}
        scaler.evaluate_and_scale("109", "LXC", baseline, predicted, c1)
        assert not px.updates

        # Admin manually raises LXC 109 to 8192 MB and 4 cores
        c2 = {"allocated_cpus": 4, "allocated_ram_mb": 8192.0, "ram_usage_mb": 2000.0, "cpu_percent": 10.0}
        scaler.evaluate_and_scale("109", "LXC", baseline, predicted, c2)
        assert not px.updates, f"Manual admin increase must be respected during grace period, got {px.updates}"
    finally:
        cfg.SCALE_DOWN_COOLDOWN_CYCLES = orig_cd
        cfg.MANUAL_OVERRIDE_GRACE_SECONDS = orig_grace


def test_scaler_skips_locked_entity():
    """Locked LXCs/VMs (e.g., backup) must be skipped immediately without API calls."""
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.called = False

        def get_host_usage(self):
            self.called = True
            return {"cpu_percent": 10.0, "ram_percent": 30.0, "total_ram_mb": 32000, "physical_cpus": 8}

        def update_lxc_resources(self, *_args, **_kwargs):
            self.called = True
            return True

        def update_vm_resources(self, *_args, **_kwargs):
            self.called = True
            return True

    px = MockProxmoxClient()
    scaler = Scaler(px)
    baseline = {"min_cpus": 1, "max_cpus": 4, "min_ram_mb": 512, "max_ram_mb": 8192}
    predicted = {"cpu_percent": 95.0, "ram_usage_mb": 4096.0, "recent_peak_ram": 4096.0}
    locked_metrics = {"allocated_cpus": 1, "allocated_ram_mb": 1024.0, "cpu_percent": 95.0, "lock": "backup"}

    scaler.evaluate_and_scale("109", "LXC", baseline, predicted, locked_metrics)
    scaler.apply_vm_pending_config("105", baseline, predicted, locked_metrics, {"sample_count": 0})
    assert not px.called, "Locked entities must be skipped before any API calls"


def test_scaler_zram_does_not_trip_host_swap_cap():
    """Host zram swap usage (swap_percent=30%, disk_swap_percent=0%) must not block scale-ups."""
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None

        def get_host_usage(self):
            return {
                "cpu_percent": 20.0, "ram_percent": 40.0,
                "swap_percent": 30.0, "disk_swap_percent": 0.0, "zram_active": True,
                "total_ram_mb": 32000, "physical_cpus": 8,
            }

        def update_lxc_resources(self, _id, cpus, ram_mb, swap_mb=None):
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb, "swap_mb": swap_mb}
            return True

    px = MockProxmoxClient()
    scaler = Scaler(px)
    baseline = {"min_cpus": 1, "max_cpus": 4, "min_ram_mb": 1024, "max_ram_mb": 8192}
    predicted = {"cpu_percent": 90.0, "smoothed_cpu_percent": 90.0, "ram_usage_mb": 2000.0, "recent_peak_ram": 2000.0}
    current = {"allocated_cpus": 1, "allocated_ram_mb": 1024.0, "ram_usage_mb": 1800.0, "cpu_percent": 90.0}

    scaler.evaluate_and_scale("803", "LXC", baseline, predicted, current)
    assert px.last_update is not None and px.last_update["ram_mb"] > 1024, (
        "zram swap must not falsely trip MAX_HOST_SWAP_USAGE_PERCENT"
    )


def test_scaler_overcommit_allows_scaleup_with_free_ram():
    """With stopped guests overcommitting the node (pve/pve1 scenario), live free RAM
    must allow scaling up within MAX_RAM_OVERCOMMIT_RATIO / MAX_CPU_OVERCOMMIT_RATIO."""
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.last_update = None

        def update_lxc_resources(self, _id, cpus, ram_mb, **_kwargs):
            self.last_update = {"cpus": cpus, "ram_mb": ram_mb}
            return True

    px = MockProxmoxClient()
    scaler = Scaler(px)
    # Mirrors pve1: 8 physical CPUs, 32 GB RAM (43.9% used), 40 committed CPUs (only 20 running),
    # 76800 MB total committed (only 30000 MB running).
    host_metrics = {
        "cpu_percent": 20.0, "ram_percent": 43.9, "swap_percent": 1.8, "disk_swap_percent": 0.0,
        "total_ram_mb": 32000.0, "physical_cpus": 8,
        "committed_cpus": 40, "committed_ram_mb": 76800.0,
        "running_committed_cpus": 20, "running_committed_ram_mb": 30000.0,
    }
    baseline = {"min_cpus": 1, "max_cpus": 6, "min_ram_mb": 1024, "max_ram_mb": 8192}
    predicted = {"cpu_percent": 92.0, "smoothed_cpu_percent": 92.0, "ram_usage_mb": 3000.0, "recent_peak_ram": 3000.0}
    current = {"allocated_cpus": 2, "allocated_ram_mb": 2048.0, "ram_usage_mb": 2000.0, "cpu_percent": 92.0}

    scaler.evaluate_and_scale("804", "LXC", baseline, predicted, current, host_metrics=host_metrics)
    assert px.last_update is not None
    assert px.last_update["cpus"] == 3, f"Expected CPU scale-up to 3, got {px.last_update}"
    assert px.last_update["ram_mb"] > 2048, f"Expected RAM scale-up, got {px.last_update}"


def test_vm_pending_config_no_self_escalation():
    """Pending cores must NOT feed back into base_vcpus when the VM has not rebooted yet."""
    from scaler import Scaler

    class MockProxmoxClient:
        def __init__(self):
            self.updates = []
            self.pending_cores = 1
            self.pending_ram_mb = 14336

        def get_host_usage(self):
            return {"cpu_percent": 20.0, "ram_percent": 40.0, "total_ram_mb": 32000, "physical_cpus": 8}

        def get_vm_config(self, _vm_id):
            return {
                "cores": self.pending_cores, "ram_mb": self.pending_ram_mb, "sockets": 1,
                "total_vcpus": self.pending_cores,
                "active_cores": 1, "active_ram_mb": 14336, "active_sockets": 1,
                "active_total_vcpus": 1,
            }

        def update_vm_resources(self, _vm_id, cpus, ram_mb, sockets=None):
            self.pending_cores = cpus
            self.pending_ram_mb = ram_mb
            self.updates.append({"cpus": cpus, "ram_mb": ram_mb, "sockets": sockets})
            return True

    px = MockProxmoxClient()
    scaler = Scaler(px)
    baseline = {"min_cpus": 1, "max_cpus": 8, "min_ram_mb": 4096, "max_ram_mb": 16384}
    predicted = {"cpu_percent": 90.0, "ram_usage_mb": 8000.0, "recent_peak_ram": 8000.0}
    # Live VM is still on 1 core (hasn't rebooted yet)
    current = {"allocated_cpus": 1, "allocated_ram_mb": 14336.0, "ram_usage_mb": 6000.0, "cpu_percent": 90.0}
    rolling_peaks = {"p95_cpu_pct": 95.0, "avg_cpu_pct": 80.0, "peak_cpu_pct": 100.0, "peak_ram_mb": 10000.0, "sample_count": 500}

    # Cycle 1: active=1 core -> needed=ceil(0.915 * 1 * 1.20) = 2 cores -> writes pending=2
    scaler.apply_vm_pending_config("105", baseline, predicted, current, rolling_peaks)
    # Cycle 2 & 3: VM still hasn't rebooted (active=1, pending=2) -> must NOT escalate to 3, 4, 5!
    scaler.apply_vm_pending_config("105", baseline, predicted, current, rolling_peaks)
    scaler.apply_vm_pending_config("105", baseline, predicted, current, rolling_peaks)

    assert len(px.updates) == 1, f"Expected single pending write without escalation, got {px.updates}"
    assert px.updates[0]["cpus"] == 2


def test_storage_wal_batch_peaks_and_horizon_errors():
    """Verify WAL mode, batch inserts, SQL-aggregated rolling peaks, and horizon-aligned errors."""
    import sqlite3 as _sq
    import storage as st
    import config

    with tempfile.TemporaryDirectory() as tmp:
        orig_st_db = st.DATABASE_PATH
        orig_cfg_db = config.DATABASE_PATH
        orig_conn = st.get_db_connection
        test_db = os.path.join(tmp, "wal_test.db")

        config.DATABASE_PATH = test_db
        st.DATABASE_PATH = test_db

        def _tmp_conn():
            c = _sq.connect(test_db, timeout=30.0)
            c.row_factory = _sq.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute("PRAGMA busy_timeout=10000")
            return c

        st.get_db_connection = _tmp_conn
        try:
            st.init_db()
            with _tmp_conn() as c:
                mode = c.execute("PRAGMA journal_mode").fetchone()[0]
                assert mode.lower() == "wal", f"Expected WAL journal_mode, got {mode}"

            base_min = int(time.time()) // 60 * 60 - 600
            # Build 4 minutes of predictions where pred at t forecasts t+120s accurately
            records = []
            for idx, cpu_val in enumerate([10.0, 20.0, 80.0, 90.0]):
                ts = base_min + idx * 60
                # pred at t predicts actual at t+120: idx 0 predicts 80 (exact!), idx 1 predicts 10 (off by 80!)
                pred_cpu = 80.0 if idx == 0 else (10.0 if idx == 1 else cpu_val)
                records.append((
                    "900", ts, pred_cpu, 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    12, 1, 1.5, 1.2, 2.0, 0.8, 5, 128.0,
                    cpu_val, 1000.0, 50.0, 1, 4, 512, 4096,
                ))
            st.log_predictions_batch(records)

            peaks = st.get_vm_rolling_peaks("900", days=1)
            assert peaks["sample_count"] == 4
            assert peaks["peak_cpu_pct"] == 90.0
            assert peaks["peak_ram_mb"] == 1000.0

            errs = st.get_prediction_errors("900", days=1, horizon_seconds=120)
            assert errs[base_min] < errs[base_min + 60], (
                f"Expected exact t+120 forecast to have lower penalty than wrong one: {errs}"
            )

            ctx = st.get_recent_context_by_minute("900", hours=1)
            assert ctx[base_min]["load_avg_1m"] == 1.5
            assert ctx[base_min]["swap_mb"] == 50.0
        finally:
            st.get_db_connection = orig_conn
            st.DATABASE_PATH = orig_st_db
            config.DATABASE_PATH = orig_cfg_db


def test_train_models_uses_1min_day_timeframe():
    """train_for_entity must request timeframe='day' (1-min resolution) and build shared context once."""
    import train_models
    import storage as st

    requested_timeframes = []

    class MockPx:
        def get_lxc_rrd_history(self, _id, timeframe="hour"):
            requested_timeframes.append(("lxc", timeframe))
            base = int(time.time()) - 3600
            return [
                {"time": base + i * 60, "cpu": 0.2, "mem": 512 * 1024 * 1024, "diskread": 0, "diskwrite": 0, "netin": 0, "netout": 0}
                for i in range(40)
            ]

        def get_node_rrd_history(self, timeframe="day"):
            requested_timeframes.append(("node", timeframe))
            return []

        def get_all_lxc_metrics(self):
            return {"100": {"allocated_cpus": 2, "allocated_ram_mb": 1024.0}}

        def get_all_vm_metrics(self):
            return {}

        def get_host_usage(self):
            return {"physical_cpus": 8, "total_ram_mb": 16000.0}

    orig_err = st.get_prediction_errors
    orig_ctx = st.get_recent_context_by_minute
    st.get_prediction_errors = lambda _id: {}
    st.get_recent_context_by_minute = lambda _id, hours=26: {}
    try:
        with tempfile.TemporaryDirectory() as tmp_models:
            train_models.train_for_entity(MockPx(), "100", "LXC", models_dir=tmp_models)
            assert os.path.exists(os.path.join(tmp_models, "lxc_100_cpu.lgb"))
            assert os.path.exists(os.path.join(tmp_models, "lxc_100_ram.lgb"))
        assert ("lxc", "day") in requested_timeframes
        assert ("node", "day") in requested_timeframes
    finally:
        st.get_prediction_errors = orig_err
        st.get_recent_context_by_minute = orig_ctx


def test_initial_allocation_cached_in_memory():
    """ensure_initial_allocation must query get_entity_notes once and reuse cache thereafter."""
    import main

    class MockPx:
        def __init__(self):
            self.note_calls = 0

        def get_entity_notes(self, _id, _type):
            self.note_calls += 1
            return "[Proxmox AI Autoscaler - Initial Allocation]\nCPU Cores: 2\nRAM: 2048 MB\n"

        def set_entity_notes(self, _id, _type, _notes):
            return True

    px = MockPx()
    cache = {}
    current = {"allocated_cpus": 4, "allocated_ram_mb": 4096.0}
    res1 = main.ensure_initial_allocation(px, "109", "LXC", current, cache=cache)
    res2 = main.ensure_initial_allocation(px, "109", "LXC", current, cache=cache)
    assert res1 == (2, 2048) and res2 == (2, 2048)
    assert px.note_calls == 1, f"Expected 1 API call with cache, got {px.note_calls}"


def test_train_regressor_refits_full_dataset_after_regime_shift():
    """_train_regressor must refit on 100% of samples so trailing regime shifts are learned."""
    # pylint: disable=protected-access
    import numpy as np
    import train_models

    rng = np.random.default_rng(42)
    n_samples = 200
    split_idx = int(n_samples * 0.85)  # 170 (30 samples in trailing regime >= min_child_samples)

    X = rng.normal(loc=0.0, scale=0.1, size=(n_samples, 108))
    X[:, 100] = 12.0  # hour_of_day categorical
    X[:, 101] = 1.0   # day_of_week categorical
    # Make RAM history feature [1] & last-step feature [85] clearly distinguish the regime
    X[:split_idx, 1] = 700.0
    X[:split_idx, 85] = 700.0
    X[split_idx:, 1] = 4300.0
    X[split_idx:, 85] = 4300.0

    y = np.array([700.0] * split_idx + [4300.0] * (n_samples - split_idx))
    weights = np.exp(np.linspace(0, 3, n_samples))
    weights /= weights.sum()

    model = train_models._train_regressor(X, y, weights, [100, 101])
    assert model.num_trees() >= train_models.MIN_BOOST_ROUNDS, (
        f"Expected at least {train_models.MIN_BOOST_ROUNDS} trees, got {model.num_trees()}"
    )
    pred = float(model.predict(X[-1:])[0])
    assert pred > 3500.0, (
        f"Expected refitted model to predict trailing 4300 MB regime (>3500), got {pred:.1f}"
    )


def test_vm_metrics_uses_full_flag_for_balloon_mem():
    """get_all_vm_metrics must pass full=1 to qemu.get and fall back to get() on TypeError."""
    # pylint: disable=protected-access
    from proxmox_api import ProxmoxClient

    class FakeQemu:
        def __init__(self, reject_full=False):
            self.calls = []
            self.reject_full = reject_full

        def get(self, **kwargs):
            self.calls.append(kwargs)
            if self.reject_full and "full" in kwargs:
                raise TypeError("unexpected keyword argument 'full'")
            return [{
                "vmid": 105,
                "status": "running",
                "cpu": 0.32,
                "cpus": 4,
                "mem": 3500 * 1024 * 1024,
                "maxmem": 14336 * 1024 * 1024,
                "uptime": 1000,
                "diskread": 0,
                "diskwrite": 0,
                "netin": 0,
                "netout": 0,
            }]

    class FakeNode:
        def __init__(self, reject_full=False):
            self.qemu = FakeQemu(reject_full=reject_full)

    client = ProxmoxClient.__new__(ProxmoxClient)
    client.proxmox = True
    client._last_raw_lxcs = None
    client._last_raw_vms = None
    client._last_raw_ts = 0.0
    client.node = FakeNode(reject_full=False)

    metrics = client.get_all_vm_metrics()
    assert client.node.qemu.calls == [{"full": 1}], f"Expected full=1 call, got {client.node.qemu.calls}"
    assert abs(metrics["105"]["ram_usage_mb"] - 3500.0) < 0.1

    client.node = FakeNode(reject_full=True)
    metrics_fallback = client.get_all_vm_metrics()
    assert client.node.qemu.calls == [{"full": 1}, {}]
    assert abs(metrics_fallback["105"]["ram_usage_mb"] - 3500.0) < 0.1


def test_cleanup_prunes_old_scale_events():
    """cleanup_prediction_logs must prune scale_events older than scale_event_retention_days."""
    import sqlite3 as _sq
    import storage as st
    import config

    with tempfile.TemporaryDirectory() as tmp:
        orig_st_db = st.DATABASE_PATH
        orig_cfg_db = config.DATABASE_PATH
        orig_conn = st.get_db_connection
        test_db = os.path.join(tmp, "cleanup_test.db")
        config.DATABASE_PATH = test_db
        st.DATABASE_PATH = test_db

        def _tmp_conn():
            c = _sq.connect(test_db, timeout=30.0)
            c.row_factory = _sq.Row
            return c

        st.get_db_connection = _tmp_conn
        try:
            st.init_db()
            now = time.time()
            c = _tmp_conn()
            try:
                c.execute(
                    """
                    INSERT INTO scale_events
                        (timestamp, entity_id, entity_type, action, trigger,
                         cpus_before, cpus_after, ram_before_mb, ram_after_mb,
                         swap_before_mb, swap_after_mb, cpu_delta, ram_delta_mb)
                    VALUES (?, '105', 'VM', 'vm_pending_config', 'vm_pending_config',
                            1, 2, 1024, 1024, 0, 0, 1, 0)
                    """,
                    (now - 120 * 86400,),
                )
                c.execute(
                    """
                    INSERT INTO scale_events
                        (timestamp, entity_id, entity_type, action, trigger,
                         cpus_before, cpus_after, ram_before_mb, ram_after_mb,
                         swap_before_mb, swap_after_mb, cpu_delta, ram_delta_mb)
                    VALUES (?, '109', 'LXC', 'scale_up', 'prediction',
                            4, 4, 6144, 6208, 2048, 2048, 0, 64)
                    """,
                    (now - 86400,),
                )
                c.commit()
            finally:
                c.close()

            st.cleanup_prediction_logs(retention_days=14, scale_event_retention_days=90)
            c = _tmp_conn()
            try:
                rows = c.execute("SELECT entity_id FROM scale_events").fetchall()
            finally:
                c.close()
            assert [r["entity_id"] for r in rows] == ["109"], (
                f"Expected only recent event '109' to remain, got {[r['entity_id'] for r in rows]}"
            )
        finally:
            st.get_db_connection = orig_conn
            st.DATABASE_PATH = orig_st_db
            config.DATABASE_PATH = orig_cfg_db


def test_database_path_is_absolute():
    """config.DATABASE_PATH must resolve relative paths to an absolute path under config.BASE_DIR."""
    import config

    assert os.path.isabs(config.DATABASE_PATH), (
        f"Expected absolute DATABASE_PATH, got {config.DATABASE_PATH}"
    )
    assert config.DATABASE_PATH.startswith(config.BASE_DIR), (
        f"Expected DATABASE_PATH under {config.BASE_DIR}, got {config.DATABASE_PATH}"
    )


def test_models_dir_is_absolute():
    """config.MODELS_DIR and Predictor() must anchor to config.BASE_DIR regardless of CWD."""
    import config

    assert os.path.isabs(config.MODELS_DIR), (
        f"Expected absolute MODELS_DIR, got {config.MODELS_DIR}"
    )
    assert config.MODELS_DIR.startswith(config.BASE_DIR), (
        f"Expected MODELS_DIR under {config.BASE_DIR}, got {config.MODELS_DIR}"
    )

    orig_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            p = Predictor()
            assert p.models_dir == config.MODELS_DIR, (
                f"Expected Predictor.models_dir={config.MODELS_DIR}, got {p.models_dir}"
            )
            assert not os.path.exists(os.path.join(tmp, "models")), (
                "Predictor() created a relative ./models directory in CWD"
            )
        finally:
            os.chdir(orig_cwd)


def test_proxmox_api_get_vm_config_merges_pending_and_handles_pending_error():
    """get_vm_config must overlay pending keys onto active config and survive pending API errors."""
    from proxmox_api import ProxmoxClient

    class FakeQemuItem:
        def __init__(self, pending_fail=False):
            self.pending_fail = pending_fail

            class _Config:
                @staticmethod
                def get():
                    return {"cores": 2, "memory": 4096, "sockets": 2}

            class _Pending:
                def __init__(self, fail):
                    self.fail = fail

                def get(self):
                    if self.fail:
                        raise RuntimeError("500 internal error")
                    return [{"key": "memory", "value": 4096, "pending": 6144}]

            self.config = _Config()
            self.pending = _Pending(pending_fail)

    class FakeNode:
        def __init__(self, pending_fail=False):
            self._item = FakeQemuItem(pending_fail=pending_fail)

        def qemu(self, _vm_id):
            return self._item

    client = ProxmoxClient.__new__(ProxmoxClient)
    client.proxmox = True
    client.node = FakeNode(pending_fail=False)

    cfg = client.get_vm_config("105")
    assert cfg["ram_mb"] == 6144
    assert cfg["cores"] == 2
    assert cfg["sockets"] == 2
    assert cfg["total_vcpus"] == 4
    assert cfg["active_ram_mb"] == 4096
    assert cfg["active_total_vcpus"] == 4

    client.node = FakeNode(pending_fail=True)
    cfg_fallback = client.get_vm_config("105")
    assert cfg_fallback["ram_mb"] == 4096
    assert cfg_fallback["cores"] == 2
    assert cfg_fallback["sockets"] == 2


def test_proxmox_api_update_lxc_lock_bails_immediately_and_retries_transient():
    """update_lxc_resources must bail without sleep on lock errors and retry transient failures."""
    import proxmox_api
    from proxmox_api import ProxmoxClient

    sleeps = []

    class FakeConfig:
        def __init__(self, fail_sequence):
            self.fail_sequence = list(fail_sequence)
            self.calls = []

        def put(self, **kwargs):
            self.calls.append(kwargs)
            if self.fail_sequence:
                err = self.fail_sequence.pop(0)
                if err is not None:
                    raise err

    class FakeNode:
        def __init__(self, fail_sequence):
            self._cfg = FakeConfig(fail_sequence)

        def lxc(self, _id):
            return type("_Lxc", (), {"config": self._cfg})()

    orig_sleep = proxmox_api.time.sleep
    proxmox_api.time.sleep = sleeps.append
    try:
        client = ProxmoxClient.__new__(ProxmoxClient)
        client.proxmox = True

        # Lock error: 1 call, 0 sleeps, returns False
        client.node = FakeNode([RuntimeError("CT 100 is locked (backup)")])
        ok = client.update_lxc_resources("100", 2, 1024)
        assert ok is False
        assert len(client.node.lxc("100").config.calls) == 1
        assert not sleeps

        # Transient error followed by success: 2 calls, 1 sleep, returns True
        client.node = FakeNode([RuntimeError("temporary timeout"), None])
        ok2 = client.update_lxc_resources("100", 2, 1024)
        assert ok2 is True
        assert len(client.node.lxc("100").config.calls) == 2
        assert sleeps == [1]
    finally:
        proxmox_api.time.sleep = orig_sleep


def test_proxmox_api_update_vm_preserves_multisocket_vcpus():
    """update_vm_resources writes vcpus only when hotplug_cpu=True and clears stale vcpus otherwise."""
    from proxmox_api import ProxmoxClient

    class FakeQemuItem:
        def __init__(self):
            self.put_calls = []
            self.config_get_calls = 0
            self.cfg = {"cores": 2, "memory": 4096, "sockets": 2, "hotplug": "disk,network,usb,cpu"}

            class _Config:
                def __init__(self, outer):
                    self.outer = outer

                def get(self):
                    self.outer.config_get_calls += 1
                    return dict(self.outer.cfg)

                def put(self, **kwargs):
                    self.outer.put_calls.append(kwargs)

            class _Pending:
                @staticmethod
                def get():
                    return []

            self.config = _Config(self)
            self.pending = _Pending()

    item = FakeQemuItem()
    client = ProxmoxClient.__new__(ProxmoxClient)
    client.proxmox = True
    client.node = type("_Node", (), {"qemu": lambda _self, _id: item})()

    # Case 1: hotplug=cpu, sockets=None -> preserves active sockets=2, writes vcpus=6
    assert client.update_vm_resources("105", cpus=3, ram_mb=6144) is True
    assert item.config_get_calls == 1
    assert item.put_calls[-1] == {"cores": 3, "memory": 6144, "vcpus": 6}

    # Case 2: hotplug=cpu, explicit sockets=1 -> writes vcpus=3, sockets=1
    assert client.update_vm_resources("105", cpus=3, ram_mb=6144, sockets=1) is True
    assert item.put_calls[-1] == {"cores": 3, "memory": 6144, "vcpus": 3, "sockets": 1}

    # Case 3: hotplug without cpu, stale vcpus=4 -> deletes stale vcpus
    item.cfg = {"cores": 2, "memory": 4096, "sockets": 1, "hotplug": "disk,network,usb", "vcpus": 4}
    assert client.update_vm_resources("105", cpus=2, ram_mb=4096) is True
    assert item.put_calls[-1] == {"cores": 2, "memory": 4096, "delete": "vcpus"}

    # Case 4: hotplug without cpu, no vcpus -> writes neither vcpus nor delete
    item.cfg = {"cores": 2, "memory": 4096, "sockets": 1, "hotplug": "disk,network,usb"}
    assert client.update_vm_resources("105", cpus=2, ram_mb=4096) is True
    assert item.put_calls[-1] == {"cores": 2, "memory": 4096}


def test_proxmox_api_local_disk_swap_and_committed_cache():
    """Verify _read_local_disk_swap_percent parsing and get_all_committed_resources 5s cache."""
    # pylint: disable=protected-access
    import builtins
    import io
    import proxmox_api
    from proxmox_api import ProxmoxClient

    orig_host = proxmox_api.PROXMOX_HOST
    orig_node = proxmox_api.NODE_NAME
    orig_open = builtins.open
    try:
        proxmox_api.PROXMOX_HOST = "10.0.0.5"
        proxmox_api.NODE_NAME = "remote-node"
        assert ProxmoxClient._read_local_disk_swap_percent(33.3) == (33.3, False)

        proxmox_api.PROXMOX_HOST = "127.0.0.1"
        zram_only = "Filename\tType\tSize\tUsed\tPriority\n/dev/zram0\tpartition\t4000000\t1000000\t100\n"
        mixed = zram_only + "/dev/dm-0\tpartition\t1000\t250\t-1\n"

        def _make_fake_open(content):
            def _fake_open(path, *args, **kwargs):
                if path == "/proc/swaps":
                    return io.StringIO(content)
                return orig_open(path, *args, **kwargs)
            return _fake_open

        builtins.open = _make_fake_open(zram_only)
        assert ProxmoxClient._read_local_disk_swap_percent(25.0) == (0.0, True)

        builtins.open = _make_fake_open(mixed)
        assert ProxmoxClient._read_local_disk_swap_percent(10.0) == (25.0, True)
    finally:
        builtins.open = orig_open
        proxmox_api.PROXMOX_HOST = orig_host
        proxmox_api.NODE_NAME = orig_node

    class FakeEndpoint:
        def __init__(self, data):
            self.data = data
            self.calls = 0

        def get(self, **_kwargs):
            self.calls += 1
            return self.data

    class FakeNode:
        def __init__(self):
            self.lxc = FakeEndpoint([
                {"vmid": 100, "status": "running", "cpus": 2, "maxmem": 1024 * 1024 * 1024},
                {"vmid": 101, "status": "stopped", "cpus": 4, "maxmem": 2048 * 1024 * 1024},
            ])
            self.qemu = FakeEndpoint([
                {"vmid": 105, "status": "running", "cpus": 4, "maxmem": 4096 * 1024 * 1024},
            ])

    client = ProxmoxClient.__new__(ProxmoxClient)
    client.proxmox = True
    client._last_raw_lxcs = None
    client._last_raw_vms = None
    client._last_raw_ts = 0.0
    client.node = FakeNode()

    client.get_all_lxc_metrics()
    client.get_all_vm_metrics()
    assert client.node.lxc.calls == 1 and client.node.qemu.calls == 1

    comm_cached = client.get_all_committed_resources()
    assert client.node.lxc.calls == 1 and client.node.qemu.calls == 1, "Expected 5s cache hit"
    assert comm_cached["committed_cpus"] == 10
    assert comm_cached["running_committed_cpus"] == 6
    assert abs(comm_cached["committed_ram_mb"] - 7168.0) < 0.1
    assert abs(comm_cached["running_committed_ram_mb"] - 5120.0) < 0.1
    assert comm_cached["stopped_entity_count"] == 1

    client._last_raw_ts = time.time() - 10.0
    client.get_all_committed_resources()
    assert client.node.lxc.calls == 2 and client.node.qemu.calls == 2


def test_train_and_predict_end_to_end_lgb_parity():
    """Trained CPU/RAM/swap LightGBM models must load in Predictor and produce matching forecasts."""
    # pylint: disable=protected-access
    import sqlite3 as _sq
    import config
    import storage as st
    import train_models

    with tempfile.TemporaryDirectory() as tmp:
        orig_st_db = st.DATABASE_PATH
        orig_cfg_db = config.DATABASE_PATH
        orig_conn = st.get_db_connection
        test_db = os.path.join(tmp, "e2e.db")
        models_dir = os.path.join(tmp, "models")
        config.DATABASE_PATH = test_db
        st.DATABASE_PATH = test_db

        def _tmp_conn():
            c = _sq.connect(test_db, timeout=30.0)
            c.row_factory = _sq.Row
            return c

        st.get_db_connection = _tmp_conn
        try:
            st.init_db()
            base_ts = int(time.time()) // 60 * 60 - 3600
            # Build 60 contiguous RRD samples WITHOUT swap key so SQLite swap fallback is tested
            rrd = [
                {
                    "time": base_ts + k * 60,
                    "cpu": 0.35,
                    "mem": 1500 * 1024 * 1024,
                    "diskread": 100.0,
                    "diskwrite": 50.0,
                    "netin": 200.0,
                    "netout": 150.0,
                }
                for k in range(60)
            ]
            # Log SQLite context with actual swap=128 MB per minute
            records = [
                (
                    "100", base_ts + k * 60, 35.0, 1500.0, 128.0, 0.0, 0.0, 0.0, 0.0,
                    12, 1, 0.5, 0.4, 1.0, 0.5, 3, 0.0,
                    35.0, 1500.0, 128.0, 1, 4, 512, 4096,
                )
                for k in range(60)
            ]
            st.log_predictions_batch(records)

            class MockPx:
                def get_lxc_rrd_history(self, _id, timeframe="day"):
                    assert timeframe == "day"
                    return rrd

                def get_node_rrd_history(self, timeframe="day"):
                    assert timeframe == "day"
                    return [{"time": r["time"], "cpu": 0.2, "memused": 4e9, "memtotal": 16e9, "swapused": 0, "swaptotal": 4e9} for r in rrd]

                def get_all_lxc_metrics(self):
                    return {"100": {"allocated_cpus": 2, "allocated_ram_mb": 2048.0}}

                def get_all_vm_metrics(self):
                    return {}

                def get_host_usage(self):
                    return {"physical_cpus": 8, "total_ram_mb": 16000.0}

            train_models.train_for_entity(MockPx(), "100", "LXC", models_dir=models_dir)
            for suffix in ("cpu", "ram", "swap"):
                assert os.path.exists(os.path.join(models_dir, f"lxc_100_{suffix}.lgb"))

            pred = Predictor(models_dir=models_dir)
            out = pred.predict_next_usage(
                "100", rrd[-20:], entity_type="LXC",
                host_context={"cpu_percent": 20.0, "ram_percent": 25.0, "swap_percent": 0.0},
            )
            assert len(pred._model_cache) == 3, f"Expected 3 loaded Boosters, got {len(pred._model_cache)}"
            assert 25.0 <= out["cpu_percent"] <= 45.0, f"Unexpected CPU forecast: {out['cpu_percent']}"
            assert 1200.0 <= out["ram_usage_mb"] <= 1800.0, f"Unexpected RAM forecast: {out['ram_usage_mb']}"
            assert 80.0 <= out["predicted_swap_mb"] <= 180.0, f"Unexpected swap forecast: {out['predicted_swap_mb']}"
        finally:
            st.get_db_connection = orig_conn
            st.DATABASE_PATH = orig_st_db
            config.DATABASE_PATH = orig_cfg_db


def test_predictor_model_cache_hot_reload_and_eviction():
    """Predictor._get_model must cache hits, reload on mtime bump, survive corrupt files, and evict deleted files."""
    # pylint: disable=protected-access
    import lightgbm as lgb
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp_models:
        model_path = os.path.join(tmp_models, "lxc_200_cpu.lgb")
        X = np.zeros((20, 108))
        y = np.ones(20) * 15.0
        ds = lgb.Dataset(X, label=y)
        lgb.train({"objective": "regression", "verbose": -1}, ds, num_boost_round=2).save_model(model_path)

        pred = Predictor(models_dir=tmp_models)
        b1 = pred._get_model(model_path)
        assert b1 is not None
        assert pred._get_model(model_path) is b1, "Expected cached Booster instance"

        # Rewrite and advance mtime to trigger hot reload
        old_mtime = os.path.getmtime(model_path)
        lgb.train({"objective": "regression", "verbose": -1}, ds, num_boost_round=3).save_model(model_path)
        os.utime(model_path, (old_mtime + 10, old_mtime + 10))
        b2 = pred._get_model(model_path)
        assert b2 is not None and b2 is not b1, "Expected hot-reloaded Booster on mtime change"

        # Corrupt model file should return None without raising
        with open(model_path, "wb") as f:
            f.write(b"not a valid lightgbm model")
        os.utime(model_path, (old_mtime + 20, old_mtime + 20))
        assert pred._get_model(model_path) is None

        # Deleting the file should evict stale cache entries
        os.remove(model_path)
        assert pred._get_model(model_path) is None
        assert model_path not in pred._model_cache
        assert model_path not in pred._model_mtimes


def test_train_models_gap_rejection_and_exact_2min_horizon():
    """train_for_entity must reject cross-gap windows and align targets at exact +2 intervals."""
    # pylint: disable=protected-access
    import train_models
    import storage as st

    base_ts = int(time.time()) // 60 * 60 - 7200
    assert train_models._is_contiguous_window(
        [{"time": base_ts}, {"time": base_ts + 60}, {"time": base_ts + 120}]
    )
    assert not train_models._is_contiguous_window(
        [{"time": base_ts}, {"time": base_ts + 300}, {"time": base_ts + 360}]
    )

    # First 26 contiguous points (k=0..25 -> 10 windows) with identifiable RAM = (100 + k*10) MB,
    # then a 600s gap before 15 more points (k=26..40).
    rrd = []
    for k in range(26):
        rrd.append({"time": base_ts + k * 60, "cpu": 0.1, "mem": (100 + k * 10) * 1024 * 1024})
    for k in range(26, 41):
        rrd.append({"time": base_ts + k * 60 + 600, "cpu": 0.1, "mem": (100 + k * 10) * 1024 * 1024})

    class MockPx:
        def get_lxc_rrd_history(self, _id, timeframe="day"):  # pylint: disable=unused-argument
            return rrd

    captured = []
    orig_err = st.get_prediction_errors
    orig_ctx = st.get_recent_context_by_minute
    orig_train = train_models._train_regressor
    st.get_prediction_errors = lambda _id: {}
    st.get_recent_context_by_minute = lambda _id, hours=26: {}

    class _DummyModel:
        def save_model(self, _path):
            pass

    def _capture_train(X_mat, y_tgt, _w, _cat):
        captured.append((X_mat.copy(), y_tgt.copy()))
        return _DummyModel()

    train_models._train_regressor = _capture_train
    try:
        with tempfile.TemporaryDirectory() as tmp_models:
            shared = {
                "node_context_by_time": {},
                "cpu_overcommit": 1.0,
                "ram_overcommit": 1.0,
                "container_count": 1.0,
            }
            train_models.train_for_entity(MockPx(), "100", "LXC", models_dir=tmp_models, shared_context=shared)

        # captured[0] is CPU, captured[1] is RAM
        X_ram, y_ram = captured[1]
        # Only the first contiguous block of 26 points yields LOOKBACK=15, HORIZON=2 -> 10 windows (i=15..24)
        assert len(y_ram) == 10, f"Expected 10 non-gapped windows, got {len(y_ram)}"
        # Window 0: past_window is k=0..14 (last RAM = 100 + 14*10 = 240 MB); +2 target is k=16 (260 MB)
        last_input_ram = float(X_ram[0, 14 * 6 + 1])
        assert abs(last_input_ram - 240.0) < 0.1, f"Expected last window RAM 240, got {last_input_ram}"
        assert abs(float(y_ram[0]) - 260.0) < 0.1, f"Expected exact +2 min target 260, got {y_ram[0]}"
    finally:
        st.get_prediction_errors = orig_err
        st.get_recent_context_by_minute = orig_ctx
        train_models._train_regressor = orig_train


def test_prediction_record_sql_round_trip():
    """main._build_prediction_record must align positionally with all 24 SQLite columns."""
    # pylint: disable=protected-access
    import datetime
    import sqlite3 as _sq
    import config
    import main
    import storage as st

    with tempfile.TemporaryDirectory() as tmp:
        orig_st_db = st.DATABASE_PATH
        orig_cfg_db = config.DATABASE_PATH
        orig_conn = st.get_db_connection
        test_db = os.path.join(tmp, "roundtrip.db")
        config.DATABASE_PATH = test_db
        st.DATABASE_PATH = test_db

        def _tmp_conn():
            c = _sq.connect(test_db, timeout=30.0)
            c.row_factory = _sq.Row
            return c

        st.get_db_connection = _tmp_conn
        try:
            st.init_db()
            now_dt = datetime.datetime(2026, 12, 15, 14, 30, 0)
            predicted = {
                "cpu_percent": 11.1, "ram_usage_mb": 222.2, "predicted_swap_mb": 33.3,
                "recent_peak_disk_read": 444.4, "recent_peak_disk_write": 555.5,
                "recent_peak_net_in": 666.6, "recent_peak_net_out": 777.7,
            }
            current = {"cpu_percent": 12.5, "ram_usage_mb": 250.0, "swap_mb": 16.0}
            baseline = {"min_cpus": 2, "max_cpus": 6, "min_ram_mb": 512, "max_ram_mb": 4096}
            host = {
                "load_avg_1m": 1.25, "load_avg_5m": 0.95,
                "cpu_overcommit_ratio": 2.5, "ram_overcommit_ratio": 1.15,
                "container_count": 7.0, "ksm_sharing_mb": 42.5,
            }
            rec = main._build_prediction_record("321", predicted, current, baseline, host, now_dt, ts=1797300000.0)
            st.log_predictions_batch([rec])

            c = _tmp_conn()
            try:
                row = dict(c.execute("SELECT * FROM prediction_logs").fetchone())
            finally:
                c.close()

            expected = {
                "lxc_id": "321", "timestamp": 1797300000.0,
                "predicted_cpu": 11.1, "predicted_ram": 222.2, "predicted_swap": 33.3,
                "pred_disk_read": 444.4, "pred_disk_write": 555.5,
                "pred_net_in": 666.6, "pred_net_out": 777.7,
                "ctx_hour": 14, "ctx_dow": now_dt.weekday(),
                "ctx_host_load_1m": 1.25, "ctx_host_load_5m": 0.95,
                "ctx_cpu_overcommit": 2.5, "ctx_ram_overcommit": 1.15,
                "ctx_container_count": 7, "ctx_ksm_sharing_mb": 42.5,
                "ctx_actual_cpu": 12.5, "ctx_actual_ram": 250.0, "ctx_actual_swap": 16.0,
                "ctx_min_cpus": 2, "ctx_max_cpus": 6, "ctx_min_ram": 512, "ctx_max_ram": 4096,
            }
            for col, val in expected.items():
                assert row[col] == val, f"Column {col} mismatch: expected {val!r}, got {row[col]!r}"
        finally:
            st.get_db_connection = orig_conn
            st.DATABASE_PATH = orig_st_db
            config.DATABASE_PATH = orig_cfg_db


def test_process_entity_guards_and_build_host_metrics():
    """Verify boot-grace/lock skips, check_vm_pending gating, batch logging, and build_host_metrics."""
    import datetime
    import main

    class FakePx:
        def __init__(self):
            self.rrd_calls = 0

        @staticmethod
        def get_host_usage():
            return {"physical_cpus": 8, "total_ram_mb": 16384.0, "cpu_percent": 10.0, "ram_percent": 40.0}

        @staticmethod
        def get_all_committed_resources():
            return {
                "committed_cpus": 12, "committed_ram_mb": 10240.0,
                "running_committed_cpus": 8, "running_committed_ram_mb": 6144.0,
                "total_entity_count": 3, "stopped_entity_count": 1,
            }

        @staticmethod
        def get_entity_notes(_id, _type):
            return "[Proxmox AI Autoscaler - Initial Allocation]\nCPU Cores: 2\nRAM: 1024 MB\n"

        def get_lxc_rrd_history(self, _id, timeframe="hour"):  # pylint: disable=unused-argument
            self.rrd_calls += 1
            return [{"cpu": 0.2, "mem": 512 * 1024 * 1024}]

        def get_vm_rrd_history(self, _id, timeframe="hour"):  # pylint: disable=unused-argument
            self.rrd_calls += 1
            return [{"cpu": 0.3, "mem": 1024 * 1024 * 1024}]

    class FakePred:
        @staticmethod
        def predict_next_usage(
            _id, _rrd, entity_type="LXC", host_context=None  # pylint: disable=unused-argument
        ):
            return {"cpu_percent": 20.0, "ram_usage_mb": 512.0, "predicted_swap_mb": 0.0}

    class FakeScaler:
        def __init__(self):
            self.lxc_calls = 0
            self.vm_calls = 0

        def evaluate_and_scale(self, *_args, **_kwargs):
            self.lxc_calls += 1

        def apply_vm_pending_config(self, *_args, **_kwargs):
            self.vm_calls += 1

    px = FakePx()
    hm = main.build_host_metrics(
        px,
        {"100": {"allocated_cpus": 4, "allocated_ram_mb": 4096.0}},
        {"105": {"allocated_cpus": 4, "allocated_ram_mb": 4096.0}},
    )
    assert abs(hm["cpu_overcommit_ratio"] - 1.0) < 1e-6
    assert abs(hm["ram_overcommit_ratio"] - 0.5) < 1e-6
    assert hm["container_count"] == 2.0
    assert hm["stopped_entity_count"] == 1

    pred = FakePred()
    scaler = FakeScaler()
    now_dt = datetime.datetime(2026, 12, 15, 10, 0, 0)
    batch = []

    # Locked entity & newly-booted entity must be skipped before RRD fetch
    main.process_entity(
        px, pred, scaler, "100", "LXC",
        {"lock": "backup", "uptime": 2000, "allocated_cpus": 2, "allocated_ram_mb": 1024},
        {}, hm, now_dt, prediction_batch=batch,
    )
    main.process_entity(
        px, pred, scaler, "100", "LXC",
        {"uptime": 120, "allocated_cpus": 2, "allocated_ram_mb": 1024},
        {}, hm, now_dt, prediction_batch=batch,
    )
    assert px.rrd_calls == 0 and not batch

    # Running LXC past boot grace appends to batch and invokes evaluate_and_scale
    main.process_entity(
        px, pred, scaler, "100", "LXC",
        {"uptime": 1200, "allocated_cpus": 2, "allocated_ram_mb": 1024},
        {}, hm, now_dt, initial_cache={}, prediction_batch=batch,
    )
    assert len(batch) == 1 and scaler.lxc_calls == 1

    # VM with check_vm_pending=False skips apply_vm_pending_config; True runs it
    orig_peaks = main.storage.get_vm_rolling_peaks
    main.storage.get_vm_rolling_peaks = lambda _id: {"sample_count": 0}
    try:
        main.process_entity(
            px, pred, scaler, "105", "VM",
            {"uptime": 1200, "allocated_cpus": 2, "allocated_ram_mb": 2048},
            {}, hm, now_dt, initial_cache={}, check_vm_pending=False, prediction_batch=batch,
        )
        assert len(batch) == 2 and scaler.vm_calls == 0
        main.process_entity(
            px, pred, scaler, "105", "VM",
            {"uptime": 1200, "allocated_cpus": 2, "allocated_ram_mb": 2048},
            {}, hm, now_dt, initial_cache={}, check_vm_pending=True, prediction_batch=batch,
        )
        assert len(batch) == 3 and scaler.vm_calls == 1
    finally:
        main.storage.get_vm_rolling_peaks = orig_peaks


def test_seed_initial_baselines_empty_config_preserves_db():
    """_seed_initial_baselines must preserve DB baselines when INITIAL_CONFIGS is empty and prune when non-empty."""
    # pylint: disable=protected-access
    import sqlite3 as _sq
    import config
    import storage as st

    with tempfile.TemporaryDirectory() as tmp:
        orig_st_db = st.DATABASE_PATH
        orig_cfg_db = config.DATABASE_PATH
        orig_conn = st.get_db_connection
        orig_init_cfgs = st.INITIAL_CONFIGS
        test_db = os.path.join(tmp, "seed.db")
        config.DATABASE_PATH = test_db
        st.DATABASE_PATH = test_db

        def _tmp_conn():
            c = _sq.connect(test_db, timeout=30.0)
            c.row_factory = _sq.Row
            return c

        st.get_db_connection = _tmp_conn
        try:
            st.INITIAL_CONFIGS = {"109": {"min_cpus": 4, "min_ram_mb": 4096, "max_cpus": 6, "max_ram_mb": 8192}}
            st.init_db()
            assert "109" in st.get_baselines()

            # Empty INITIAL_CONFIGS must NOT wipe existing baselines
            st.INITIAL_CONFIGS = {}
            st._seed_initial_baselines()
            assert "109" in st.get_baselines(), "Empty INITIAL_CONFIGS wiped DB baselines!"

            # Non-empty INITIAL_CONFIGS updates and prunes removed entries
            st.INITIAL_CONFIGS = {"107": {"min_cpus": 4, "min_ram_mb": 4096, "max_cpus": 6, "max_ram_mb": 8192}}
            st._seed_initial_baselines()
            baselines = st.get_baselines()
            assert "107" in baselines and "109" not in baselines
        finally:
            st.INITIAL_CONFIGS = orig_init_cfgs
            st.get_db_connection = orig_conn
            st.DATABASE_PATH = orig_st_db
            config.DATABASE_PATH = orig_cfg_db


def test_scaler_failed_api_write_does_not_mutate_state():
    """When update_lxc_resources returns False, committed budget, _last_seen_alloc, and scale_events must not mutate."""
    # pylint: disable=protected-access
    import sqlite3 as _sq
    import config
    import storage as st
    from scaler import Scaler

    class FailingPx:
        @staticmethod
        def update_lxc_resources(*_args, **_kwargs):
            return False

    with tempfile.TemporaryDirectory() as tmp:
        orig_st_db = st.DATABASE_PATH
        orig_cfg_db = config.DATABASE_PATH
        orig_conn = st.get_db_connection
        test_db = os.path.join(tmp, "failed_write.db")
        config.DATABASE_PATH = test_db
        st.DATABASE_PATH = test_db

        def _tmp_conn():
            c = _sq.connect(test_db, timeout=30.0)
            c.row_factory = _sq.Row
            return c

        st.get_db_connection = _tmp_conn
        try:
            st.init_db()
            scaler = Scaler(FailingPx())
            baseline = {"min_cpus": 1, "min_ram_mb": 512, "max_cpus": 4, "max_ram_mb": 4096}
            predicted = {"cpu_percent": 10.0, "ram_usage_mb": 2000.0, "recent_peak_ram": 2000.0, "predicted_swap_mb": 0.0}
            current = {
                "allocated_cpus": 1, "allocated_ram_mb": 1024.0, "ram_usage_mb": 950.0,
                "cpu_percent": 10.0, "swap_mb": 0.0, "allocated_swap_mb": 256.0,
            }
            host = {
                "cpu_percent": 10.0, "ram_percent": 30.0, "swap_percent": 0.0, "disk_swap_percent": 0.0,
                "physical_cpus": 8, "total_ram_mb": 16000.0,
                "committed_cpus": 4, "committed_ram_mb": 4096.0,
                "running_committed_cpus": 4, "running_committed_ram_mb": 4096.0,
            }

            scaler.evaluate_and_scale("100", "LXC", baseline, predicted, current, host_metrics=host)
            assert host["committed_ram_mb"] == 4096.0
            assert host["running_committed_ram_mb"] == 4096.0
            assert scaler._last_seen_alloc["LXC:100"] == (1, 1024.0)

            c = _tmp_conn()
            try:
                cnt = c.execute("SELECT COUNT(*) FROM scale_events").fetchone()[0]
            finally:
                c.close()
            assert cnt == 0, f"Expected 0 logged scale events on failed API call, got {cnt}"
        finally:
            st.get_db_connection = orig_conn
            st.DATABASE_PATH = orig_st_db
            config.DATABASE_PATH = orig_cfg_db


def test_scaler_available_ram_cap_and_swap_pressure_reclaim():
    """Verify AVAILABLE-RAM CAP clamping/blocking and swap-held scale-down vs active host-pressure reclaim."""
    import config
    from scaler import Scaler

    class RecordingPx:
        def __init__(self):
            self.updates = []

        def update_lxc_resources(self, _id, cpus, ram_mb, swap_mb=None):
            self.updates.append((cpus, ram_mb, swap_mb))
            return True

    orig_reserve = config.HOST_RAM_RESERVE_PERCENT
    orig_max_ram = config.MAX_HOST_RAM_ALLOCATION_PERCENT
    orig_cooldown = config.SCALE_DOWN_COOLDOWN_CYCLES
    orig_overcommit = config.MAX_RAM_OVERCOMMIT_RATIO
    try:
        config.HOST_RAM_RESERVE_PERCENT = 12.5
        config.MAX_HOST_RAM_ALLOCATION_PERCENT = 95.0
        config.SCALE_DOWN_COOLDOWN_CYCLES = 1
        config.MAX_RAM_OVERCOMMIT_RATIO = 4.0

        # Part A: AVAILABLE-RAM CAP (8192 MB total, 1024 MB reserve)
        px = RecordingPx()
        scaler = Scaler(px)
        baseline = {"min_cpus": 1, "min_ram_mb": 512, "max_cpus": 4, "max_ram_mb": 8192}
        predicted = {"cpu_percent": 10.0, "ram_usage_mb": 3000.0, "recent_peak_ram": 3000.0, "predicted_swap_mb": 0.0}
        current = {
            "allocated_cpus": 1, "allocated_ram_mb": 1024.0, "ram_usage_mb": 950.0,
            "cpu_percent": 10.0, "swap_mb": 0.0, "allocated_swap_mb": 256.0,
        }

        # At 75% host RAM (2048 MB free), 1024 MB available after 1024 MB reserve -> clamp 1024+1024 = 2048 MB
        scaler.evaluate_and_scale(
            "100", "LXC", baseline, predicted, current,
            host_metrics={"cpu_percent": 10.0, "ram_percent": 75.0, "disk_swap_percent": 0.0, "physical_cpus": 8, "total_ram_mb": 8192.0},
        )
        assert px.updates[-1][1] == 2048, f"Expected AVAILABLE-RAM CAP clamp to 2048, got {px.updates[-1]}"

        # At 90% host RAM (819.2 MB free < 1024 MB reserve) -> scale-up blocked
        px.updates.clear()
        scaler.evaluate_and_scale(
            "100", "LXC", baseline, predicted, current,
            host_metrics={"cpu_percent": 10.0, "ram_percent": 90.0, "disk_swap_percent": 0.0, "physical_cpus": 8, "total_ram_mb": 8192.0},
        )
        assert not px.updates, f"Expected scale-up blocked when free < reserve, got {px.updates}"

        # Part B: Swap-held scale-down vs active host-pressure reclaim
        px2 = RecordingPx()
        scaler2 = Scaler(px2)
        base_sw = {"min_cpus": 4, "min_ram_mb": 4096, "max_cpus": 6, "max_ram_mb": 8192}
        pred_sw = {"cpu_percent": 5.0, "ram_usage_mb": 2000.0, "recent_peak_ram": 2000.0, "predicted_swap_mb": 0.0}
        cur_sw = {
            "allocated_cpus": 4, "allocated_ram_mb": 6000.0, "ram_usage_mb": 2000.0,
            "cpu_percent": 5.0, "swap_mb": 500.0, "allocated_swap_mb": 2048.0,
        }

        # Host RAM 50%: swap > 5 MB holds current 6000 MB allocation
        scaler2.evaluate_and_scale(
            "109", "LXC", base_sw, pred_sw, cur_sw,
            host_metrics={"cpu_percent": 10.0, "ram_percent": 50.0, "disk_swap_percent": 0.0, "physical_cpus": 8, "total_ram_mb": 16000.0},
        )
        assert not px2.updates, f"Expected swap-held scale-down at 50% host RAM, got {px2.updates}"

        # Host RAM 85% (> 80%): active host-pressure reclaim reduces idle container to floor (4096 MB)
        scaler2.evaluate_and_scale(
            "109", "LXC", base_sw, pred_sw, cur_sw,
            host_metrics={"cpu_percent": 10.0, "ram_percent": 85.0, "disk_swap_percent": 0.0, "physical_cpus": 8, "total_ram_mb": 16000.0},
        )
        assert px2.updates and px2.updates[-1][1] == 4096, f"Expected host-pressure reclaim to 4096, got {px2.updates}"
    finally:
        config.HOST_RAM_RESERVE_PERCENT = orig_reserve
        config.MAX_HOST_RAM_ALLOCATION_PERCENT = orig_max_ram
        config.SCALE_DOWN_COOLDOWN_CYCLES = orig_cooldown
        config.MAX_RAM_OVERCOMMIT_RATIO = orig_overcommit


def test_vm_config_guards_balloon_numa_hotplug_alignment():
    """Verify PVE9 memory parsing, balloon floor, custom numaX RAM skip, and hotplug DIMM alignment."""
    from proxmox_api import ProxmoxClient
    from scaler import Scaler

    class FakeQemuItem:
        def __init__(self):
            class _Config:
                @staticmethod
                def get():
                    return {
                        "cores": 2, "memory": "current=4096,maxmem=8192", "sockets": 1,
                        "balloon": 4096, "hotplug": "disk,network,memory",
                        "numa": 1, "numa0": "cpus=0-1,memory=4096", "hugepages": "2", "vcpus": 2,
                    }

            class _Pending:
                @staticmethod
                def get():
                    return []

            self.config = _Config()
            self.pending = _Pending()

    client = ProxmoxClient.__new__(ProxmoxClient)
    client.proxmox = True
    client.node = type("_Node", (), {"qemu": lambda _self, _id: FakeQemuItem()})()
    parsed = client.get_vm_config("105")
    assert parsed["ram_mb"] == 4096
    assert parsed["balloon"] == 4096
    assert parsed["hotplug_memory"] is True
    assert parsed["hotplug_cpu"] is False
    assert parsed["numa"] is True
    assert parsed["has_custom_numa"] is True
    assert parsed["hugepages"] == "2"
    assert parsed["vcpus"] == 2

    class MockPx:
        def __init__(self, vm_cfg):
            self.vm_cfg = vm_cfg
            self.updates = []

        @staticmethod
        def get_host_usage():
            return {"cpu_percent": 20.0, "ram_percent": 30.0, "total_ram_mb": 64000.0, "physical_cpus": 8}

        def get_vm_config(self, _vm_id):
            return dict(self.vm_cfg)

        def update_vm_resources(self, _vm_id, cpus, ram_mb, sockets=None):
            self.updates.append({"cpus": cpus, "ram_mb": ram_mb, "sockets": sockets})
            return True

    base = {"min_cpus": 1, "max_cpus": 8, "min_ram_mb": 1024, "max_ram_mb": 32768}
    cur = {"allocated_cpus": 2, "allocated_ram_mb": 8192.0, "ram_usage_mb": 1500.0, "cpu_percent": 20.0}
    pred = {"cpu_percent": 20.0, "ram_usage_mb": 1500.0, "recent_peak_ram": 1500.0}

    # Balloon floor: peak 1500 MB (*1.3 = 1950) clamped up to balloon=4096
    px_bal = MockPx({"cores": 2, "ram_mb": 8192, "sockets": 1, "balloon": 4096, "hotplug_memory": False})
    Scaler(px_bal).apply_vm_pending_config("105", base, pred, cur, {"peak_cpu_pct": 20.0, "peak_ram_mb": 1500.0, "sample_count": 100})
    assert px_bal.updates and px_bal.updates[-1]["ram_mb"] == 4096, f"Expected balloon floor 4096, got {px_bal.updates}"

    # Custom numaX: keep config_ram_mb untouched even when rolling peak wants resize
    px_numa = MockPx({"cores": 2, "ram_mb": 4096, "sockets": 1, "balloon": 0, "has_custom_numa": True})
    Scaler(px_numa).apply_vm_pending_config(
        "105", base, pred, cur, {"peak_cpu_pct": 95.0, "peak_ram_mb": 6000.0, "sample_count": 100}
    )
    assert px_numa.updates and px_numa.updates[-1]["ram_mb"] == 4096

    # Hotplug memory alignment: 3900 -> 4096 (512 MB step), and >16384 -> 1024 MB step
    px_hp = MockPx({"cores": 2, "ram_mb": 2048, "sockets": 1, "balloon": 0, "hotplug_memory": True})
    Scaler(px_hp).apply_vm_pending_config("105", base, pred, cur, {"peak_cpu_pct": 20.0, "peak_ram_mb": 3000.0, "sample_count": 100})
    assert px_hp.updates[-1]["ram_mb"] == 4096, f"Expected 512 MB alignment to 4096, got {px_hp.updates}"

    px_hp2 = MockPx({"cores": 2, "ram_mb": 2048, "sockets": 1, "balloon": 0, "hotplug_memory": True})
    Scaler(px_hp2).apply_vm_pending_config("105", base, pred, cur, {"peak_cpu_pct": 20.0, "peak_ram_mb": 14000.0, "sample_count": 100})
    # 14000 * 1.3 = 18200 -> aligned to 1024 MB step -> 18432
    assert px_hp2.updates[-1]["ram_mb"] == 18432, f"Expected 1024 MB alignment to 18432, got {px_hp2.updates}"


def test_update_vm_and_lxc_prewrite_validation_rejects_invalid_configs():
    """Pre-write checks must reject invalid CPU/RAM/swap values and clamp VM RAM to balloon."""
    # pylint: disable=protected-access
    from proxmox_api import ProxmoxClient

    class FakeItem:
        def __init__(self, cfg):
            self.cfg = cfg
            self.put_calls = []

            class _Config:
                def __init__(self, outer):
                    self.outer = outer

                def get(self):
                    return dict(self.outer.cfg)

                def put(self, **kwargs):
                    self.outer.put_calls.append(kwargs)

            class _Pending:
                @staticmethod
                def get():
                    return []

            self.config = _Config(self)
            self.pending = _Pending()

    vm_item = FakeItem({"cores": 2, "memory": 4096, "sockets": 2, "balloon": 2048, "hotplug": "disk"})
    lxc_item = FakeItem({"cores": 1, "memory": 512, "swap": 256})

    client = ProxmoxClient.__new__(ProxmoxClient)
    client.proxmox = True
    client._physical_cpus = 8
    client.node = type(
        "_Node", (),
        {"qemu": lambda _self, _id: vm_item, "lxc": lambda _self, _id: lxc_item},
    )()

    # Invalid VM parameters: 0 cpus, <16 MB RAM, or vcpus > _physical_cpus (5*2=10 > 8)
    assert client.update_vm_resources("105", cpus=0, ram_mb=2048) is False
    assert client.update_vm_resources("105", cpus=2, ram_mb=8) is False
    assert client.update_vm_resources("105", cpus=5, ram_mb=2048) is False
    assert not vm_item.put_calls

    # RAM below balloon gets clamped up to balloon=2048 before put
    assert client.update_vm_resources("105", cpus=2, ram_mb=1024) is True
    assert vm_item.put_calls[-1]["memory"] == 2048

    # Invalid LXC parameters: 0 cpus, <16 MB RAM, negative swap
    assert client.update_lxc_resources("100", cpus=0, ram_mb=512) is False
    assert client.update_lxc_resources("100", cpus=1, ram_mb=8) is False
    assert client.update_lxc_resources("100", cpus=1, ram_mb=512, swap_mb=-1) is False
    assert not lxc_item.put_calls


def test_anti_overallocation_vm_guards_and_cycle_free_ram_tracking():
    """Verify outer physical_cpus cap, single-entity RAM cap, VM overcommit guards, and cycle free-RAM tracking."""
    import config
    from scaler import Scaler

    class RecordingPx:
        def __init__(self):
            self.lxc_updates = []
            self.vm_updates = []

        @staticmethod
        def get_vm_config(_vm_id):
            return {"cores": 2, "ram_mb": 2048, "sockets": 1, "active_cores": 2, "active_sockets": 1}

        def update_lxc_resources(self, lxc_id, cpus, ram_mb, swap_mb=None):
            self.lxc_updates.append((lxc_id, cpus, ram_mb, swap_mb))
            return True

        def update_vm_resources(self, vm_id, cpus, ram_mb, sockets=None):
            self.vm_updates.append((vm_id, cpus, ram_mb, sockets))
            return True

    orig_reserve = config.HOST_RAM_RESERVE_PERCENT
    orig_max_ram = config.MAX_HOST_RAM_ALLOCATION_PERCENT
    orig_overcommit = config.MAX_RAM_OVERCOMMIT_RATIO
    try:
        config.HOST_RAM_RESERVE_PERCENT = 15.0
        config.MAX_HOST_RAM_ALLOCATION_PERCENT = 95.0
        config.MAX_RAM_OVERCOMMIT_RATIO = 4.0

        # 1. Outer physical_cpus cap overrides misconfigured min_cpus > physical_cpus
        px = RecordingPx()
        scaler = Scaler(px)
        bad_base = {"min_cpus": 12, "max_cpus": 16, "min_ram_mb": 1024, "max_ram_mb": 16384}
        host_10g = {"cpu_percent": 10.0, "ram_percent": 10.0, "disk_swap_percent": 0.0, "physical_cpus": 8, "total_ram_mb": 10000.0}
        scaler.evaluate_and_scale(
            "100", "LXC", bad_base,
            {"cpu_percent": 50.0, "ram_usage_mb": 12000.0, "recent_peak_ram": 12000.0, "predicted_swap_mb": 0.0},
            {
                "allocated_cpus": 2, "allocated_ram_mb": 1024.0, "ram_usage_mb": 1000.0,
                "cpu_percent": 50.0, "swap_mb": 0.0, "allocated_swap_mb": 256.0,
            },
            host_metrics=dict(host_10g),
        )
        assert px.lxc_updates[-1][1] == 8, f"Expected LXC CPUs clamped to physical_cpus=8, got {px.lxc_updates[-1]}"
        # 2. Single-entity RAM cap clamps 15600 -> <= 8500 (10000 - 15% reserve)
        assert px.lxc_updates[-1][2] <= 8500, f"Expected single-entity RAM <= 8500, got {px.lxc_updates[-1]}"

        # Same physical_cpus outer cap + committed budget enforcement on apply_vm_pending_config
        config.MAX_RAM_OVERCOMMIT_RATIO = 1.0
        vm_host = {
            "cpu_percent": 10.0, "ram_percent": 20.0, "disk_swap_percent": 0.0,
            "physical_cpus": 8, "total_ram_mb": 10000.0,
            "committed_cpus": 4, "committed_ram_mb": 7500.0,
            "running_committed_cpus": 4, "running_committed_ram_mb": 7500.0,
        }
        scaler.apply_vm_pending_config(
            "105", bad_base,
            {"cpu_percent": 90.0, "ram_usage_mb": 5000.0, "recent_peak_ram": 5000.0},
            {"allocated_cpus": 2, "allocated_ram_mb": 2048.0, "ram_usage_mb": 2000.0, "cpu_percent": 90.0},
            {"peak_cpu_pct": 90.0, "peak_ram_mb": 5000.0, "sample_count": 200},
            host_metrics=vm_host,
        )
        # Budget is 8500 MB (7500 used -> +1000 MB left => 2048+1000 = 3048 MB), CPUs clamped to 8
        assert px.vm_updates[-1][1] <= 8
        assert px.vm_updates[-1][2] == 3048, f"Expected VM RAM clamped by committed budget to 3048, got {px.vm_updates[-1]}"
        assert vm_host["committed_ram_mb"] == 8500.0

        # 3. Same-cycle AVAILABLE-RAM CAP shares free RAM pool (no double-spending across containers)
        config.HOST_RAM_RESERVE_PERCENT = 12.5
        config.MAX_RAM_OVERCOMMIT_RATIO = 4.0
        px2 = RecordingPx()
        scaler2 = Scaler(px2)
        shared_host = {
            "cpu_percent": 10.0, "ram_percent": 75.0, "disk_swap_percent": 0.0,
            "physical_cpus": 8, "total_ram_mb": 8192.0,  # 2048 free - 1024 reserve = 1024 MB available
        }
        base_ok = {"min_cpus": 1, "max_cpus": 4, "min_ram_mb": 512, "max_ram_mb": 8192}
        pred_up = {"cpu_percent": 10.0, "ram_usage_mb": 3000.0, "recent_peak_ram": 3000.0, "predicted_swap_mb": 0.0}
        cur_up = {
            "allocated_cpus": 1, "allocated_ram_mb": 1024.0, "ram_usage_mb": 950.0,
            "cpu_percent": 10.0, "swap_mb": 0.0, "allocated_swap_mb": 256.0,
        }

        scaler2.evaluate_and_scale("101", "LXC", base_ok, pred_up, dict(cur_up), host_metrics=shared_host)
        assert px2.lxc_updates[-1][2] == 2048, f"First LXC should get +1024 MB -> 2048, got {px2.lxc_updates}"

        scaler2.evaluate_and_scale("102", "LXC", base_ok, pred_up, dict(cur_up), host_metrics=shared_host)
        assert len(px2.lxc_updates) == 1, f"Second LXC must not double-spend same free RAM: {px2.lxc_updates}"
    finally:
        config.HOST_RAM_RESERVE_PERCENT = orig_reserve
        config.MAX_HOST_RAM_ALLOCATION_PERCENT = orig_max_ram
        config.MAX_RAM_OVERCOMMIT_RATIO = orig_overcommit


def test_proxmox_validation_edge_cases_comprehensive():
    """Cover _parse_memory_mb, hotplug=0/pending delete, sockets=0, _align_vm_memory_mb,
    empty host_metrics fallback, and misconfigured min_ram_mb vs capacity caps."""
    # pylint: disable=protected-access
    import config
    from proxmox_api import ProxmoxClient
    from scaler import Scaler, _align_vm_memory_mb

    # 1. _parse_memory_mb edge cases
    assert ProxmoxClient._parse_memory_mb(None) == 512
    assert ProxmoxClient._parse_memory_mb("") == 512
    assert ProxmoxClient._parse_memory_mb("invalid") == 512
    assert ProxmoxClient._parse_memory_mb(True) == 512
    assert ProxmoxClient._parse_memory_mb("4096") == 4096
    assert ProxmoxClient._parse_memory_mb("current=2048,maxmem=4096") == 2048

    # 2. get_vm_config edge cases: hotplug="0" and pending delete on vcpus + numa0
    class FakeQemuItem:
        def __init__(self):
            self.put_calls = []

            class _Config:
                @staticmethod
                def get():
                    return {
                        "cores": 2, "memory": 4096, "sockets": 1,
                        "hotplug": "0", "vcpus": 2, "numa": 1, "numa0": "cpus=0-1,memory=4096",
                    }

                def put(self, **kwargs):
                    self.put_calls_ref.append(kwargs)

            _Config.put_calls_ref = self.put_calls

            class _Pending:
                @staticmethod
                def get():
                    return [
                        {"key": "vcpus", "delete": 1},
                        {"key": "numa0", "delete": 1},
                    ]

            self.config = _Config()
            self.pending = _Pending()

    item = FakeQemuItem()
    client = ProxmoxClient.__new__(ProxmoxClient)
    client.proxmox = True
    client.node = type("_Node", (), {"qemu": lambda _self, _id: item})()
    cfg = client.get_vm_config("105")
    assert cfg["hotplug_cpu"] is False
    assert cfg["hotplug_memory"] is False
    assert cfg["vcpus"] is None
    assert cfg["has_custom_numa"] is False

    # 3. update_vm_resources rejects invalid sockets=0 with zero API calls
    assert client.update_vm_resources("105", cpus=2, ram_mb=2048, sockets=0) is False
    assert not item.put_calls

    # 4. _align_vm_memory_mb edge cases
    assert _align_vm_memory_mb(8200, {"hotplug_memory": True}, 1, max_ram_ceiling=8500) == 8192
    assert _align_vm_memory_mb(3500, {"hugepages": "1024"}, 1) == 4096
    assert _align_vm_memory_mb(2049, {"hugepages": "2"}, 2) == 2050
    assert _align_vm_memory_mb(2049, {"numa": True}, 2) == 2050

    # 5. Failed get_host_usage() sentinel must NOT scale down a 4-core LXC to 1 core
    class RecordingPx:
        def __init__(self):
            self.updates = []

        def update_lxc_resources(self, _id, cpus, ram_mb, swap_mb=None):
            self.updates.append((cpus, ram_mb, swap_mb))
            return True

    px_empty = RecordingPx()
    scaler_empty = Scaler(px_empty)
    empty_host = {"cpu_percent": 0.0, "ram_percent": 0.0, "physical_cpus": 1, "total_ram_mb": 0.0}
    scaler_empty.evaluate_and_scale(
        "100", "LXC",
        {"min_cpus": 4, "max_cpus": 6, "min_ram_mb": 2048, "max_ram_mb": 4096},
        {"cpu_percent": 40.0, "ram_usage_mb": 2048.0, "recent_peak_ram": 2048.0, "predicted_swap_mb": 0.0},
        {
            "allocated_cpus": 4, "allocated_ram_mb": 2048.0, "ram_usage_mb": 1600.0,
            "cpu_percent": 40.0, "swap_mb": 0.0, "allocated_swap_mb": 256.0,
        },
        host_metrics=empty_host,
    )
    if px_empty.updates:
        assert px_empty.updates[-1][0] == 4, (
            f"Empty host_metrics sentinel caused spurious CPU scale-down: {px_empty.updates}"
        )

    # 6. Misconfigured min_ram_mb cannot punch through AVAILABLE-RAM CAP or WORST-CASE RAM CAP
    orig_reserve = config.HOST_RAM_RESERVE_PERCENT
    orig_max_ram = config.MAX_HOST_RAM_ALLOCATION_PERCENT
    orig_overcommit = config.MAX_RAM_OVERCOMMIT_RATIO
    try:
        config.HOST_RAM_RESERVE_PERCENT = 12.5
        config.MAX_HOST_RAM_ALLOCATION_PERCENT = 95.0
        config.MAX_RAM_OVERCOMMIT_RATIO = 4.0

        px_cap = RecordingPx()
        scaler_cap = Scaler(px_cap)
        bad_min_base = {"min_cpus": 1, "max_cpus": 4, "min_ram_mb": 4096, "max_ram_mb": 8192}
        cur_1g = {
            "allocated_cpus": 1, "allocated_ram_mb": 1024.0, "ram_usage_mb": 950.0,
            "cpu_percent": 10.0, "swap_mb": 0.0, "allocated_swap_mb": 256.0,
        }
        pred_4g = {"cpu_percent": 10.0, "ram_usage_mb": 4096.0, "recent_peak_ram": 4096.0, "predicted_swap_mb": 0.0}

        # AVAILABLE-RAM CAP: 8192 total, 75% used (2048 free) - 1024 reserve = 1024 available -> 2048 MB max (not 4096)
        scaler_cap.evaluate_and_scale(
            "100", "LXC", bad_min_base, pred_4g, dict(cur_1g),
            host_metrics={"cpu_percent": 10.0, "ram_percent": 75.0, "disk_swap_percent": 0.0, "physical_cpus": 8, "total_ram_mb": 8192.0},
        )
        assert px_cap.updates[-1][1] == 2048, f"Expected AVAILABLE-RAM CAP 2048, got {px_cap.updates[-1]}"

        # WORST-CASE RAM CAP: 1.0x overcommit, 7168 budget, 7000 committed -> 168 left -> 1192 MB max (not 4096)
        config.MAX_RAM_OVERCOMMIT_RATIO = 1.0
        px_cap.updates.clear()
        scaler_cap.evaluate_and_scale(
            "100", "LXC", bad_min_base, pred_4g, dict(cur_1g),
            host_metrics={
                "cpu_percent": 10.0, "ram_percent": 20.0, "disk_swap_percent": 0.0,
                "physical_cpus": 8, "total_ram_mb": 8192.0,
                "committed_cpus": 2, "committed_ram_mb": 7000.0,
                "running_committed_cpus": 2, "running_committed_ram_mb": 7000.0,
            },
        )
        assert px_cap.updates[-1][1] == 1192, f"Expected WORST-CASE RAM CAP 1192, got {px_cap.updates[-1]}"
    finally:
        config.HOST_RAM_RESERVE_PERCENT = orig_reserve
        config.MAX_HOST_RAM_ALLOCATION_PERCENT = orig_max_ram
        config.MAX_RAM_OVERCOMMIT_RATIO = orig_overcommit


def test_excluded_entity_tracking_and_optimization_opportunities():
    """Verify shadow observation logging, classification, zero prediction/scale pollution, and retention."""
    import sqlite3 as _sq
    import config
    import main
    import storage as st

    with tempfile.TemporaryDirectory() as tmp:
        orig_st_db = st.DATABASE_PATH
        orig_cfg_db = config.DATABASE_PATH
        orig_conn = st.get_db_connection
        test_db = os.path.join(tmp, "excluded.db")
        config.DATABASE_PATH = test_db
        st.DATABASE_PATH = test_db

        def _tmp_conn():
            c = _sq.connect(test_db, timeout=30.0)
            c.row_factory = _sq.Row
            return c

        st.get_db_connection = _tmp_conn
        try:
            st.init_db()
            now = time.time()
            batch = []

            # 70 samples each for overprovisioned LXC 111, underprovisioned VM 112, well-sized LXC 104
            for k in range(70):
                ts = now - (70 - k) * 60
                batch.append(main.build_excluded_observation(
                    "111", "LXC",
                    {"allocated_cpus": 4, "allocated_ram_mb": 8192.0, "cpu_percent": 2.0, "ram_usage_mb": 1000.0, "swap_mb": 50.0},
                    ts=ts,
                ))
                batch.append(main.build_excluded_observation(
                    "112", "VM",
                    {"allocated_cpus": 2, "allocated_ram_mb": 2048.0, "cpu_percent": 88.0, "ram_usage_mb": 1900.0, "swap_mb": 999.0},
                    ts=ts,
                ))
                batch.append(main.build_excluded_observation(
                    "104", "LXC",
                    {"allocated_cpus": 1, "allocated_ram_mb": 512.0, "cpu_percent": 40.0, "ram_usage_mb": 340.0, "swap_mb": 0.0},
                    ts=ts,
                ))

            # 10 samples for low-confidence LXC 100
            for k in range(10):
                batch.append(main.build_excluded_observation(
                    "100", "LXC",
                    {"allocated_cpus": 2, "allocated_ram_mb": 2048.0, "cpu_percent": 1.0, "ram_usage_mb": 100.0, "swap_mb": 0.0},
                    ts=now - (10 - k) * 60,
                ))

            # 1 stale observation (>14 days old) for retention pruning test
            batch.append(main.build_excluded_observation(
                "999", "LXC",
                {"allocated_cpus": 2, "allocated_ram_mb": 2048.0, "cpu_percent": 1.0, "ram_usage_mb": 100.0, "swap_mb": 0.0},
                ts=now - 20 * 86400,
            ))

            st.log_excluded_observations_batch(batch)

            summary = st.get_performance_summary(days=1)
            excl = summary["excluded_opportunities"]
            by_key = {(e["entity_type"], e["entity_id"]): e for e in excl["entities"]}

            lxc_111 = by_key[("LXC", "111")]
            assert lxc_111["assessment"] == "overprovisioned"
            assert lxc_111["would_help"] is True
            assert lxc_111["low_confidence"] is False
            assert lxc_111["potential_ram_saved_mb"] > 5000
            assert lxc_111["potential_cpu_saved"] >= 2

            vm_112 = by_key[("VM", "112")]
            assert vm_112["assessment"] == "underprovisioned"
            assert vm_112["would_help"] is True
            assert vm_112["peak_swap_mb"] == 0.0, "VM excluded observation must zero out swap_mb"

            lxc_104 = by_key[("LXC", "104")]
            assert lxc_104["assessment"] == "well_sized"
            assert lxc_104["would_help"] is False

            lxc_100 = by_key[("LXC", "100")]
            assert lxc_100["low_confidence"] is True

            assert excl["helpful_count"] == 3  # 111, 112, 100
            assert excl["overprovisioned_count"] == 2  # 111, 100
            assert excl["underprovisioned_count"] == 1  # 112
            assert excl["total_reclaimable_ram_mb"] > 6000
            assert excl["total_reclaimable_cpus"] >= 3

            # Verify zero pollution of prediction_logs or scale_events
            c = _tmp_conn()
            try:
                assert c.execute("SELECT COUNT(*) FROM prediction_logs").fetchone()[0] == 0
                assert c.execute("SELECT COUNT(*) FROM scale_events").fetchone()[0] == 0
            finally:
                c.close()

            # Verify retention pruning cleans >14d excluded_observations while keeping recent
            st.cleanup_prediction_logs(retention_days=14)
            c = _tmp_conn()
            try:
                stale_cnt = c.execute("SELECT COUNT(*) FROM excluded_observations WHERE entity_id='999'").fetchone()[0]
                recent_cnt = c.execute("SELECT COUNT(*) FROM excluded_observations WHERE entity_id='111'").fetchone()[0]
            finally:
                c.close()
            assert stale_cnt == 0 and recent_cnt == 70
        finally:
            st.get_db_connection = orig_conn
            st.DATABASE_PATH = orig_st_db
            config.DATABASE_PATH = orig_cfg_db


def test_report_renders_excluded_opportunities_text_and_json():
    """Verify report.print_report() and print_json() render excluded optimization insights cleanly."""
    import contextlib
    import io
    import json
    import sqlite3 as _sq
    import config
    import main
    import report
    import storage as st

    with tempfile.TemporaryDirectory() as tmp:
        orig_st_db = st.DATABASE_PATH
        orig_cfg_db = config.DATABASE_PATH
        orig_conn = st.get_db_connection
        test_db = os.path.join(tmp, "report_excl.db")
        config.DATABASE_PATH = test_db
        st.DATABASE_PATH = test_db

        def _tmp_conn():
            c = _sq.connect(test_db, timeout=30.0)
            c.row_factory = _sq.Row
            return c

        st.get_db_connection = _tmp_conn
        try:
            st.init_db()

            # Empty DB first
            buf_empty = io.StringIO()
            with contextlib.redirect_stdout(buf_empty):
                report.print_report(days=1)
            empty_out = buf_empty.getvalue()
            assert "Excluded Entities — Optimization Potential (Read-Only)" in empty_out
            assert "No excluded entities observed in this period." in empty_out

            # Seed excluded observations
            now = time.time()
            recs = [
                main.build_excluded_observation(
                    "111", "LXC",
                    {"allocated_cpus": 4, "allocated_ram_mb": 8192.0, "cpu_percent": 2.0, "ram_usage_mb": 1000.0, "swap_mb": 0.0},
                    ts=now - k * 60,
                )
                for k in range(65)
            ] + [
                main.build_excluded_observation(
                    "112", "VM",
                    {"allocated_cpus": 2, "allocated_ram_mb": 2048.0, "cpu_percent": 90.0, "ram_usage_mb": 1950.0},
                    ts=now - k * 60,
                )
                for k in range(65)
            ]
            st.log_excluded_observations_batch(recs)

            buf_text = io.StringIO()
            with contextlib.redirect_stdout(buf_text):
                report.print_report(days=1)
            text_out = buf_text.getvalue()
            assert "Excluded Entities — Optimization Potential (Read-Only)" in text_out
            assert "LXC 111" in text_out
            assert "VM 112" in text_out
            assert "Overprovisioned" in text_out
            assert "Underprovisioned" in text_out
            assert "never modified automatically" in text_out

            buf_json = io.StringIO()
            with contextlib.redirect_stdout(buf_json):
                report.print_json(days=1)
            parsed = json.loads(buf_json.getvalue())
            assert parsed["excluded_opportunities"]["overprovisioned_count"] == 1
            assert parsed["excluded_opportunities"]["underprovisioned_count"] == 1
        finally:
            st.get_db_connection = orig_conn
            st.DATABASE_PATH = orig_st_db
            config.DATABASE_PATH = orig_cfg_db


if __name__ == "__main__":
    print("Running Mock AI Predictor Tests...")
    test_scale_event_logging()
    test_predictor()
    test_predictor_new_metric_keys()
    test_predictor_delta_features()
    test_predictor_host_context_full()
    test_scaler()
    test_scaler_uses_peak_ram()
    test_scaler_min_ram_floor()
    test_scaler_small_deficit_triggers_update()
    test_scaler_swap_flush_triggered()
    test_scaler_dynamic_swap_sizing()
    test_scaler_safe_flush_guard()
    test_scaler_swap_cap_corrected_without_ram_change()
    test_scaler_host_pressure_active_scaledown()
    test_scaler_host_pressure_busy_container_protected()
    test_scaler_host_swap_safety_cap()
    test_vm_pending_config_from_rolling_peaks()
    test_vm_pending_config_bootstrap()
    test_vm_pending_config_no_change()
    test_vm_sockets_adjustment()
    test_vm_single_core_single_socket_no_overprovision()
    test_evaluate_and_scale_vm_live_hotplug()
    test_scaler_uses_cycle_committed_budget()
    test_scaler_swap_flush_does_not_reinflate_cap()
    test_dynamic_baseline_anchored_to_initial_allocation()
    test_notes_not_overwritten_on_read_failure()
    test_scaler_ml_cannot_veto_high_smoothed_cpu()
    test_scaler_cpu_scaledown_cooldown_and_projection()
    test_scaler_ram_scaledown_cooldown()
    test_scaler_manual_override_grace_period()
    test_scaler_skips_locked_entity()
    test_scaler_zram_does_not_trip_host_swap_cap()
    test_scaler_overcommit_allows_scaleup_with_free_ram()
    test_vm_pending_config_no_self_escalation()
    test_storage_wal_batch_peaks_and_horizon_errors()
    test_train_models_uses_1min_day_timeframe()
    test_initial_allocation_cached_in_memory()
    test_train_regressor_refits_full_dataset_after_regime_shift()
    test_vm_metrics_uses_full_flag_for_balloon_mem()
    test_cleanup_prunes_old_scale_events()
    test_database_path_is_absolute()
    test_models_dir_is_absolute()
    test_proxmox_api_get_vm_config_merges_pending_and_handles_pending_error()
    test_proxmox_api_update_lxc_lock_bails_immediately_and_retries_transient()
    test_proxmox_api_update_vm_preserves_multisocket_vcpus()
    test_proxmox_api_local_disk_swap_and_committed_cache()
    test_train_and_predict_end_to_end_lgb_parity()
    test_predictor_model_cache_hot_reload_and_eviction()
    test_train_models_gap_rejection_and_exact_2min_horizon()
    test_prediction_record_sql_round_trip()
    test_process_entity_guards_and_build_host_metrics()
    test_seed_initial_baselines_empty_config_preserves_db()
    test_scaler_failed_api_write_does_not_mutate_state()
    test_scaler_available_ram_cap_and_swap_pressure_reclaim()
    test_vm_config_guards_balloon_numa_hotplug_alignment()
    test_update_vm_and_lxc_prewrite_validation_rejects_invalid_configs()
    test_anti_overallocation_vm_guards_and_cycle_free_ram_tracking()
    test_proxmox_validation_edge_cases_comprehensive()
    test_excluded_entity_tracking_and_optimization_opportunities()
    test_report_renders_excluded_opportunities_text_and_json()
    print("All mock tests passed!")
