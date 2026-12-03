"""
Category C — end-to-end CLI integration tests.

Exercises the full rope pipeline: forecast (writes the cache file), single-
point query, batch query, and error paths -- all via the rope CLI binary.
No server process, no sockets: `rope forecast` runs inference directly and
writes a cache file; `rope get` reads it (memory-mapped).

Required env vars (injected by CTest; fall back to sensible defaults for
manual runs from the build directory):
  ROPE_EXE          path to the rope binary
  ROPE_FIXTURE_DIR  path to the tests/fixtures directory
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

# Derive sensible defaults so `pytest tests/python/` works from the project
# root without needing env vars set (CTest sets them explicitly in CI).
_project_root = Path(__file__).parent.parent.parent
_default_exe  = _project_root / "build" / (
    "rope.exe" if sys.platform == "win32" else "rope"
)
_lib_ext      = {"win32": "dll", "darwin": "dylib"}.get(sys.platform, "so")
_default_lib  = _project_root / "build" / f"librope.{_lib_ext}"

ROPE_EXE    = os.environ.get("ROPE_EXE", str(_default_exe))
ROPE_LIB    = os.environ.get("ROPE_LIB", str(_default_lib))
FIXTURE_DIR = Path(os.environ.get("ROPE_FIXTURE_DIR",
                                   _project_root / "tests" / "fixtures"))

# Must match the sw_test.swbin coverage window used by the pipeline tests.
# sw_test.csv covers 2023-12-31T22:00:00 through 2024-01-01T03:00:00 (6 rows);
# horizon=3 with seq_len=3 requires (seq_len-1)+(horizon+1) = 6 rows.
FORECAST_START   = "2024-01-01 00:00:00"
FORECAST_HORIZON = 3
QUERY_TIME       = "2024-01-01T01:00:00"


def _rope(*args, timeout=60):
    return subprocess.run(
        [ROPE_EXE, *args],
        capture_output=True, text=True, timeout=timeout,
    )


def _write_conf(path: Path, exported_dir=None) -> None:
    # driver_path: explicit binary fixture — bypasses cache manager entirely.
    # ic_csv is no longer set: the IC table is auto-discovered from exported_dir
    # (test_models/ic_table.icbin, generated alongside the other fixtures).
    exported_dir = exported_dir or (FIXTURE_DIR / "test_models")
    path.write_text(
        f"[paths]\n"
        f"exported_dir = {exported_dir}\n"
        f"driver_path  = {FIXTURE_DIR / 'test_models' / 'sw_test.swbin'}\n"
    )


# ---------------------------------------------------------------------------
# Module-scoped forecast-cache fixture — one cache file shared across most
# tests. No teardown needed: there is no process to stop, just a file.
# ---------------------------------------------------------------------------

class _ForecastCache:
    def __init__(self, cache_path: str, conf: str):
        self.cache_path = cache_path
        self.conf = conf

    def run(self, *args, timeout=60):
        return _rope("--cache-path", self.cache_path, *args, timeout=timeout)


@pytest.fixture(scope="module")
def forecast_cache(tmp_path_factory):
    tmp   = tmp_path_factory.mktemp("rope_cli")
    cache = str(tmp / "forecast_grid.bin")
    conf  = tmp / "rope.conf"
    _write_conf(conf)

    result = _rope(
        "--cache-path", cache, "forecast",
        "--start", FORECAST_START, "--horizon", str(FORECAST_HORIZON),
        "--config", str(conf),
    )
    assert result.returncode == 0, f"forecast failed:\n{result.stderr}"

    yield _ForecastCache(cache, str(conf))


# ---------------------------------------------------------------------------
# forecast
# ---------------------------------------------------------------------------

def test_forecast_returns_ok(forecast_cache):
    result = forecast_cache.run(
        "forecast",
        "--start", FORECAST_START, "--horizon", str(FORECAST_HORIZON),
        "--config", forecast_cache.conf,
    )
    assert result.returncode == 0
    data = json.loads(result.stdout.strip().splitlines()[-1])
    assert data["status"] == "ok"
    assert "window_start" in data
    assert "window_end"   in data


def test_forecast_driver_override_accepts_shuffled_columns(tmp_path):
    """--driver points at an explicit CSV with columns in a different order
    than the model's manifest declares -- column lookup is by name, not
    position, so this must still succeed.
    """
    conf = tmp_path / "rope.conf"
    _write_conf(conf)
    cache = str(tmp_path / "forecast_grid.bin")

    driver_csv = tmp_path / "shuffled_drivers.csv"
    driver_csv.write_text(
        "kp,datetime,f10\n"
        "2.0,2023-12-31T22:00:00,150.0\n"
        "2.0,2023-12-31T23:00:00,150.0\n"
        "2.0,2024-01-01T00:00:00,150.0\n"
        "2.0,2024-01-01T01:00:00,150.0\n"
        "2.0,2024-01-01T02:00:00,150.0\n"
        "2.0,2024-01-01T03:00:00,150.0\n"
    )

    result = _rope(
        "--cache-path", cache, "forecast",
        "--start", FORECAST_START, "--horizon", str(FORECAST_HORIZON),
        "--config", str(conf), "--driver", str(driver_csv),
    )
    assert result.returncode == 0, f"forecast with --driver failed:\n{result.stderr}"
    data = json.loads(result.stdout.strip().splitlines()[-1])
    assert data["status"] == "ok"


def test_forecast_warmup_runs_wider_but_writes_and_queries_only_the_requested_window(tmp_path):
    """warmup_time_hours widens the run window, but only [start, start+horizon] is ever written or queryable."""
    conf = tmp_path / "rope.conf"
    conf.write_text(
        f"[forecast]\n"
        f"warmup_time_hours = 24\n"
        f"[paths]\n"
        f"exported_dir = {FIXTURE_DIR / 'test_models'}\n"
        f"driver_path  = {FIXTURE_DIR / 'sw_test_long.csv'}\n"
    )
    cache = str(tmp_path / "forecast_grid.bin")

    result = _rope(
        "--cache-path", cache, "forecast",
        "--start", FORECAST_START, "--horizon", str(FORECAST_HORIZON),
        "--config", str(conf),
    )
    assert result.returncode == 0, f"forecast with warmup failed:\n{result.stderr}"
    data = json.loads(result.stdout.strip().splitlines()[-1])
    assert data["status"] == "ok"
    assert data["window_start"] == "2024-01-01T00:00:00"
    assert data["window_end"]   == "2024-01-01T03:00:00"

    in_range = _rope(
        "--cache-path", cache, "get", "--mode", "hold",
        "--time", FORECAST_START.replace(" ", "T"),
        "--lst", "12.0", "--lat", "45.0", "--alt", "400.0",
    )
    assert in_range.returncode == 0, f"query at start_time should succeed:\n{in_range.stderr}"

    before_start = _rope(
        "--cache-path", cache, "get", "--mode", "hold",
        "--time", "2023-12-31T23:00:00",
        "--lst", "12.0", "--lat", "45.0", "--alt", "400.0",
    )
    assert before_start.returncode != 0, "warmup hours must not be queryable"


# ---------------------------------------------------------------------------
# restart IC (--restart / --save-restart / [restart])
# ---------------------------------------------------------------------------

RESTART_START = "2024-01-01 10:00:00"


def _write_long_conf(path: Path, extra: str = "") -> None:
    """Config against sw_test_long.csv (wide enough for warm-up and restart windows)."""
    path.write_text(
        f"[forecast]\n"
        f"warmup_time_hours = 24\n"
        f"[paths]\n"
        f"exported_dir = {FIXTURE_DIR / 'test_models'}\n"
        f"driver_path  = {FIXTURE_DIR / 'sw_test_long.csv'}\n"
        f"{extra}"
    )


def _forecast(cache, conf, start, horizon, *extra):
    """Runs `rope forecast` against `cache`/`conf` with extra flags."""
    return _rope(
        "--cache-path", str(cache), "forecast",
        "--start", start, "--horizon", str(horizon),
        "--config", str(conf), *extra,
    )


def _status(result) -> dict:
    """Parses the forecast status JSON from the last stdout line."""
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def saved_restart(tmp_path_factory):
    """A .lsbin saved by a 20h forecast from FORECAST_START (24h warm-up included)."""
    tmp  = tmp_path_factory.mktemp("rope_restart")
    conf = tmp / "rope.conf"
    _write_long_conf(conf)
    state = tmp / "state.lsbin"
    result = _forecast(tmp / "grid.bin", conf, FORECAST_START, 20, "--save-restart", str(state))
    assert result.returncode == 0, f"save-restart forecast failed:\n{result.stderr}"
    data = _status(result)
    assert data["ic"] == "ic_lookup_table"
    assert data["restart_saved"] == str(state)
    assert state.is_file()
    return state


def test_restart_flag_restarts_skips_warmup_and_is_queryable(saved_restart, tmp_path):
    conf  = tmp_path / "rope.conf"
    _write_long_conf(conf)
    cache = tmp_path / "grid.bin"
    result = _forecast(cache, conf, RESTART_START, 5, "--restart", str(saved_restart))
    assert result.returncode == 0, f"restart forecast failed:\n{result.stderr}"
    data = _status(result)
    assert data["ic"] == "restart"
    assert data["restart_path"] == str(saved_restart)
    assert data["warmup_skipped_hours"] == 24
    assert data["window_start"] == "2024-01-01T10:00:00"
    assert data["window_end"]   == "2024-01-01T15:00:00"
    assert "warm-up skipped (warmup_time_hours=24)" in result.stderr

    probe = _rope(
        "--cache-path", str(cache), "get", "--mode", "interp",
        "--time", "2024-01-01T12:30:00", "--lst", "12.0", "--lat", "45.0", "--alt", "400.0",
    )
    assert probe.returncode == 0, probe.stderr


def test_restart_config_section_selects_restart(saved_restart, tmp_path):
    conf = tmp_path / "rope.conf"
    _write_long_conf(conf, f"[restart]\nrestart = true\npath = {saved_restart}\n")
    result = _forecast(tmp_path / "grid.bin", conf, RESTART_START, 3)
    assert result.returncode == 0, result.stderr
    assert _status(result)["ic"] == "restart"


def test_restart_flag_overrides_config_path(saved_restart, tmp_path):
    conf = tmp_path / "rope.conf"
    _write_long_conf(conf, f"[restart]\nrestart = true\npath = {tmp_path / 'missing.lsbin'}\n")
    result = _forecast(tmp_path / "grid.bin", conf, RESTART_START, 3, "--restart", str(saved_restart))
    assert result.returncode == 0, result.stderr
    assert _status(result)["restart_path"] == str(saved_restart)


def test_restart_config_false_uses_manifest_ic(saved_restart, tmp_path):
    conf = tmp_path / "rope.conf"
    _write_long_conf(conf, f"[restart]\nrestart = false\npath = {saved_restart}\n")
    result = _forecast(tmp_path / "grid.bin", conf, RESTART_START, 3)
    assert result.returncode == 0, result.stderr
    data = _status(result)
    assert data["ic"] == "ic_lookup_table"
    assert "warmup_skipped_hours" not in data


def test_restart_config_true_without_path_fails(tmp_path):
    conf = tmp_path / "rope.conf"
    _write_long_conf(conf, "[restart]\nrestart = true\n")
    result = _forecast(tmp_path / "grid.bin", conf, RESTART_START, 3)
    assert result.returncode != 0
    assert "restart.path" in result.stderr


@pytest.mark.parametrize("case", ["missing_file", "uncovered_window"])
def test_failed_restart_leaves_existing_cache_intact(saved_restart, tmp_path, case):
    conf  = tmp_path / "rope.conf"
    _write_long_conf(conf)
    cache = tmp_path / "grid.bin"
    first = _forecast(cache, conf, FORECAST_START, FORECAST_HORIZON)
    assert first.returncode == 0, first.stderr
    before = cache.read_bytes()

    if case == "missing_file":
        bad = _forecast(cache, conf, RESTART_START, 3, "--restart", str(tmp_path / "nope.lsbin"))
        assert "cannot open restart file" in bad.stderr
    else:
        # The saved state starts at 2023-12-31T00; a window ending there needs earlier hours.
        bad = _forecast(cache, conf, "2023-12-31 00:00:00", 3, "--restart", str(saved_restart))
        assert "no latent at" in bad.stderr
    assert bad.returncode != 0
    assert cache.read_bytes() == before, "a failed restart must not clobber the cache file"


def test_failed_forecast_never_writes_or_clobbers_save_restart(saved_restart, tmp_path):
    conf = tmp_path / "rope.conf"
    _write_long_conf(conf)
    existing = tmp_path / "existing.lsbin"
    existing.write_bytes(saved_restart.read_bytes())
    before = existing.read_bytes()
    fresh = tmp_path / "fresh.lsbin"

    for target in (existing, fresh):
        bad = _forecast(tmp_path / "grid.bin", conf, RESTART_START, 3,
                        "--restart", str(tmp_path / "nope.lsbin"), "--save-restart", str(target))
        assert bad.returncode != 0
    assert existing.read_bytes() == before
    assert not fresh.exists()
    assert list(tmp_path.glob("*.tmp-*")) == []


def test_save_restart_into_missing_directory_fails_before_running(tmp_path):
    conf = tmp_path / "rope.conf"
    _write_long_conf(conf)
    cache = tmp_path / "grid.bin"
    result = _forecast(cache, conf, FORECAST_START, 3,
                       "--save-restart", str(tmp_path / "no_such_dir" / "s.lsbin"))
    assert result.returncode != 0
    assert "directory does not exist" in result.stderr
    assert not cache.exists()


def test_restart_chain_from_a_restarted_run(saved_restart, tmp_path):
    """A restarted run can itself save a state that a further restart accepts."""
    conf = tmp_path / "rope.conf"
    _write_long_conf(conf)
    second = tmp_path / "second.lsbin"
    r1 = _forecast(tmp_path / "grid.bin", conf, RESTART_START, 6,
                   "--restart", str(saved_restart), "--save-restart", str(second))
    assert r1.returncode == 0, r1.stderr
    r2 = _forecast(tmp_path / "grid.bin", conf, "2024-01-01 14:00:00", 3, "--restart", str(second))
    assert r2.returncode == 0, r2.stderr
    assert _status(r2)["ic"] == "restart"


def test_rope_binding_forecast_restart_kwargs(saved_restart, tmp_path):
    sys.path.insert(0, str(_project_root / "python"))
    from rope import Rope

    conf = tmp_path / "rope.conf"
    _write_long_conf(conf)
    out = tmp_path / "binding.lsbin"
    r = Rope(lib_path=Path(ROPE_LIB), exe_path=Path(ROPE_EXE),
             cache_path=str(tmp_path / "grid.bin"), config_path=conf)
    result = r.forecast(RESTART_START, 4, restart=saved_restart, save_restart=out)
    assert result["ic"] == "restart"
    assert result["restart_saved"] == str(out)
    assert out.is_file()


def test_rope_binding_forecast_uses_custom_cache_path(tmp_path):
    """Regression test: Rope.forecast() must pass --cache-path when a custom
    cache_path is configured -- otherwise it silently falls back to the
    default per-user cache file, which could read/write state unrelated to
    this Rope instance.
    """
    sys.path.insert(0, str(_project_root / "python"))
    from rope import Rope

    lib_path = Path(ROPE_LIB)
    assert lib_path.is_file(), f"{lib_path} not built"

    conf = tmp_path / "rope_binding.conf"
    _write_conf(conf)
    custom_cache = str(tmp_path / "custom_forecast_grid.bin")

    r = Rope(lib_path=lib_path, exe_path=Path(ROPE_EXE), cache_path=custom_cache, config_path=conf)
    result = r.forecast(FORECAST_START, FORECAST_HORIZON)
    assert result["status"] == "ok"

    # The cache file must actually have been written at the custom path (not
    # the default per-user one) -- reading it directly via the CLI proves it.
    probe = _rope(
        "--cache-path", custom_cache, "get", "--mode", "interp",
        "--time", QUERY_TIME, "--lst", "12.0", "--lat", "45.0", "--alt", "400.0",
    )
    assert probe.returncode == 0


def test_rope_binding_forecast_with_explicit_drivers(tmp_path):
    """Rope.forecast(drivers=...) writes a temp CSV and passes --driver,
    overriding paths.driver_path for this call only (all-or-nothing: the
    dict must cover the full history+horizon window itself)."""
    sys.path.insert(0, str(_project_root / "python"))
    from rope import Rope

    conf = tmp_path / "rope_binding.conf"
    _write_conf(conf)
    cache = str(tmp_path / "explicit_drivers_forecast_grid.bin")

    r = Rope(lib_path=Path(ROPE_LIB), exe_path=Path(ROPE_EXE), cache_path=cache, config_path=conf)
    result = r.forecast(
        FORECAST_START, FORECAST_HORIZON,
        drivers={
            "datetime": [
                "2023-12-31T22:00:00", "2023-12-31T23:00:00",
                "2024-01-01T00:00:00", "2024-01-01T01:00:00",
                "2024-01-01T02:00:00", "2024-01-01T03:00:00",
            ],
            "kp":  [2.0] * 6,
            "f10": [150.0] * 6,
        },
    )
    assert result["status"] == "ok"


def test_rope_binding_forecast_with_explicit_drivers_f10_41day_avg(tmp_path):
    """drivers=... may supply 'f10_41day_avg' directly like any other raw
    column -- it is no longer a reserved, always-derived name."""
    sys.path.insert(0, str(_project_root / "python"))
    from rope import Rope

    conf = tmp_path / "rope_binding.conf"
    _write_conf(conf)
    cache = str(tmp_path / "f10_41day_avg_forecast_grid.bin")

    r = Rope(lib_path=Path(ROPE_LIB), exe_path=Path(ROPE_EXE), cache_path=cache, config_path=conf)
    result = r.forecast(
        FORECAST_START, FORECAST_HORIZON,
        drivers={
            "datetime": [
                "2023-12-31T22:00:00", "2023-12-31T23:00:00",
                "2024-01-01T00:00:00", "2024-01-01T01:00:00",
                "2024-01-01T02:00:00", "2024-01-01T03:00:00",
            ],
            "kp":            [2.0] * 6,
            "f10":           [150.0] * 6,
            "f10_41day_avg": [148.5] * 6,
        },
    )
    assert result["status"] == "ok"


def test_rope_binding_get_model_info(tmp_path):
    sys.path.insert(0, str(_project_root / "python"))
    from rope import Rope

    conf = tmp_path / "rope_binding.conf"
    _write_conf(conf)

    r = Rope(lib_path=Path(ROPE_LIB), exe_path=Path(ROPE_EXE), config_path=conf)
    info = r.get_model_info()
    assert info["kind"] == "stacked_ensemble"
    assert info["drivers"]["source"] == "celestrak_sw"
    names = [c["name"] for c in info["drivers"]["columns"]]
    assert names == ["f10", "kp", "t1", "t2", "t3", "t4"]
    assert info["ic"]["axes"] == ["f10", "kp"]


def test_rope_binding_print_model_smoke(tmp_path, capsys):
    sys.path.insert(0, str(_project_root / "python"))
    from rope import Rope

    conf = tmp_path / "rope_binding.conf"
    _write_conf(conf)

    r = Rope(lib_path=Path(ROPE_LIB), exe_path=Path(ROPE_EXE), config_path=conf)
    r.print_model()
    out = capsys.readouterr().out
    assert "Model kind:" in out
    assert "f10" in out


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------

def test_manifest_prints_driver_columns(forecast_cache):
    result = _rope("manifest", "--config", forecast_cache.conf)
    assert result.returncode == 0
    assert "Driver columns" in result.stdout
    assert "f10" in result.stdout
    assert "kp" in result.stdout


def test_manifest_json_is_well_formed(forecast_cache):
    result = _rope("manifest", "--config", forecast_cache.conf, "--json")
    assert result.returncode == 0
    data = json.loads(result.stdout)
    assert data["kind"] == "stacked_ensemble"
    assert data["drivers"]["source"] == "celestrak_sw"
    names = [c["name"] for c in data["drivers"]["columns"]]
    assert names == ["f10", "kp", "t1", "t2", "t3", "t4"]
    assert data["ic"]["axes"] == ["f10", "kp"]
    assert len(data["fingerprint"]) == 16
    int(data["fingerprint"], 16)


# ---------------------------------------------------------------------------
# get — single point
# ---------------------------------------------------------------------------

def test_get_interp_returns_valid_point(forecast_cache):
    result = forecast_cache.run(
        "get", "--mode", "interp",
        "--time", QUERY_TIME, "--lst", "12.0", "--lat", "45.0", "--alt", "400.0",
    )
    assert result.returncode == 0
    data = json.loads(result.stdout)
    assert data["density"]     > 0
    assert data["uncertainty"] >= 0


def test_get_hold_returns_valid_point(forecast_cache):
    result = forecast_cache.run(
        "get", "--mode", "hold",
        "--time", QUERY_TIME, "--lst", "12.0", "--lat", "45.0", "--alt", "400.0",
    )
    assert result.returncode == 0
    data = json.loads(result.stdout)
    assert data["density"]     > 0
    assert data["uncertainty"] >= 0


def test_get_time_out_of_range_fails(forecast_cache):
    result = forecast_cache.run(
        "get", "--mode", "interp",
        "--time", "2030-01-01T00:00:00",
        "--lst", "12.0", "--lat", "45.0", "--alt", "400.0",
        timeout=10,
    )
    assert result.returncode != 0


def test_get_without_forecast_fails_clearly(tmp_path):
    missing_cache = str(tmp_path / "never_written.bin")
    result = _rope(
        "--cache-path", missing_cache, "get", "--mode", "interp",
        "--time", QUERY_TIME, "--lst", "12.0", "--lat", "45.0", "--alt", "400.0",
        timeout=10,
    )
    assert result.returncode != 0
    assert "forecast" in result.stderr.lower()


# ---------------------------------------------------------------------------
# get — batch
# ---------------------------------------------------------------------------

def test_batch_get_from_csv(forecast_cache, tmp_path):
    csv = tmp_path / "queries.csv"
    csv.write_text(
        "YYYY,MM,DD,HH,MIN,SS,lst,lat,alt_km\n"
        "2024,01,01,01,00,00,12.0,45.0,400.0\n"
        "2024,01,01,01,30,00,6.0,-30.0,300.0\n"
    )
    out = tmp_path / "results.json"
    result = forecast_cache.run(
        "get", "--mode", "interp",
        "--file", str(csv), "--output", str(out),
        timeout=15,
    )
    assert result.returncode == 0
    rows = json.loads(out.read_text())
    assert len(rows) == 2
    for row in rows:
        assert row["density"]     > 0
        assert row["uncertainty"] >= 0


# ---------------------------------------------------------------------------
# get — altitude extrapolation
# ---------------------------------------------------------------------------

def test_get_altitude_extrapolation_default_on_succeeds(forecast_cache):
    result = forecast_cache.run(
        "get", "--mode", "interp",
        "--time", QUERY_TIME, "--lst", "12.0", "--lat", "45.0", "--alt", "1200.0",
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["density"]     > 0
    assert data["uncertainty"] >= 0


def test_get_altitude_extrapolation_disabled_fails(forecast_cache):
    result = forecast_cache.run(
        "get", "--mode", "interp", "--no-extrapolate-altitude",
        "--time", QUERY_TIME, "--lst", "12.0", "--lat", "45.0", "--alt", "1200.0",
        timeout=10,
    )
    assert result.returncode != 0


def test_get_altitude_extrapolation_hard_ceiling_fails(forecast_cache):
    result = forecast_cache.run(
        "get", "--mode", "interp",
        "--time", QUERY_TIME, "--lst", "12.0", "--lat", "45.0", "--alt", "2500.0",
        timeout=10,
    )
    assert result.returncode != 0


def test_get_altitude_n_etp_pts_flag_accepted(forecast_cache):
    result = forecast_cache.run(
        "get", "--mode", "interp", "--n-etp-pts", "4",
        "--time", QUERY_TIME, "--lst", "12.0", "--lat", "45.0", "--alt", "1200.0",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["density"] > 0


def test_get_n_etp_pts_out_of_range_fails(forecast_cache):
    result = forecast_cache.run(
        "get", "--mode", "interp", "--n-etp-pts", "1000",
        "--time", QUERY_TIME, "--lst", "12.0", "--lat", "45.0", "--alt", "1200.0",
        timeout=10,
    )
    assert result.returncode != 0


def test_get_config_interpolation_section_disables_extrapolation(forecast_cache, tmp_path):
    conf = tmp_path / "rope_no_extrap.conf"
    _write_conf(conf)
    with open(conf, "a") as f:
        f.write("\n[interpolation]\nextrapolate_altitude = false\n")

    result = forecast_cache.run(
        "get", "--mode", "interp", "--config", str(conf),
        "--time", QUERY_TIME, "--lst", "12.0", "--lat", "45.0", "--alt", "1200.0",
        timeout=10,
    )
    assert result.returncode != 0


def test_get_cli_flag_overrides_config(forecast_cache, tmp_path):
    # Config leaves extrapolation on (the default); --no-extrapolate-altitude must still win.
    conf = tmp_path / "rope_extrap_on.conf"
    _write_conf(conf)
    with open(conf, "a") as f:
        f.write("\n[interpolation]\nextrapolate_altitude = true\n")

    result = forecast_cache.run(
        "get", "--mode", "interp", "--config", str(conf), "--no-extrapolate-altitude",
        "--time", QUERY_TIME, "--lst", "12.0", "--lat", "45.0", "--alt", "1200.0",
        timeout=10,
    )
    assert result.returncode != 0


# ---------------------------------------------------------------------------
# get — altitude extrapolation (via Python binding)
# ---------------------------------------------------------------------------

def test_rope_binding_set_extrapolation(forecast_cache):
    sys.path.insert(0, str(_project_root / "python"))
    from rope import Rope, RopeError

    r = Rope(lib_path=Path(ROPE_LIB), cache_path=forecast_cache.cache_path)
    with r:
        result = r.get(time=QUERY_TIME, lst=12.0, lat=45.0, alt_km=1200.0)
        assert result["density"] > 0

        r.set_extrapolation(extrapolate_altitude=False)
        with pytest.raises(RopeError):
            r.get(time=QUERY_TIME, lst=12.0, lat=45.0, alt_km=1200.0)

        r.set_extrapolation(extrapolate_altitude=True, n_etp_pts=4)
        result = r.get(time=QUERY_TIME, lst=12.0, lat=45.0, alt_km=1200.0)
        assert result["density"] > 0


def test_rope_binding_constructor_extrapolation_params(forecast_cache):
    sys.path.insert(0, str(_project_root / "python"))
    from rope import Rope, RopeError

    r = Rope(lib_path=Path(ROPE_LIB), cache_path=forecast_cache.cache_path,
             extrapolate_altitude=False)
    with r:
        with pytest.raises(RopeError):
            r.get(time=QUERY_TIME, lst=12.0, lat=45.0, alt_km=1200.0)


# ---------------------------------------------------------------------------
# Discard-on-reforecast invariant
# ---------------------------------------------------------------------------

def test_second_forecast_discards_first(tmp_path):
    """A new `rope forecast` fully replaces the cache file -- there is no
    server holding old state around, so a query valid only under the first
    forecast's window must fail once a second, differently-shaped forecast
    has been written to the same cache path.
    """
    cache = str(tmp_path / "forecast_grid.bin")
    conf  = tmp_path / "rope.conf"
    _write_conf(conf)

    # horizon=3 -> window covers 2024-01-01T00:00:00 .. 03:00:00
    first = _rope(
        "--cache-path", cache, "forecast",
        "--start", FORECAST_START, "--horizon", "3", "--config", str(conf),
    )
    assert first.returncode == 0

    late_time = "2024-01-01T03:00:00"
    probe_a = _rope(
        "--cache-path", cache, "get", "--mode", "interp",
        "--time", late_time, "--lst", "12.0", "--lat", "45.0", "--alt", "400.0",
    )
    assert probe_a.returncode == 0, "sanity check: first forecast's window must include late_time"

    # horizon=1 -> window covers 2024-01-01T00:00:00 .. 01:00:00
    second = _rope(
        "--cache-path", cache, "forecast",
        "--start", FORECAST_START, "--horizon", "1", "--config", str(conf),
    )
    assert second.returncode == 0

    probe_b = _rope(
        "--cache-path", cache, "get", "--mode", "interp",
        "--time", late_time, "--lst", "12.0", "--lat", "45.0", "--alt", "400.0",
        timeout=10,
    )
    assert probe_b.returncode != 0, "old (horizon=3) window must be gone after re-forecasting with horizon=1"


# ---------------------------------------------------------------------------
# Pipeline load failure — a failed forecast never touches an existing cache
# ---------------------------------------------------------------------------

def test_bad_exported_dir_forecast_fails_but_existing_cache_survives(tmp_path):
    cache    = str(tmp_path / "forecast_grid.bin")
    good_conf = tmp_path / "rope_good.conf"
    _write_conf(good_conf)

    first = _rope(
        "--cache-path", cache, "forecast",
        "--start", FORECAST_START, "--horizon", str(FORECAST_HORIZON),
        "--config", str(good_conf),
    )
    assert first.returncode == 0, f"initial forecast failed:\n{first.stderr}"

    # Now point at a directory with no model artifacts at all -- the pipeline
    # fails to load. That failure must not touch the cache file written above.
    bad_conf  = tmp_path / "rope_bad.conf"
    empty_dir = tmp_path / "empty_models"
    empty_dir.mkdir()
    _write_conf(bad_conf, exported_dir=empty_dir)

    second = _rope(
        "--cache-path", cache, "forecast",
        "--start", FORECAST_START, "--horizon", str(FORECAST_HORIZON),
        "--config", str(bad_conf),
    )
    assert second.returncode != 0

    # The cache file from the first, successful forecast must still be intact.
    probe = _rope(
        "--cache-path", cache, "get", "--mode", "interp",
        "--time", QUERY_TIME, "--lst", "12.0", "--lat", "45.0", "--alt", "400.0",
    )
    assert probe.returncode == 0, "a failed forecast must not clobber the existing cache file"
