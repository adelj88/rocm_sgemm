"""Module contract and end-to-end workflow tests for `rocm_sgemm` `tune.py` (CPU-only)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_SALBO_SRC = os.environ.get("SALBO_SRC")
if _SALBO_SRC and _SALBO_SRC not in sys.path:
    sys.path.insert(0, _SALBO_SRC)

import tune as sgemm_tune  # noqa: E402


def _make_stub_tuner_bin(tmp_path: Path) -> str:
    stub = tmp_path / "stub_tuner.py"
    if not stub.exists():
        payload = json.dumps(
            {
                "project_source_dir": str(tmp_path),
                "rmtile_include_dir": str(tmp_path),
                "rocm_include_dir": str(tmp_path),
            }
        )
        stub.write_text(f"#!{sys.executable}\nprint({payload!r})\n", encoding="utf-8")
        stub.chmod(0o755)
    return str(stub)


def _make_tuner(tmp_path: Path, seed: int = 42, batch_size: int = 8) -> sgemm_tune.SGEMMTuner:
    tuner = sgemm_tune.SGEMMTuner(
        tuner_bin=_make_stub_tuner_bin(tmp_path),
        gpu_arch="gfx1151",
        max_shared_memory=65536,
        random_seed=seed,
        batch_size=batch_size,
        jobs=1,
        n_jobs=1,
        cache_dir=str(tmp_path / f"cache_{seed}"),
    )
    tuner._warmup = lambda *args, **kwargs: None  # type: ignore[method-assign]
    return tuner


def _synthetic_sgemm_oracle(cfg: dict, rng: np.random.Generator) -> tuple[str, float]:
    """Smooth two-basin roofline SGEMM latency model with spill/compile cliffs and 1.5% jitter.

    - Global optimum basin (~1.00 ms): bm=128, bn=128, thread_tile ~ (8, 8), block_k=16, sb=0, swz=8.
    - Mediocre local basin (~1.48 ms): bm=64, bn=64, thread_tile ~ (4, 4).
    - Spill cliff: thread_tile_m*thread_tile_n >= 64 with block_k >= 32.
    """
    bm, bn = sgemm_tune.SGEMMTuner._block_dims(cfg)
    bk = int(cfg["block_k"])
    tm, tn = int(cfg["thread_tile_m"]), int(cfg["thread_tile_n"])
    sb = int(cfg["single_buffer"])
    swz = int(cfg["swizzle"])

    if (tm * tn >= 64 and bk >= 32) or (bm * bn >= 128 * 128 and sb == 0 and bk >= 32):
        return ("SPILL", float("inf"))
    if sb == 1 and bk == 32 and swz == 1:
        return ("COMPILE_ERR", float("inf"))

    d_global = (
        (np.log2(max(bm, 16)) - 7.0) ** 2
        + (np.log2(max(bn, 16)) - 7.0) ** 2
        + 0.20 * ((np.log2(max(tm, 1)) - 3.0) ** 2 + (np.log2(max(tn, 1)) - 3.0) ** 2)
    )
    d_local = (np.log2(max(bm, 16)) - 6.0) ** 2 + (np.log2(max(bn, 16)) - 6.0) ** 2
    base = min(1.00 + 0.22 * d_global, 1.48 + 0.35 * d_local)

    base += 0.10 * abs(np.log2(max(bk, 4)) - 4.0)
    base += 0.08 if sb == 1 else 0.0
    base += 0.05 if swz != 8 else 0.0
    return ("OK", float(base * (1.0 + 0.015 * rng.normal())))


def test_module_space_constraints_and_io_roundtrip_with_failures(tmp_path: Path) -> None:
    tuner = _make_tuner(tmp_path)
    rng = np.random.default_rng(7)
    for la, lb, lc in [(0, 0, 0), (0, 1, 0), (1, 0, 1), (1, 1, 1)]:
        space = tuner._build_space(la, lb, lc)
        samples = space.sample(40, rng, validate=True)
        assert len(samples) >= 20
        for cfg in samples:
            assert tuner._check_constraints(cfg, la, lb, lc)
            bm, bn = tuner._block_dims(cfg)
            lds = tuner._calc_lds(bm, bn, cfg["block_k"], la, lb)
            mem = (1 if cfg["single_buffer"] else 2) * lds * 4
            assert 0 < mem <= tuner.max_shared_memory

    sample_cfg = tuner._build_space(0, 1, 0).sample(1, rng, validate=True)[0]
    results = {
        "2048x2048x2048": {
            "0_1_0": {
                "M": 2048,
                "N": 2048,
                "K": 2048,
                "layout": {"A": "row_major", "B": "col_major", "C": "row_major"},
                "config": sample_cfg,
                "avg_time_ms": 1.30,
                "evaluations": 100,
                "memory_used_bytes": 16384,
                "space_coverage_percent": 0.5,
            }
        }
    }
    out_json = tmp_path / "sgemm_config_gfx1151.json"
    sgemm_tune.write_output_json(str(out_json), results)
    loaded = sgemm_tune.load_existing_json(str(out_json))
    assert loaded is not None and "2048x2048x2048" in loaded
    merged = sgemm_tune.merge_results(loaded, {})
    assert merged["2048x2048x2048"]["0_1_0"]["config"] == sample_cfg

    assert sgemm_tune.load_existing_json(str(tmp_path / "missing.json")) is None
    bad = tmp_path / "bad.json"
    bad.write_text("{corrupt", encoding="utf-8")
    assert sgemm_tune.load_existing_json(str(bad)) is None

    # Pre-existing scratch_gfx1151.json must be ignored so stale spills never poison fresh runs.
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        (tmp_path / "scratch_gfx1151.json").write_text("[[[1,1,1,1,1,1,1,1], [0,0,0]]]")
        t2 = _make_tuner(tmp_path)
        assert not any(t2._layout_infeasible.values())
    finally:
        os.chdir(old_cwd)


def test_workflow_from_scratch_3seed_convergence(tmp_path: Path) -> None:
    times = []
    for seed in (0, 7, 42):
        tuner = _make_tuner(tmp_path, seed=seed, batch_size=8)
        rng = np.random.default_rng(1000 + seed)
        tuner._compile_batch = lambda cfgs, *a, **kw: len(cfgs)  # type: ignore[method-assign]
        tuner._bench_compiled = lambda cfg, *a, **kw: _synthetic_sgemm_oracle(cfg, rng)  # type: ignore[method-assign]
        res = tuner.tune_layout(2048, 2048, 2048, 0, 1, 0, max_evaluations=120)
        assert res is not None and res["time_ms"] < 1.25
        times.append(res["time_ms"])
    assert max(times) - min(times) < 0.25


def test_workflow_input_warm_start_escapes_mediocre_basin(tmp_path: Path) -> None:
    tuner = _make_tuner(tmp_path, seed=42, batch_size=8)
    rng = np.random.default_rng(2042)
    tuner._compile_batch = lambda cfgs, *a, **kw: len(cfgs)  # type: ignore[method-assign]
    tuner._bench_compiled = lambda cfg, *a, **kw: _synthetic_sgemm_oracle(cfg, rng)  # type: ignore[method-assign]
    mediocre = {
        "warps_m": 2, "warps_n": 2, "warp_tile_m_count": 2, "warp_tile_n_count": 2,
        "thread_tile_m": 4, "thread_tile_n": 4, "threads_n": 4, "block_k": 8,
        "single_buffer": 1, "swizzle": 4,
    }
    res = tuner.tune_layout(2048, 2048, 2048, 0, 1, 0, max_evaluations=120, existing_baseline=mediocre)
    assert res is not None and res["time_ms"] < 1.25
