#!/usr/bin/env python3
"""SGEMM kernel configuration tuner powered by SALBO + parallel amdclang++ + persistent Google Benchmark.

Compiles candidate `.hsaco` code objects through the exact production AOT LTO pipeline
(`amdclang++ -x hip -c -fPIC` -> `.hip_fatbin` unbundle, zero hipRTC drift),
caches compiled `.hsaco` objects on disk across matrix sizes, and benchmarks them inside a
single persistent `./tuner --server` process using Google Benchmark.

Dependencies: salbo (numpy, scikit-learn).
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


def _bootstrap_salbo():
    """Locate salbo from site-packages, SALBO_DIR, FetchContent _deps, or sibling ~/code/salbo."""
    candidates = []
    env_dir = os.environ.get("SALBO_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / "src")
        candidates.append(Path(env_dir))
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / "_deps" / "salbo-src" / "src")
        candidates.append(parent / "build" / "_deps" / "salbo-src" / "src")
        candidates.append(parent / "salbo" / "src")
    candidates.append(Path.home() / "code" / "salbo" / "src")
    for p in candidates:
        if (p / "salbo" / "__init__.py").is_file() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
            break


_bootstrap_salbo()

from salbo import (  # noqa: E402
    AutoSearch,
    BatchSelector,
    ChoiceParam,
    ExpectedImprovement,
    Infeasible,
    IntParam,
    LaplaceFeasibility,
    Optimizer,
    RandomForestSurrogate,
    SearchSpace,
    canonical_key,
)


PARAM_ORDER = [
    'warps_m', 'warps_n',
    'warp_tile_m_count', 'warp_tile_n_count',
    'thread_tile_m', 'thread_tile_n', 'threads_n', 'block_k',
    'single_buffer', 'swizzle',
]

LDS_PAD = 4
MAX_VGPRS = 256


class PersistentTunerServer:
    """Manages one persistent `./tuner --server` Google Benchmark worker process."""

    def __init__(self, tuner_bin):
        self.tuner_bin = tuner_bin
        self._proc = None

    def start(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            [self.tuner_bin, "--server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def bench(self, hsaco_path, symbol, M, N, K, grid_x, block_size, min_time_s=0.15):
        self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        cmd = f"BENCH {hsaco_path} {symbol} {M} {N} {K} {grid_x} {block_size} {min_time_s}\n"
        try:
            self._proc.stdin.write(cmd)
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
        except Exception:
            self.restart()
            return ("ERR", "pipe_error")
        if not line:
            self.restart()
            return ("ERR", "eof")
        parts = line.strip().split()
        if not parts:
            return ("ERR", "empty")
        if parts[0] == "OK" and len(parts) >= 2:
            return ("OK", float(parts[1]))
        if parts[0] == "SPILL":
            return ("SPILL", int(parts[1]) if len(parts) >= 2 else 1)
        return ("ERR", " ".join(parts[1:]))

    def restart(self):
        self.close()
        self.start()

    def close(self):
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            self._proc = None


class SGEMMTuner:
    """SALBO + parallel amdclang++ + persistent Google Benchmark tuner for SGEMM."""

    RF_TREES = 48

    def __init__(self, max_shared_memory=65536, gpu_arch="gfx1100",
                 random_seed=42, tuner_bin="./rocm_sgemm/tuner",
                 compiler=None, jobs=None, batch_size=8, min_time_s=0.15,
                 async_compile=False, cache_dir=None, n_jobs=1):
        self.max_shared_memory = max_shared_memory
        self.gpu_arch = gpu_arch
        self.random_seed = random_seed
        self.tuner_bin = tuner_bin
        self.batch_size = max(1, int(batch_size))
        self.min_time_s = float(min_time_s)
        self.async_compile = bool(async_compile)
        self.jobs = int(jobs) if jobs is not None else max(1, min(os.cpu_count() or 4, 16))
        self.n_jobs = n_jobs

        # Query CMake-baked include paths from `./tuner --paths`.
        paths_out = subprocess.check_output([self.tuner_bin, "--paths"], text=True).strip()
        paths = json.loads(paths_out)
        self.project_include = str(Path(paths["project_source_dir"]) / "include" / "rocm_sgemm")
        self.rmtile_include = paths["rmtile_include_dir"]
        rocm_root = Path(paths["rocm_include_dir"])
        self.compiler = compiler or str(rocm_root / "bin" / "amdclang++")
        llvm_bin = rocm_root / "lib" / "llvm" / "bin"
        self.llvm_nm = str(llvm_bin / "llvm-nm") if (llvm_bin / "llvm-nm").is_file() else "llvm-nm"
        self.llvm_objcopy = (
            str(llvm_bin / "llvm-objcopy") if (llvm_bin / "llvm-objcopy").is_file() else "llvm-objcopy"
        )
        self.offload_bundler = (
            str(llvm_bin / "clang-offload-bundler")
            if (llvm_bin / "clang-offload-bundler").is_file()
            else "clang-offload-bundler"
        )

        self.cache_dir = Path(cache_dir or f".hsaco_cache_sgemm_{gpu_arch}").resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._compiled = {}  # cache_key -> (hsaco_path, symbol) or None

        self._layout_infeasible = defaultdict(dict)
        self._server = PersistentTunerServer(self.tuner_bin)

        self.param_space = {
            'warps_m':           [1, 2, 4, 8],
            'warps_n':           [1, 2, 4, 8],
            'warp_tile_m_count': [1, 2, 4, 8],
            'warp_tile_n_count': [1, 2, 4, 8],
            'thread_tile_m':     [1, 2, 4, 8],
            'thread_tile_n':     [1, 2, 4, 8],
            'threads_n':         [2, 4, 8, 16],
            'block_k':           [4, 8, 16, 32],
            'single_buffer':     [0, 1],
            'swizzle':           [4, 8],
        }

        self.param_names = list(self.param_space.keys())
        self.n_params = len(self.param_names)
        self.IDX = {name: i for i, name in enumerate(self.param_names)}
        self._param_values = [sorted(self.param_space[n]) for n in self.param_names]

        assert self.param_names == PARAM_ORDER, (
            f"param_space order {self.param_names} != PARAM_ORDER {PARAM_ORDER}")

        self._print_layout_estimate()

    def close(self):
        self._server.close()

    def _print_layout_estimate(self):
        import random
        total_cartesian = math.prod(len(v) for v in self._param_values)
        rng = random.Random(self.random_seed)
        n_samples = 20000
        picks = [tuple(rng.choice(self._param_values[i]) for i in range(self.n_params))
                 for _ in range(n_samples)]
        print(f"Estimated valid configurations per layout (sampled, cartesian={total_cartesian}):")
        for la in (0, 1):
            for lb in (0, 1):
                for lc in (0, 1):
                    hits = sum(1 for c in picks if self._check_constraints(c, la, lb, lc))
                    est = int(round(total_cartesian * hits / n_samples))
                    la_s = "row" if la == 0 else "col"
                    lb_s = "row" if lb == 0 else "col"
                    lc_s = "row" if lc == 0 else "col"
                    print(f"  A={la_s}, B={lb_s}, C={lc_s}: ~{est}")

    # ------------------------------------------------------------------
    # Configuration & constraint helpers
    # ------------------------------------------------------------------

    def _dict_to_tuple(self, d):
        return tuple(int(d[p]) for p in PARAM_ORDER)

    def _tuple_to_dict(self, config):
        return {name: int(config[i]) for i, name in enumerate(PARAM_ORDER)}

    def _check_constraints(self, config, layout_a=None, layout_b=None, layout_c=None):
        if isinstance(config, dict):
            config = self._dict_to_tuple(config)
        warps_m = config[self.IDX['warps_m']]
        warps_n = config[self.IDX['warps_n']]
        warp_tile_m_count = config[self.IDX['warp_tile_m_count']]
        warp_tile_n_count = config[self.IDX['warp_tile_n_count']]
        thread_tile_m = config[self.IDX['thread_tile_m']]
        thread_tile_n = config[self.IDX['thread_tile_n']]
        threads_n = config[self.IDX['threads_n']]
        block_k = config[self.IDX['block_k']]
        single_buffer = config[self.IDX['single_buffer']]
        swizzle = config[self.IDX['swizzle']]

        if any(x < 0 for x in config):
            return False
        if any(config[i] == 0 for i in range(self.n_params)
               if self.param_names[i] != 'single_buffer'):
            return False
        if 32 % threads_n != 0:
            return False
        if layout_a is not None and layout_b is not None:
            if layout_a == 0 and layout_b == 0 and swizzle != 8:
                return False

        threads_m = 32 // threads_n
        block_m = warps_m * warp_tile_m_count * thread_tile_m * threads_m
        block_n = warps_n * warp_tile_n_count * thread_tile_n * threads_n
        num_warps = warps_m * warps_n

        if num_warps == 1 or num_warps > 32:
            return False
        if block_m > 1024 or block_n > 1024:
            return False

        acc = warp_tile_m_count * warp_tile_n_count * thread_tile_m * thread_tile_n
        if acc > MAX_VGPRS:
            return False

        lds = self._calc_lds(block_m, block_n, block_k, layout_a, layout_b)
        buffers = 1 if single_buffer else 2
        if buffers * lds * 4 > self.max_shared_memory:
            return False
        return True

    def _build_space(self, la, lb, lc):
        params = [
            IntParam('warps_m', self.param_space['warps_m']),
            IntParam('warps_n', self.param_space['warps_n']),
            IntParam('warp_tile_m_count', self.param_space['warp_tile_m_count']),
            IntParam('warp_tile_n_count', self.param_space['warp_tile_n_count']),
            IntParam('thread_tile_m', self.param_space['thread_tile_m']),
            IntParam('thread_tile_n', self.param_space['thread_tile_n']),
            IntParam('threads_n', self.param_space['threads_n']),
            IntParam('block_k', self.param_space['block_k']),
            ChoiceParam('single_buffer', self.param_space['single_buffer']),
            ChoiceParam('swizzle', self.param_space['swizzle']),
        ]
        return SearchSpace(
            params,
            pre_filter=lambda cfg: self._check_constraints(cfg, la, lb, lc),
        )

    @staticmethod
    def _calc_lds(block_m, block_n, block_k, layout_a=None, layout_b=None):
        if layout_a is not None and layout_b is not None:
            pad_a = LDS_PAD if layout_a == 0 else 0
            pad_b = LDS_PAD if layout_b == 1 else 0
        else:
            pad_a, pad_b = 0, 0
        return block_k * (block_m + pad_a) + block_k * (block_n + pad_b)

    @staticmethod
    def _block_dims(d):
        threads_m = 32 // d['threads_n']
        block_m = d['warps_m'] * d['warp_tile_m_count'] * d['thread_tile_m'] * threads_m
        block_n = d['warps_n'] * d['warp_tile_n_count'] * d['thread_tile_n'] * d['threads_n']
        return block_m, block_n

    # ------------------------------------------------------------------
    # Parallel amdclang++ --offload-device-only compiler + disk cache
    # ------------------------------------------------------------------

    def _extract_symbol(self, hsaco_path):
        out = subprocess.check_output(
            [self.llvm_nm, "--defined-only", str(hsaco_path)],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[1] == "T" and "kernel_gemm_impl" in parts[2]:
                return parts[2]
        return None

    def _compile_one(self, cfg_dict, la, lb, lc, is_aligned):
        cfg_tuple = self._dict_to_tuple(cfg_dict)
        cache_key = (cfg_tuple, la, lb, lc, int(is_aligned))
        if cache_key in self._compiled:
            return cache_key, self._compiled[cache_key], False

        digest = hashlib.sha1(repr((cache_key, self.gpu_arch)).encode("utf-8")).hexdigest()[:16]
        hip_path = self.cache_dir / f"k_{digest}.hip"
        hsaco_path = self.cache_dir / f"k_{digest}.hsaco"
        sym_path = self.cache_dir / f"k_{digest}.sym"

        if hsaco_path.is_file() and sym_path.is_file():
            sym = sym_path.read_text(encoding="utf-8").strip()
            if sym:
                return cache_key, (str(hsaco_path), sym), False

        la_s = "m_layout::row_major" if la == 0 else "m_layout::col_major"
        lb_s = "m_layout::row_major" if lb == 0 else "m_layout::col_major"
        lc_s = "m_layout::row_major" if lc == 0 else "m_layout::col_major"
        d = cfg_dict
        src = (
            "#include <kernel/kernel.hpp>\n"
            "namespace rocm_sgemm {\n"
            f"template class kernel_gemm_impl<float, {lc_s}, {la_s}, {lb_s}, "
            f"{d['warps_m']}, {d['warps_n']}, {d['warp_tile_m_count']}, {d['warp_tile_n_count']}, "
            f"{d['thread_tile_m']}, {d['thread_tile_n']}, {d['threads_n']}, {d['block_k']}, "
            f"{d['single_buffer']}, {d['swizzle']}, {1 if is_aligned else 0}>;\n"
            "}\n"
        )
        hip_path.write_text(src, encoding="utf-8")

        tmp_obj = self.cache_dir / f"k_{digest}.tmp.o"
        tmp_fatbin = self.cache_dir / f"k_{digest}.tmp.fatbin"
        tmp_hsaco = self.cache_dir / f"k_{digest}.tmp.hsaco"
        # Compile with -c (runs full clang-linker-wrapper AOT LTO into .hip_fatbin without
        # host shared-library link overhead), then unbundle the device .hsaco for hipModuleLoad.
        cmd = [
            self.compiler,
            "-x", "hip",
            "-c",
            "-fPIC",
            "-O3",
            "-DNDEBUG",
            "-ffast-math",
            "-mcumode",
            "-std=gnu++20",
            f"--offload-arch={self.gpu_arch}",
            f"-I{self.project_include}",
            f"-I{self.rmtile_include}",
            str(hip_path),
            "-o", str(tmp_obj),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
            if res.returncode != 0 or not tmp_obj.is_file():
                return cache_key, None, True

            r_obj = subprocess.run(
                [self.llvm_objcopy, f"--dump-section=.hip_fatbin={tmp_fatbin}", str(tmp_obj)],
                capture_output=True, text=True, timeout=30, check=False,
            )
            if r_obj.returncode != 0 or not tmp_fatbin.is_file():
                return cache_key, None, True

            r_unb = subprocess.run(
                [
                    self.offload_bundler,
                    "--unbundle",
                    "--type=o",
                    f"--targets=hipv4-amdgcn-amd-amdhsa--{self.gpu_arch}",
                    f"--input={tmp_fatbin}",
                    f"--output={tmp_hsaco}",
                ],
                capture_output=True, text=True, timeout=30, check=False,
            )
            if r_unb.returncode != 0 or not tmp_hsaco.is_file():
                return cache_key, None, True

            sym = self._extract_symbol(tmp_hsaco)
            if not sym:
                return cache_key, None, True

            os.replace(tmp_hsaco, hsaco_path)
            sym_path.write_text(sym + "\n", encoding="utf-8")
            return cache_key, (str(hsaco_path), sym), True
        finally:
            tmp_obj.unlink(missing_ok=True)
            tmp_fatbin.unlink(missing_ok=True)
            tmp_hsaco.unlink(missing_ok=True)

    def _compile_batch(self, cfgs, M, N, la, lb, lc):
        """Compile all uncached configs in `cfgs` in parallel via amdclang++."""
        tasks = []
        seen_keys = set()
        for cfg in cfgs:
            bm, bn = self._block_dims(cfg)
            aligned = (M % bm == 0 and N % bn == 0)
            ck = (self._dict_to_tuple(cfg), la, lb, lc, int(aligned))
            if ck not in self._compiled and ck not in seen_keys:
                seen_keys.add(ck)
                tasks.append((cfg, la, lb, lc, aligned))

        newly_built = 0
        if tasks:
            with ThreadPoolExecutor(max_workers=min(self.jobs, len(tasks))) as ex:
                futs = [ex.submit(self._compile_one, *t) for t in tasks]
                for f in futs:
                    ck, artifact, was_built = f.result()
                    self._compiled[ck] = artifact
                    if was_built:
                        newly_built += 1
        return newly_built

    def _bench_compiled(self, cfg_dict, M, N, K, la, lb, lc):
        bm, bn = self._block_dims(cfg_dict)
        aligned = (M % bm == 0 and N % bn == 0)
        ck = (self._dict_to_tuple(cfg_dict), la, lb, lc, int(aligned))
        artifact = self._compiled.get(ck)
        if artifact is None:
            return ("COMPILE_ERR", None)
        hsaco_path, symbol = artifact
        grid_m = (M + bm - 1) // bm
        grid_n = (N + bn - 1) // bn
        block_size = cfg_dict['warps_m'] * cfg_dict['warps_n'] * 32
        return self._server.bench(
            hsaco_path, symbol, M, N, K, grid_m * grid_n, block_size, self.min_time_s
        )

    def _warmup(self, M, N, K, la, lb, lc, baseline, rounds=5):
        """Ramp GPU clocks on a valid, non-spilling config."""
        import numpy as np
        space = self._build_space(la, lb, lc)
        candidates = []
        if baseline is not None and self._check_constraints(baseline, la, lb, lc):
            candidates.append(self._tuple_to_dict(baseline))
        candidates.extend(space.sample(8, np.random.default_rng(self.random_seed + 999)))
        self._compile_batch(candidates[:4], M, N, la, lb, lc)
        for cfg in candidates[:4]:
            status, _ = self._bench_compiled(cfg, M, N, K, la, lb, lc)
            if status == "OK":
                print(f"  [warmup] {rounds} rounds at {M}x{N}x{K} to ramp GPU clocks...", flush=True)
                for _ in range(rounds - 1):
                    self._bench_compiled(cfg, M, N, K, la, lb, lc)
                return
        print("  [warmup] warning: no non-spilling warmup config found", flush=True)

    # ------------------------------------------------------------------
    # Core search loop (batched SALBO + parallel amdclang++ + persistent GB)
    # ------------------------------------------------------------------

    def tune_layout(self, M, N, K, layout_a, layout_b, layout_c,
                    max_evaluations=300, existing_baseline=None, seed_pool=None):
        t_start = time.time()
        layout_key = (layout_a, layout_b, layout_c)
        space = self._build_space(layout_a, layout_b, layout_c)

        fresh_init = min(max(24, max_evaluations // 8), max_evaluations)
        init_seeds = fresh_init
        opt = Optimizer(
            space,
            minimize=True,
            surrogate=RandomForestSurrogate(
                n_estimators=self.RF_TREES,
                min_samples_leaf=1,
                log_transform=True,
                n_jobs=self.n_jobs,
            ),
            feasibility=LaplaceFeasibility(
                n_estimators=self.RF_TREES,
                min_samples_leaf=1,
                prior=1.0,
                n_jobs=self.n_jobs,
            ),
            acquisition=ExpectedImprovement(xi=0.01),
            search=AutoSearch(exact_threshold=4000, pool_size=384),
            batch=BatchSelector(strategy="thompson"),
            n_init=init_seeds,
            seed=self.random_seed,
        )


        mode_s = "async" if self.async_compile else "phase-separated"
        print(f"\nTuning {M}x{N}x{K} layout A={layout_a} B={layout_b} C={layout_c}")
        print(f"  budget: {max_evaluations} evals | batch: {self.batch_size} ({mode_s}) | compile jobs: {self.jobs}")

        total_evals = 0
        timed_evals = 0
        failed_evals = 0
        scratch_count = 0
        init_spills = 0
        total_new_compiles = 0
        t_compile_s = 0.0
        t_gpu_s = 0.0
        best_config = None
        best_time = float('inf')
        observed_times = {}

        def eval_one_and_tell(cfg, warm_start=False):
            nonlocal total_evals, timed_evals, failed_evals, scratch_count
            nonlocal t_gpu_s, best_config, best_time
            cfg_tuple = self._dict_to_tuple(cfg)
            tg0 = time.perf_counter()
            status, val = self._bench_compiled(cfg, M, N, K, layout_a, layout_b, layout_c)
            t_gpu_s += time.perf_counter() - tg0
            if status == "SPILL":
                scratch_count += 1
                self._layout_infeasible[layout_key][cfg_tuple] = "register_spill"
                opt.tell([cfg], [Infeasible("register_spill")], warm_start=warm_start)
            elif status == "OK" and math.isfinite(val) and val > 0.0:
                total_evals += 1
                timed_evals += 1
                observed_times.setdefault(cfg_tuple, []).append(float(val))
                opt.tell([cfg], [val], warm_start=warm_start)
                if val < best_time:
                    best_time = val
                    best_config = cfg_tuple
                    print(f"  New best: {cfg_tuple} -> {val:.3f}ms "
                          f"(eval {total_evals}, spills {scratch_count})", flush=True)
            else:
                total_evals += 1
                failed_evals += 1
                reason = "compile_error" if status == "COMPILE_ERR" else "eval_failed"
                self._layout_infeasible[layout_key][cfg_tuple] = reason
                opt.tell([cfg], [Infeasible(reason)], warm_start=warm_start)

        # 1. Seed existing configs for this layout first (2-in-1: test known kernels before new ones).
        ordered_seeds = []
        seen_seed_keys = set()
        for raw in ([existing_baseline] if existing_baseline is not None else []) + list(seed_pool or []):
            if raw is None:
                continue
            d = self._tuple_to_dict(raw) if not isinstance(raw, dict) else raw
            t = self._dict_to_tuple(d)
            ck = canonical_key(d)
            if (
                ck not in seen_seed_keys
                and self._check_constraints(d, layout_a, layout_b, layout_c)
            ):
                seen_seed_keys.add(ck)
                ordered_seeds.append(d)

        if ordered_seeds:
            seed_batch = ordered_seeds[:max_evaluations]
            tc0 = time.perf_counter()
            total_new_compiles += self._compile_batch(seed_batch, M, N, layout_a, layout_b, layout_c)
            t_compile_s += time.perf_counter() - tc0
            for cfg in seed_batch:
                if total_evals >= max_evaluations:
                    break
                eval_one_and_tell(cfg, warm_start=True)

        init_seeds = total_evals + min(fresh_init, max(0, max_evaluations - total_evals))

        # 2. Main SALBO loop.
        #    Default (phase-separated): compile batch across all CPU cores, wait for compilers
        #    to finish so CPU is idle (critical on APUs / unified memory), then benchmark on GPU.
        #    Optional (--async-compile): streaming 1-by-1 overlap for discrete GPUs.
        if not self.async_compile:
            while total_evals < max_evaluations:
                if total_evals >= init_seeds and init_spills == 0:
                    init_spills = scratch_count
                step = min(self.batch_size, max_evaluations - total_evals)
                batch = opt.ask(step)
                if not batch:
                    break
                tc0 = time.perf_counter()
                total_new_compiles += self._compile_batch(batch, M, N, layout_a, layout_b, layout_c)
                t_compile_s += time.perf_counter() - tc0
                for cfg in batch:
                    if total_evals >= max_evaluations:
                        break
                    eval_one_and_tell(cfg)
        else:
            with ThreadPoolExecutor(max_workers=self.jobs) as compile_ex:
                in_flight = {}

                def submit_one():
                    proposed = opt.ask(1)
                    if not proposed:
                        return False
                    cfg = proposed[0]
                    bm, bn = self._block_dims(cfg)
                    aligned = (M % bm == 0 and N % bn == 0)
                    fut = compile_ex.submit(self._compile_one, cfg, layout_a, layout_b, layout_c, aligned)
                    in_flight[fut] = cfg
                    return True

                def refill():
                    target = min(self.batch_size, max(0, max_evaluations - total_evals))
                    while len(in_flight) < target:
                        if not submit_one():
                            break

                refill()
                while in_flight and total_evals < max_evaluations:
                    if total_evals >= init_seeds and init_spills == 0:
                        init_spills = scratch_count
                    tc0 = time.perf_counter()
                    done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                    t_compile_s += time.perf_counter() - tc0

                    for fut in done:
                        cfg = in_flight.pop(fut)
                        ck, artifact, was_built = fut.result()
                        self._compiled[ck] = artifact
                        if was_built:
                            total_new_compiles += 1
                        if total_evals < max_evaluations:
                            eval_one_and_tell(cfg)
                            refill()

                # Drain any remaining prefetched compiles into disk cache without throwing away work.
                for fut in list(in_flight.keys()):
                    ck, artifact, was_built = fut.result()
                    self._compiled[ck] = artifact
                    if was_built:
                        total_new_compiles += 1

        # 3. Zero-compile cross-sweep of already-compiled feasible kernels for this layout.
        infeas_set = set(self._layout_infeasible[layout_key].keys())
        cached_unseen = []
        for ck, artifact in list(self._compiled.items()):
            if artifact is None or len(ck) != 5:
                continue
            c_tuple, c_la, c_lb, c_lc, c_aligned = ck
            if (c_la, c_lb, c_lc) != layout_key:
                continue
            if c_tuple in observed_times or c_tuple in infeas_set:
                continue
            c_dict = self._tuple_to_dict(c_tuple)
            bm, bn = self._block_dims(c_dict)
            if int(M % bm == 0 and N % bn == 0) != c_aligned:
                continue
            if self._check_constraints(c_dict, layout_a, layout_b, layout_c):
                cached_unseen.append(c_dict)
        if cached_unseen:
            sweep_limit = 24
            if len(cached_unseen) > sweep_limit and len(opt.feasible_observations) >= opt.min_feasible_for_model:
                import numpy as np
                pred_mean, _, p_feas = opt.predict(cached_unseen)
                rank = np.asarray(pred_mean, dtype=np.float64).reshape(-1) / np.maximum(
                    np.asarray(p_feas, dtype=np.float64).reshape(-1), 1e-6
                )
                order = np.argsort(rank)[:sweep_limit]
                cached_unseen = [cached_unseen[int(i)] for i in order]
            for cfg in cached_unseen:
                eval_one_and_tell(cfg)

        elapsed = time.time() - t_start
        print(f"  SALBO done in {elapsed:.1f}s (compile={t_compile_s:.1f}s for {total_new_compiles} new, "
              f"GPU={t_gpu_s:.1f}s | evals={total_evals}: {timed_evals} timed, {failed_evals} failed; "
              f"spills={scratch_count}: {init_spills} init, {scratch_count - init_spills} model)")

        if best_config is None:
            print("  No valid configurations found!")
            return None

        d = self._tuple_to_dict(best_config)
        block_m, block_n = self._block_dims(d)
        lds = self._calc_lds(block_m, block_n, d['block_k'], layout_a, layout_b)
        mem = (1 if d['single_buffer'] else 2) * lds * 4
        print(f"\n  Best: {best_config} -> {best_time:.3f}ms")
        print(f"  Tile: block_m={block_m}, block_n={block_n}, block_k={d['block_k']}")
        print(f"  Memory: {mem}/{self.max_shared_memory} bytes")
        print(f"  Evals: {total_evals} unique, {scratch_count} scratch")

        return {
            'config': d,
            'raw_config': best_config,
            'time_ms': float(best_time),
            'evaluations': total_evals,
            'scratch_evals': scratch_count,
            'elapsed_s': elapsed,
            'memory_used_bytes': mem,
            'space_coverage_percent': 0.0,
        }

    def tune_all(self, sizes=None, layouts=None, max_evaluations=300,
                 existing_configs=None, overwrite=False, on_cell_done=None,
                 skip_existing=None):
        if sizes is None:
            sizes = [(1024, 1024, 1024), (2048, 2048, 2048),
                     (4096, 4096, 4096), (8192, 8192, 8192)]
        if layouts is None:
            layouts = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
                       (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]

        existing_by_layout = defaultdict(list)
        if not overwrite and existing_configs:
            for ld in existing_configs.values():
                for lk, cfg in ld.items():
                    if cfg not in existing_by_layout[lk]:
                        existing_by_layout[lk].append(cfg)

        results = {}
        try:
            for M, N, K in sizes:
                sk = f"{M}x{N}x{K}"
                results[sk] = {}
                for la, lb, lc in layouts:
                    lk = f"{la}_{lb}_{lc}"
                    if skip_existing and lk in skip_existing.get(sk, {}):
                        print(f"\nSkipping {sk} layout {lk} (already present, --resume)", flush=True)
                        continue
                    baseline = None if overwrite else (existing_configs or {}).get(sk, {}).get(lk)
                    self._warmup(M, N, K, la, lb, lc, baseline)

                    result = self.tune_layout(
                        M, N, K, la, lb, lc,
                        max_evaluations=max_evaluations,
                        existing_baseline=baseline,
                        seed_pool=None if overwrite else existing_by_layout.get(lk),
                    )
                    if result:
                        results[sk][lk] = {
                            "M": M, "N": N, "K": K,
                            "layout": {
                                "A": "row_major" if la == 0 else "col_major",
                                "B": "row_major" if lb == 0 else "col_major",
                                "C": "row_major" if lc == 0 else "col_major",
                            },
                            "config": result['config'],
                            "avg_time_ms": result['time_ms'],
                            "evaluations": result['evaluations'],
                            "memory_used_bytes": result['memory_used_bytes'],
                            "space_coverage_percent": result['space_coverage_percent'],
                        }
                        if on_cell_done is not None:
                            on_cell_done(results)
        finally:
            self.close()
        return results


# ======================================================================
# I/O helpers
# ======================================================================

def resolve_input_path(input_arg, gpu_arch):
    p = Path(input_arg)
    if p.is_dir():
        cand = p / f"gemm_config_{gpu_arch}.json"
        if cand.exists():
            return str(cand)
        matches = sorted(p.glob("gemm_config_*.json"))
        if len(matches) == 1:
            return str(matches[0])
        print(f"Warning: no gemm_config_{gpu_arch}.json found in '{input_arg}'.")
        return None
    return str(p)


def load_existing_json(path):
    if not path or not Path(path).exists():
        if path:
            print(f"Warning: '{path}' not found.")
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        out = {}
        for e in data.get('configurations', []):
            sk = f"{e['range']['M']}x{e['range']['N']}x{e['range']['K']}"
            l = e['layout']
            lk = (f"{'0' if l['A']=='row_major' else '1'}_"
                  f"{'0' if l['B']=='row_major' else '1'}_"
                  f"{'0' if l['C']=='row_major' else '1'}")
            c = e['config']
            out.setdefault(sk, {})[lk] = tuple(
                c.get(p, 8 if p == 'swizzle' else 0) for p in PARAM_ORDER)
        print(f"Loaded {len(data.get('configurations', []))} configs from '{path}'")
        return out
    except Exception as e:
        print(f"Error loading '{path}': {e}")
        return None


def merge_results(existing, new):
    if existing is None:
        return new
    merged = {}
    for sk, ld in existing.items():
        merged[sk] = {}
        for lk, bl in ld.items():
            M, N, K = map(int, sk.split('x'))
            la, lb, lc = map(int, lk.split('_'))
            merged[sk][lk] = {
                "M": M, "N": N, "K": K,
                "layout": {
                    "A": "row_major" if la == 0 else "col_major",
                    "B": "row_major" if lb == 0 else "col_major",
                    "C": "row_major" if lc == 0 else "col_major",
                },
                "config": {p: int(bl[i]) for i, p in enumerate(PARAM_ORDER)},
                "avg_time_ms": None, "evaluations": 0,
                "memory_used_bytes": None, "space_coverage_percent": 0,
            }
    for sk, ld in new.items():
        merged.setdefault(sk, {}).update(ld)
    return merged


def write_output_json(path, merged):
    configs = []
    for sr in merged.values():
        for r in sr.values():
            configs.append({
                "range": {"M": r["M"], "N": r["N"], "K": r["K"]},
                "layout": r["layout"], "config": r["config"],
            })
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump({"configurations": configs}, f, indent=4)
    os.replace(tmp, path)


def parse_matrix_sizes(ss):
    sizes = []
    for s in ss:
        parts = s.split(',')
        if len(parts) != 3:
            print(f"Error: expected M,N,K, got '{s}'")
            sys.exit(1)
        sizes.append(tuple(map(int, parts)))
    return sizes


def parse_layouts(ss):
    lm = {'row_major': 0, 'col_major': 1, 'r': 0, 'c': 1}
    layouts = []
    for s in ss:
        parts = s.split(',')
        if len(parts) != 3:
            print(f"Error: expected A,B,C, got '{s}'")
            sys.exit(1)
        layouts.append(tuple(lm[p.strip().lower()] for p in parts))
    return layouts


def main():
    p = argparse.ArgumentParser(description='SGEMM kernel tuner (SALBO + amdclang++ + Google Benchmark)')
    p.add_argument('--input', '-i', help='Input JSON file or directory with existing configs')
    p.add_argument('--sizes', nargs='*', help='Matrix sizes as M,N,K')
    p.add_argument('--layouts', nargs='*', help='Layouts as A,B,C')
    p.add_argument('--budget', type=int, default=400, help='Eval budget per layout (default: 400)')
    p.add_argument('--batch-size', type=int, default=8, help='SALBO batch size for parallel compiles (default: 8)')
    p.add_argument('--min-time', type=float, default=0.15, help='Google Benchmark MinTime in seconds (default: 0.15)')
    p.add_argument('--async-compile', action='store_true',
                   help='Overlap CPU compiles with GPU timing (discrete GPUs only; avoid on APUs)')
    p.add_argument('--jobs', type=int, default=None, help='Parallel amdclang++ jobs (default: min(cpus, 16))')
    p.add_argument('--compiler', default=None, help='Path to amdclang++ (default: <ROCM>/bin/amdclang++)')
    p.add_argument('--cache-dir', default=None, help='Disk cache dir for compiled .hsaco objects')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--gpu-arch', default='gfx1100')
    p.add_argument('--max-memory', type=int, default=65536)
    p.add_argument('--output', default=None, help='Output JSON path (default: gemm_config_<arch>.json)')
    p.add_argument('--overwrite', action='store_true', help='Ignore input configs as baselines')
    p.add_argument('--resume', action='store_true', help='Skip (size, layout) cells already in output JSON')
    p.add_argument('--tuner', default='./rocm_sgemm/tuner', help='Path to tuner binary')
    p.add_argument('--n-jobs', type=int, default=1, help='RF worker threads (default: 1, avoids contending with amdclang++)')
    args = p.parse_args()

    if args.output is None:
        args.output = f'gemm_config_{args.gpu_arch}.json'

    input_path = resolve_input_path(args.input, args.gpu_arch) if args.input else None
    existing = load_existing_json(input_path) if input_path else None
    resumed = load_existing_json(args.output) if (args.resume and Path(args.output).exists()) else None
    base_for_merge = existing
    if resumed:
        base_for_merge = dict(existing or {})
        for sk, ld in resumed.items():
            base_for_merge.setdefault(sk, {}).update(ld)

    sizes = parse_matrix_sizes(args.sizes) if args.sizes else [
        (1024, 1024, 1024), (2048, 2048, 2048), (4096, 4096, 4096), (8192, 8192, 8192)]
    layouts = parse_layouts(args.layouts) if args.layouts else [
        (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
        (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]

    print("SGEMM Tuner (SALBO + parallel amdclang++ + persistent Google Benchmark)")
    print(f"  Seed: {args.seed}  GPU: {args.gpu_arch}  Budget: {args.budget}  Batch: {args.batch_size}")
    print(f"  Sizes: {len(sizes)}  Layouts: {len(layouts)}  Resume: {args.resume}")

    tuner = SGEMMTuner(
        args.max_memory, args.gpu_arch, args.seed, args.tuner,
        compiler=args.compiler, jobs=args.jobs, batch_size=args.batch_size,
        min_time_s=args.min_time, async_compile=args.async_compile,
        cache_dir=args.cache_dir, n_jobs=args.n_jobs,
    )

    def checkpoint(partial_results):
        write_output_json(args.output, merge_results(base_for_merge, partial_results))

    results = tuner.tune_all(
        sizes, layouts, args.budget, existing, args.overwrite,
        on_cell_done=checkpoint, skip_existing=resumed,
    )
    merged = merge_results(base_for_merge, results)
    write_output_json(args.output, merged)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
