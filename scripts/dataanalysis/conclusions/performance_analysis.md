# EC-QMMF Parallel Performance & Quality Analysis

Analysis of `images/.ecqmmf_runs/timings.csv` (1,170 runs, 0 missing values, all `1024×1024×3` RGB images, `neighborhood=4`).

## 1. Why Run Counts Differ Across Optimizers (Experiment Design)

Every `experiment_id` is evaluated once across all **30 test images** (`repeat=0`), so total rows per optimizer equal `unique_experiments × 30`:

| Optimizer | Experiments | Total Runs | What Varies Across Experiments |
| :--- | :---: | :---: | :--- |
| `gauss-seidel-rb-cuda` | 10 | 300 | 3 block sizes (`8x8`, `16x16`, `32x8`) + `lambda` (`0.5, 1, 2`) + `max_iter` (`20, 40, 80`) + 3 `tol` early-stop runs (`conv=1`) |
| `jacobi-cuda` | 10 | 300 | Same 10-experiment matrix as `gauss-seidel-rb-cuda` |
| `gauss-seidel-seq` | 8 | 240 | CPU sequential baseline for `lambda`, `max_iter`, and early-stop sweeps (no block-size sweep) |
| `gauss-seidel-omp` | 5 | 150 | Thread-scaling sweep only: `threads ∈ {1, 2, 4, 8, 16}` at `lambda=1.0, max_iter=40, conv=0` |
| `jacobi-omp` | 5 | 150 | Same 5-thread scaling sweep as `gauss-seidel-omp` |
| `jacobi-seq` | 1 | 30 | Single baseline (`lambda=1.0, max_iter=40, conv=0`) used as the sequential reference for `jacobi-omp` and `jacobi-cuda` |

---

## 2. Multithreading & Thread Sweetspot (`OpenMP`, `lambda=1.0, max_iter=40, conv=0`)

- **Sequential baselines:** `gauss-seidel-seq` = `1001.18 ms`, `jacobi-seq` = `1004.38 ms`.
- **Single-thread OpenMP overhead:** At `t=1`, `gauss-seidel-omp` (`1078.36 ms`, `0.93×`) and `jacobi-omp` (`1066.25 ms`, `0.94×`) are `~6–8%` slower than sequential due to OpenMP runtime/barrier overhead and Red-Black two-pass indexing.
- **Scaling & Sweetspot (`8 threads`):**
  - `t=2`: `1.83×` (GS) / `1.85×` (Jacobi) — `92–93%` efficiency.
  - `t=4`: `3.39×` (GS) / `3.54×` (Jacobi) — `85–89%` efficiency.
  - **`t=8` (Sweetspot):** `5.63×` (`177.80 ms`, `70.4%` efficiency) for GS and `5.66×` (`177.52 ms`, `70.7%` efficiency) for Jacobi.
  - `t=16`: `5.96×` (`167.98 ms`, `37.2%` efficiency) for GS, while Jacobi actually **regresses** slightly to `5.62×` (`178.62 ms`, `35.1%` efficiency).
- **Why it plateaus:** 2D 4-neighbor stencil updates have low arithmetic intensity (few FLOPs per byte loaded/stored). Beyond 8 threads, shared L3 cache / DRAM bandwidth saturates and hyperthreading/SMT contention outweighs extra cores. Thus, **8 threads** is the clear efficiency-performance sweetspot.

---

## 3. CUDA GPU Performance & Fixed-Overhead Amortization

- **Baseline (`max_iter=40, conv=0`):** CUDA reaches `130.99 ms` (`jacobi-cuda`, `8x8`) and `134.63 ms` (`gauss-seidel-rb-cuda`, `16x16`) — a **7.28×–7.67×** speedup over sequential CPU and **1.22×–1.36×** over 8-thread OpenMP.
- **Block size sensitivity (`<3%`):** `8x8` (`130.99 ms`) and `32x8` (`131.36 ms`) slightly beat `16x16` (`134.22 ms`) on Jacobi, whereas `16x16` (`134.63 ms`) edges out `8x8` (`137.50 ms`) on Red-Black GS.
- **Fixed overhead vs. iteration cost:** Comparing `max_iter=20 / 40 / 80` and early-stop runs shows CUDA has a **`~95–100 ms` fixed floor** (CUDA context/memory allocation, host–device transfers, PNG I/O), whereas sequential CPU scales linearly at `~25 ms/iter`. CUDA's advantage grows with iteration count (`~12.7×` over CPU seq at `max_iter=80`), while for very few iterations (`5–10` iters) the fixed GPU overhead dominates total runtime (`~107–111 ms`).

---

## 4. Early Convergence, Algorithm Choice, & Result Quality

- **Convergence happens far earlier than `max_iter`:** With `max_iter=80` and `stop_when_converged=1`:
  - At `tol=0.01`: finishes in **5.63 iters** (Red-Black GS CUDA), **5.93** (GS Seq), **8.93** (Jacobi CUDA).
  - At `tol=0.001`: finishes in **7.57 iters** (RB-GS CUDA), **8.10** (GS Seq), **13.03** (Jacobi CUDA).
  - At `tol=0.0001`: finishes in **9.63 iters** (RB-GS CUDA, range 8–11), **10.43** (GS Seq, range 8–12), **17.27** (Jacobi CUDA, range 14–21).
- **Algorithm correlation:** Across all 30 images and all tolerances, **Gauss-Seidel converges in 37%–44% fewer iterations than Jacobi** because in-place / Red-Black updates propagate information twice as fast per sweep.
- **Quality (`final_mse`) vs. iteration budget:** Running `max_iter=40` (`final_mse ≈ 1e-10` for Jacobi, `1e-15` for GS) or `max_iter=80` (`1e-11` / `1e-15`) overshoots practical convergence by `4×–8×`. Enabling `stop_when_converged=1` at `tol=0.0001` cuts `gauss-seidel-seq` runtime by **7.5×** (`2010.51 ms` → `267.57 ms`) while keeping `final_mse ≈ 6.05e-5`.
- **Regularization (`lambda`):** Increasing `lambda` (`0.5 → 1.0 → 2.0` at `max_iter=40`) monotonically lowers `final_mse` (stronger data-fidelity anchoring / faster contraction).

---

## 5. Cross-Implementation Consistency (Same Image, Same Algorithm)

Comparing `final_mse` per image at `lambda=1.0, max_iter=40, conv=0`:

- **Jacobi (`jacobi-seq` vs. `jacobi-omp` vs. `jacobi-cuda`):**
  - `jacobi-seq` and `jacobi-omp (t=1)` are **bit-for-bit identical** (`max_abs_diff = 0.0`).
  - `jacobi-omp (t=2..16)` differ from `jacobi-seq` by at most `3.61e-11` (floating-point parallel reduction order).
  - `jacobi-cuda` (`8x8`, `16x16`, `32x8`) are **identical to each other** across all block sizes and differ from `jacobi-seq` by at most `1.41e-10` (GPU FMA / reduction order).
- **Red-Black Gauss-Seidel (`gauss-seidel-omp` vs. `gauss-seidel-rb-cuda`):**
  - `gauss-seidel-omp (t=1..16)` agree within `4.70e-20`, and `gauss-seidel-rb-cuda` agrees with `gauss-seidel-omp` within `6.23e-15` (pure IEEE-754 precision floor at `final_mse ~ 1e-15`).
- **Lexicographical vs. Red-Black Gauss-Seidel:**
  - At `max_iter=40`, both reach machine-epsilon residual (`max_abs_diff = 1.01e-14`), but under early stopping (`tol=0.0001`), Red-Black ordering converges slightly faster on average (`9.63` vs. `10.43` iterations).

---

## Output Directory Structure

- **Code:** `scripts/dataanalysis/dataanalysis/analyze_timings.py`
- **CSVs:** `experiment_design_breakdown.csv`, `summary_by_experiment.csv`, `openmp_scaling.csv`, `cuda_comparison.csv`, `convergence_tradeoffs.csv`, `per_image_convergence_iters.csv`, `implementation_consistency.csv`
- **Charts:** `01_backend_comparison.png`, `02_openmp_scaling.png`, `03_cuda_block_sizes.png`, `04_convergence_tradeoffs.png`, `05_iter_and_lambda_scaling.png`, `06_consistency_and_quality.png`
