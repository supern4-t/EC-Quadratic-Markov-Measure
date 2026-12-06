# Spec Delta: Full RGB Spectrum, CUDA EC-QMMF, and Benchmark Runner

Status: proposed  
Base spec: [spec/SPEC-optimizer-framework.md](SPEC-optimizer-framework.md)

---

## Objective

Extend the shipped V1 framework (`LaplaceEquations` + CPU `ECQuadraticMarkov`) with three capabilities required for full experimental evaluation:

1. **Full RGB Spectrum (`ECQuadraticMarkov`)** — Load, optimize, and output 3-channel color images (`CV_32FC3`, BGR/RGB) instead of grayscale-only (`CV_32FC1`).
2. **CUDA Support for `ECQuadraticMarkov`** — Implement GPU kernels for both `JacobiCuda` and `GaussSeidelRBCuda` operating on `ECQuadraticMarkov` (full RGB + $\lambda$ + neighborhood).
3. **Powershell Benchmark & Experiment Runner** — Emulate the attached `imgrestore` sweep script (`scripts/run_experiments.py`) to run parameter sweeps and CPU/OpenMP/CUDA scaling matrices, with ISO-8601 timestamped logging and CSV timing output.

---

## Assumptions

1. **Per-channel independence in RGB** — Each color channel ($B, G, R$) is smoothed independently using the same $\lambda$ and neighborhood $N_{\vec{x}}$ (no cross-channel coupling).
2. **Channel-agnostic `Problem::eval`** — `Problem::eval(int x, int y, int c = 0)` defaults to channel `0` so `LaplaceEquations` (1-channel) remains unchanged, while `ECQuadraticMarkov` evaluates any channel `c in {0, 1, 2}`.
3. **CUDA stencil dispatch via `ProblemType`** — Instead of duplicating entire optimizer classes, `GaussSeidelRBCuda` and `JacobiCuda` inspect `problem.type()` (or `dynamic_cast<ECQuadraticMarkov*>`) and call dedicated `EC_GSRB_GPU(...)` / `EC_Jacobi_GPU(...)` launchers alongside the existing `Laplace_*_GPU(...)` launchers.
4. **4-vecindad vs. 8-vecindad on Red-Black** — 2-phase Red-Black (`(x + y) % 2`) is race-free only for 4-vecindad ($\rho = 1$). Using 8-vecindad ($\rho = \sqrt{2}$) with `gauss-seidel-omp` or `gauss-seidel-rb-cuda` introduces same-parity diagonal neighbor dependencies; the spec documents this tradeoff explicitly (see Tradeoffs below).
5. **Non-interactive CLI mode coexists with interactive `promptUser()`** — Passing `--input <path>` runs non-interactively (required by the benchmark script); omitting `--input` preserves the existing `promptUser()` stdin flow.

---

## Current Behavior

- `ECQuadraticMarkov` loads images with `cv::IMREAD_GRAYSCALE` (`CV_32FC1`, 1 channel) and writes grayscale `denoised_output.png`.
- `GaussSeidelRBCuda` and `JacobiCuda` ignore `Problem` internals and unconditionally invoke `Laplace_GSRB_GPU` / `Laplace_Jacobi_GPU`.
- `main.cpp` always calls `problem->promptUser()` (interactive stdin), has no `--list-capabilities`, `--threads`, `--cuda-block-x/y`, `--csv`, `--log`, or `--stop-when-converged` flags, and only prints elapsed seconds to stdout.
- `spec/smoke_test.ps1` runs basic pass/fail checks; no parameter-sweep or scaling benchmark script exists.

---

## New Behavior

### 1. Full RGB Spectrum (`ECQuadraticMarkov`)

- `ECQuadraticMarkov::promptUser()` and CLI `--input <path>` load images using `cv::imread(path, cv::IMREAD_COLOR)` (falling back to `IMREAD_UNCHANGED` / converting 1-channel to 3-channel if needed, or supporting `channels() == 1 || channels() == 3` uniformly via `grid.channels()`).
- Working matrices `noisy_image_` ($g$) and `denoised_image_` ($f$) are `CV_32FC3` (3 interleaved float channels).
- `Problem` adds:
  - `virtual ProblemType type() const = 0;`
  - `virtual int channels() const { return 1; }`
  - `virtual double eval(int x, int y, int c) = 0;` (with `eval(int x, int y)` calling `eval(x, y, 0)` or replaced uniformly).
- All 4 CPU optimizers (`GaussSeidelSeq`, `JacobiSeq`, `GaussSeidelRBOMP`, `JacobiOMP`) iterate `for (int c = 0; c < C; ++c)` per pixel `(i, j)` and compute MSE across all `W * H * C` elements.
- `ECQuadraticMarkov::displayResult()` and `--output <path>` save and display full-color `CV_8UC3` images.

### 2. CUDA Kernels for `ECQuadraticMarkov`

- Add `EC_GSRB_GPU(...)` in `gauss_seidel_rb_kernel.cu` (and `.h`) and `EC_Jacobi_GPU(...)` in `jacobi_kernel.cu` (and `.h`), taking:
  - `float* f_data` (working grid `denoised_image_.data`), `const float* g_data` (`noisy_image_.data`)
  - `float lambda`, `int neighborhood` (`4` or `8`), `int channels` (`1` or `3`)
  - `int maxIter`, `float tol`, `bool stopWhenConverged`
  - `int imageW`, `int imageH`, `int blockX`, `int blockY`
- Device kernels compute:
  $$f^{(k+1)}(x, y, c) = \frac{g(x, y, c) + \lambda \sum_{(nx, ny) \in N_{(x,y)}} f^{(k)}(ny, nx, c)}{1 + \lambda |N_{(x,y)}|}$$
- `GaussSeidelRBCuda::run()` and `JacobiCuda::run()` check `problem.type()`:
  - `ProblemType::LaplaceEquations` → existing `Laplace_GSRB_GPU` / `Laplace_Jacobi_GPU` (unchanged).
  - `ProblemType::ECQuadraticMarkov` → `EC_GSRB_GPU` / `EC_Jacobi_GPU`.
- `SolverConfig` gains:
  - `int threads = 0;` (0 = OpenMP default)
  - `int cudaBlockX = 32;`
  - `int cudaBlockY = 32;`
  - `bool stopWhenConverged = true;`

### 3. CLI Extensions, Timestamp Logging & CSV Output (`main.cpp`)

New flags on `EC Quadratic Markov Measure.exe`:
- `--list-capabilities` — prints `OpenMP: yes/no`, `CUDA: yes/no`, `CUDA max threads/block: <N>` (queried via `cudaGetDeviceProperties`) and exits `0`.
- `--input <path>` & `--output <path>` — non-interactive input/output image paths (skips `promptUser()` when `--input` is provided).
- `--lambda <val>` & `--neighborhood <4|8>` — parameters for `ec-quadratic-markov` in non-interactive mode (defaults: `1.0`, `4`).
- `--threads <N>` — sets OpenMP thread count for OMP optimizers.
- `--cuda-block-x <N>` & `--cuda-block-y <N>` — sets 2D CUDA block dimensions.
- `--stop-when-converged` / `--fixed-iterations` — controls whether the loop stops early on `mse <= tol` or runs all `maxIter` iterations for fair runtime benchmarking.
- `--csv <path>`, `--overwrite-csv`, `--run-id <id>`, `--experiment-id <id>`, `--repeat-index <N>` — appends a CSV row with: `timestamp_utc,run_id,experiment_id,repeat,problem,optimizer,threads,block_x,block_y,lambda,neighborhood,max_iter,tol,stop_when_converged,iterations_run,final_mse,elapsed_ms,image_w,image_h,channels,input_path,output_path`.
- `--log <path>` — appends ISO-8601 UTC timestamped log lines (`YYYY-MM-DDTHH:MM:SSZ [SOLVER] ...`).

### 4. Powershell Benchmark Script (`scripts/run_experiments.ps1`)

Emulates the attached reference Powershell script:
- Discovers `EC Quadratic Markov Measure.exe` in `x64/Release/` or `x64/Debug/` (or `--executable`).
- Queries `--list-capabilities` to detect OpenMP and CUDA max threads/block.
- Builds the smart parameter sweep (`--lambdas`, `--epsilons`, `--iterations`) and backend scaling matrix (`cpu` 1-thread, `openmp` powers-of-2 up to logical cores, `cuda` block sizes).
- Maps algorithms (`jacobi`, `gauss-seidel`, `red-black`) to our `--optimizer` strategies (`jacobi-seq`/`jacobi-omp`/`jacobi-cuda`, `gauss-seidel-seq`, `gauss-seidel-omp`/`gauss-seidel-rb-cuda`).
- Writes timestamped `[RUNNER]` entries to `experiments.log`, collects `timings.csv`, and organizes output images under `images/.imgrestore_runs/<run_id>/`.

---

## Tradeoffs & Missing Features (vs. Attached Reference Script)

| Aspect | Attached Reference Script (`imgrestore`) | Our Implementation (`EC Quadratic Markov Measure`) |
|---|---|---|
| **Executable & CLI model** | Single-purpose `imgrestore` binary (`--algorithm`, `--execution`) | Multi-problem `EC Quadratic Markov Measure.exe` (`--problem`, `--optimizer`); script maps `(algorithm, backend)` → `--optimizer` |
| **Build path discovery** | Looks in `build/imgrestore` | Looks in `x64/Release/EC Quadratic Markov Measure.exe` and `x64/Debug/...` (plus `--executable`) |
| **8-vecindad + Red-Black** | Not distinguished in CLI | 2-phase RB (`(x+y)%2`) is race-free only for 4-vecindad; 8-vecindad has same-parity diagonal neighbors (script defaults to 4-vecindad; 8-vecindad is safe on Jacobi & sequential GS) |
| **Fixed iterations vs. convergence** | `--stop-when-converged` toggles early exit | Currently always early-stops on `mse <= tol`; we will add `--stop-when-converged` / fixed-iteration mode to match |
| **Timestamped CSV & Log** | Binary writes `--csv` and `--log` directly | Currently only `printf`s seconds to stdout; we will add ISO-8601 UTC timestamps, `--csv`, and `--log` |
| **Laplace problem** | Not present | Preserved via `--problem laplace` as legacy code, no novel features backported (although it's fine if we implement generic features that become available) ; Powershell benchmark targets `--problem ec-quadratic-markov` |

---

## Success Criteria

1. `ECQuadraticMarkov` loads and saves full 3-channel RGB (`CV_32FC3` / `CV_8UC3`) images across all 6 optimizers (`gauss-seidel-seq`, `jacobi-seq`, `gauss-seidel-omp`, `jacobi-omp`, `gauss-seidel-rb-cuda`, `jacobi-cuda`).
2. `LaplaceEquations` continues to pass all existing checks without regression.
3. `--list-capabilities` reports accurate OpenMP and CUDA device info and exits `0`.
4. Non-interactive CLI (`--input`, `--output`, `--lambda`, `--neighborhood`, `--threads`, `--cuda-block-x/y`, `--csv`, `--log`) writes valid ISO-8601 UTC timestamps and runtime metrics to CSV and log files.
5. `./scripts/run_experiments.ps1 --dry-run` plans the full experiment matrix without errors; a full run on test images produces `timings.csv`, `experiments.log`, and denoised RGB output images.

---

## Boundaries

- Inherit all boundaries from [spec/SPEC-optimizer-framework.md](SPEC-optimizer-framework.md).
- Keep existing `Laplace_GSRB_GPU` and `Laplace_Jacobi_GPU` device kernels untouched; add new `EC_*` kernels alongside them.

---

## Open Questions

1. **RGB channel handling in `displayResult()` / `--output`**: Should `--output <path>` still save the image even when `--no-display` is passed? **Yes** — `--no-display` should only skip `cv::imshow` / `cv::waitKey(0)`, while always writing `--output` when provided.
2. **8-vecindad with Red-Black (`gauss-seidel-omp`, `gauss-seidel-rb-cuda`)**: Should we allow it with a warning, or reject it with a clear error? Reject.
