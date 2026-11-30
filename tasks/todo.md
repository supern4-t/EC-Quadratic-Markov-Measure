# Task List: Optimizer Framework Refactor — V1

Source plan: [tasks/plan.md](plan.md)
Source spec: [spec/SPEC-optimizer-framework.md](../spec/SPEC-optimizer-framework.md)

---

## Phase 1: Foundation

### Task 1: Shared types and registry template

**Description:** Create the `shared/` directory with `types.h` (enums
`OptimizationStrategy`, `ProblemType`, struct `SolverConfig`, and string
↔ enum mapping functions) and `registry.h` (templated
`Registry<Key, Base>` Meyers singleton with factory-function map).

**Acceptance criteria:**
- [ ] `OptimizationStrategy` enum has all 6 values
- [ ] `ProblemType` enum has `LaplaceEquations` and `ECQuadraticMarkov`
- [ ] `SolverConfig` has `maxIter`, `tol`, `imageW`, `imageH` with defaults
- [ ] String-to-enum and enum-to-string helpers exist for both enums
- [ ] `Registry<K,V>` supports `registerFactory(key, fn)`, `create(key)`,
      and `keys()` for `--help` listing
- [ ] All headers compile independently (include-what-you-use)

**Verification:**
- [ ] Build succeeds with a temporary `main.cpp` that `#include`s both headers

**Dependencies:** None

**Files likely touched:**
- `EC Quadratic Markov Measure/shared/types.h`
- `EC Quadratic Markov Measure/shared/registry.h`

**Estimated scope:** Small (2 files)

---

### Task 2: Abstract interfaces (Problem + Optimizer)

**Description:** Create `problem/Problem.h`, `problem/ProblemRegistry.h`,
`optimizer/Optimizer.h`, and `optimizer/OptimizerRegistry.h`. The registries
are `typedef` / `using` aliases over `Registry<ProblemType, Problem>` and
`Registry<OptimizationStrategy, Optimizer>`.

**Acceptance criteria:**
- [ ] `Problem` has pure-virtual `eval(int,int)`, `getGrid()`,
      `applyBoundaryConditions()`, `promptUser()`, `displayResult()`,
      virtual destructor
- [ ] `Optimizer` has pure-virtual `run(cv::Mat&, Problem&, SolverConfig)`,
      virtual destructor
- [ ] `ProblemRegistry` and `OptimizerRegistry` are
      `Registry<ProblemType, Problem>` and
      `Registry<OptimizationStrategy, Optimizer>` respectively
- [ ] All headers compile independently

**Verification:**
- [ ] Build succeeds after adding `#include` in temporary `main.cpp`

**Dependencies:** Task 1

**Files likely touched:**
- `EC Quadratic Markov Measure/problem/Problem.h`
- `EC Quadratic Markov Measure/problem/ProblemRegistry.h`
- `EC Quadratic Markov Measure/optimizer/Optimizer.h`
- `EC Quadratic Markov Measure/optimizer/OptimizerRegistry.h`

**Estimated scope:** Small (4 header-only files)

---

### Task 3: New `main.cpp` stub + vcxproj update

**Description:** Create `main.cpp` with CLI arg parsing (`--problem`,
`--optimizer`, `--max-iter`, `--tol`, `--help`), registry lookups, and
the `promptUser() → applyBoundaryConditions() → run() → displayResult()`
pipeline. Update the `.vcxproj` to: exclude all 4 legacy `.cpp` files from
build, add new source files, add `/openmp` flag, add `shared/`, `problem/`,
`optimizer/` to additional include directories. Handle the CUDA kernel
duplicate-symbol issue by wrapping the shared functions (`iDivUp`,
`mse_kernel`, `actualizar_kernel`) in anonymous namespaces or `static`
linkage within each `.cu` file.

**Acceptance criteria:**
- [ ] `main.cpp` parses `--problem`, `--optimizer`, `--max-iter`, `--tol`,
      `--help` from `argv`
- [ ] `--help` lists all registered strategies and problems (via `keys()`)
- [ ] Unknown `--problem` or `--optimizer` prints error and exits code 1
- [ ] Legacy files are excluded from build (but not deleted)
- [ ] `/openmp` flag added to both Debug and Release ClCompile sections
- [ ] Additional include directories updated for the new subdirectories
- [ ] Both `.cu` files compile without duplicate-symbol linker errors
- [ ] Project builds (even though no concrete classes register yet — the
      registry is simply empty, and `--help` shows empty lists)

**Verification:**
- [ ] `msbuild` Debug succeeds with zero errors
- [ ] Running the exe with `--help` exits 0 and prints usage

**Dependencies:** Task 2

**Files likely touched:**
- `EC Quadratic Markov Measure/main.cpp` (new)
- `EC Quadratic Markov Measure/EC Quadratic Markov Measure.vcxproj`
- `EC Quadratic Markov Measure/gauss_seidel_rb_kernel.cu` (static linkage fix)
- `EC Quadratic Markov Measure/jacobi_kernel.cu` (static linkage fix)

**Estimated scope:** Medium (4 files)

---

## Checkpoint: Foundation
- [ ] Project compiles Debug and Release with zero errors
- [ ] `--help` runs and exits 0
- [ ] Legacy files excluded from build, still in repo
- [ ] `/openmp` flag is set in vcxproj

---

## Phase 2: Problem Layer

### Task 4: LaplaceEquations implementation

**Description:** Create `problem/laplace/LaplaceEquations.h` and
`LaplaceEquations.cpp`. Extract `condicionesIniciales()` logic and the
`clampSpan` / `computeHorizontalSpan` / `computeVerticalSpan` helpers
from the legacy files into this class. Implement `eval(x,y)` as the
4-neighbour average stencil reading from the internal `heatmap` mat.
Implement `promptUser()` with the existing interactive 9-value stdin
prompt. Implement `displayResult()` with the existing OpenCV normalize →
colormap → imshow flow. Register in `ProblemRegistry` via a file-scope
static initializer.

**Acceptance criteria:**
- [ ] `LaplaceEquations` constructs a `CV_32FC1` mat of configurable size
- [ ] `promptUser()` reads 9 values from stdin (identical UX to legacy)
- [ ] `applyBoundaryConditions()` sets edge temperatures per the parsed params
- [ ] `eval(x,y)` returns `(grid[y-1][x] + grid[y][x-1] + grid[y+1][x] + grid[y][x+1]) / 4.0`
- [ ] `displayResult()` shows greyscale + COLORMAP_HOT windows, waits for key
- [ ] Class self-registers in `ProblemRegistry` at static init
- [ ] `--problem laplace` succeeds at registry lookup

**Verification:**
- [ ] Build succeeds
- [ ] `solver.exe --problem laplace --help` lists `laplace` as available

**Dependencies:** Task 3

**Files likely touched:**
- `EC Quadratic Markov Measure/problem/laplace/LaplaceEquations.h`
- `EC Quadratic Markov Measure/problem/laplace/LaplaceEquations.cpp`
- `EC Quadratic Markov Measure/EC Quadratic Markov Measure.vcxproj` (add files)

**Estimated scope:** Medium (2 new files + vcxproj)

---

### Task 5: ECQuadraticMarkov stub

**Description:** Create `problem/ec_quadratic/ECQuadraticMarkov.h` and
`.cpp` with stub implementations. `eval()` throws `std::runtime_error("ECQuadraticMarkov not implemented")`. `promptUser()` prints a message and
exits. Register in `ProblemRegistry`.

**Acceptance criteria:**
- [ ] Class compiles and self-registers
- [ ] `--problem ec-quadratic-markov --optimizer <any>` exits with
      "not implemented" error message and exit code 1
- [ ] The error is caught in `main.cpp` and printed cleanly (no stack trace)

**Verification:**
- [ ] Build succeeds
- [ ] Running with `--problem ec-quadratic-markov` prints error, exits 1

**Dependencies:** Task 3

**Files likely touched:**
- `EC Quadratic Markov Measure/problem/ec_quadratic/ECQuadraticMarkov.h`
- `EC Quadratic Markov Measure/problem/ec_quadratic/ECQuadraticMarkov.cpp`
- `EC Quadratic Markov Measure/EC Quadratic Markov Measure.vcxproj` (add files)

**Estimated scope:** Small (2 new files + vcxproj)

---

## Checkpoint: Problem Layer
- [ ] Both problems registered and appear in `--help`
- [ ] `--problem laplace` creates a LaplaceEquations, reads params from stdin
- [ ] `--problem ec-quadratic-markov` exits with "not implemented"
- [ ] Build succeeds Debug and Release

---

## Phase 3: Sequential Optimizers

### Task 6: GaussSeidelSeq optimizer

**Description:** Create `optimizer/gauss_seidel/GaussSeidelSeq.h` and `.cpp`.
Extract the `Laplace_GS` loop from `gauss_seidel.cpp` into the `run()` method,
replacing the hard-coded stencil with `problem.eval(i, j)` per pixel.
The in-place write-back to `grid.at<float>(i,j)` preserves GS semantics.
Register in `OptimizerRegistry`.

**Acceptance criteria:**
- [ ] `run()` iterates until `mse < tol` or `k >= maxIter`
- [ ] Each pixel's new value comes from `problem.eval(i, j)`
- [ ] Result is written in-place to `grid` (GS semantics)
- [ ] MSE computed by comparing current grid to a snapshot of the previous
      iteration (matches legacy approach)
- [ ] Progress printed every 5000 iterations
- [ ] Self-registers with key `GaussSeidelSeq` / CLI `gauss-seidel-seq`

**Verification:**
- [ ] Build succeeds
- [ ] `echo "200 50 200 50 200 50 200 50 true" | solver.exe --problem laplace --optimizer gauss-seidel-seq` runs to completion
- [ ] Output is visually identical to legacy `gauss_seidel.cpp`

**Dependencies:** Task 4

**Files likely touched:**
- `EC Quadratic Markov Measure/optimizer/gauss_seidel/GaussSeidelSeq.h`
- `EC Quadratic Markov Measure/optimizer/gauss_seidel/GaussSeidelSeq.cpp`
- `EC Quadratic Markov Measure/EC Quadratic Markov Measure.vcxproj` (add files)

**Estimated scope:** Small (2 new files + vcxproj)

---

### Task 7: JacobiSeq optimizer

**Description:** Create `optimizer/jacobi/JacobiSeq.h` and `.cpp`. Extract
the `Laplace_Jacobi` logic from `jacobi.cpp`, replacing the stencil with
`problem.eval(i, j)`. Jacobi writes to its internal `u_kp1` scratch buffer;
copies back to `grid` at end of each sweep. Register in `OptimizerRegistry`.

**Acceptance criteria:**
- [ ] `run()` maintains its own scratch buffer `u_kp1`
- [ ] Reads from `grid` (via `problem.eval(i,j)`), writes to `u_kp1`
- [ ] Copies `u_kp1` → `grid` after each full sweep
- [ ] MSE computed inline during the sweep (as in legacy)
- [ ] Progress printed every 5000 iterations
- [ ] Self-registers with key `JacobiSeq` / CLI `jacobi-seq`

**Verification:**
- [ ] Build succeeds
- [ ] `echo "200 50 200 50 200 50 200 50 true" | solver.exe --problem laplace --optimizer jacobi-seq` runs to completion
- [ ] Output is visually identical to legacy `jacobi.cpp`

**Dependencies:** Task 4

**Files likely touched:**
- `EC Quadratic Markov Measure/optimizer/jacobi/JacobiSeq.h`
- `EC Quadratic Markov Measure/optimizer/jacobi/JacobiSeq.cpp`
- `EC Quadratic Markov Measure/EC Quadratic Markov Measure.vcxproj` (add files)

**Estimated scope:** Small (2 new files + vcxproj)

---

## Checkpoint: Sequential Optimizers
- [ ] `--optimizer gauss-seidel-seq` end-to-end with Laplace problem
- [ ] `--optimizer jacobi-seq` end-to-end with Laplace problem
- [ ] Outputs match legacy binaries (visual comparison)
- [ ] Both appear in `--help`

---

## Phase 4: CUDA Optimizers

### Task 8: GaussSeidelRBCuda optimizer

**Description:** Create `optimizer/gauss_seidel/GaussSeidelRBCuda.h` and
a `.cpp` wrapper. The `run()` method calls the existing `Laplace_GSRB_GPU()`
function from `gauss_seidel_rb_kernel.cu` (which remains unchanged as device
code). The wrapper extracts `grid.data` as `unsigned char*` and passes it
through. This optimizer does NOT use `problem.eval()` — the stencil is
hard-coded in the CUDA kernel. Register in `OptimizerRegistry`.

**Acceptance criteria:**
- [ ] `run()` delegates to `Laplace_GSRB_GPU()` via the existing `.cu` file
- [ ] Grid data is passed through correctly (`grid.data` cast)
- [ ] No changes to the CUDA kernel device code
- [ ] Self-registers with key `GaussSeidelRBCuda` / CLI `gauss-seidel-rb-cuda`

**Verification:**
- [ ] Build succeeds (CUDA link works)
- [ ] `echo "200 50 200 50 200 50 200 50 true" | solver.exe --problem laplace --optimizer gauss-seidel-rb-cuda` runs without CUDA errors

**Dependencies:** Task 4, Task 3 (CUDA dedup done in Task 3)

**Files likely touched:**
- `EC Quadratic Markov Measure/optimizer/gauss_seidel/GaussSeidelRBCuda.h`
- `EC Quadratic Markov Measure/optimizer/gauss_seidel/GaussSeidelRBCuda.cpp`
- `EC Quadratic Markov Measure/EC Quadratic Markov Measure.vcxproj` (add files)

**Estimated scope:** Small (2 new files + vcxproj)

---

### Task 9: JacobiCuda optimizer

**Description:** Create `optimizer/jacobi/JacobiCuda.h` and `.cpp` wrapper.
The `run()` method calls `Laplace_Jacobi_GPU()` from `jacobi_kernel.cu`.
Same pattern as Task 8. Register in `OptimizerRegistry`.

**Acceptance criteria:**
- [ ] `run()` delegates to `Laplace_Jacobi_GPU()` via the existing `.cu` file
- [ ] Grid data passed through correctly
- [ ] No changes to CUDA kernel device code
- [ ] Self-registers with key `JacobiCuda` / CLI `jacobi-cuda`

**Verification:**
- [ ] Build succeeds (CUDA link works)
- [ ] `echo "200 50 200 50 200 50 200 50 true" | solver.exe --problem laplace --optimizer jacobi-cuda` runs without CUDA errors

**Dependencies:** Task 4, Task 3

**Files likely touched:**
- `EC Quadratic Markov Measure/optimizer/jacobi/JacobiCuda.h`
- `EC Quadratic Markov Measure/optimizer/jacobi/JacobiCuda.cpp`
- `EC Quadratic Markov Measure/EC Quadratic Markov Measure.vcxproj` (add files)

**Estimated scope:** Small (2 new files + vcxproj)

---

## Checkpoint: CUDA Optimizers
- [ ] `--optimizer gauss-seidel-rb-cuda` runs without CUDA errors
- [ ] `--optimizer jacobi-cuda` runs without CUDA errors
- [ ] All 4 optimizers (2 seq + 2 CUDA) listed in `--help`
- [ ] Build succeeds Debug and Release

---

## Phase 5: OpenMP Optimizers

### Task 10: GaussSeidelRBOMP optimizer (new)

**Description:** Create `optimizer/gauss_seidel/GaussSeidelRBOMP.h` and
`.cpp`. Implement the 2-phase Red-Black Gauss-Seidel sweep using OpenMP.
Phase 1: `#pragma omp parallel for schedule(static)` over rows, updating
"red" cells `(i+j) % 2 == 0` via `problem.eval(i, j)` written in-place.
Phase 2: same for "black" cells. Implicit barrier between phases.
MSE computed with `reduction(+:mse)` after both phases.
Register in `OptimizerRegistry`.

**Acceptance criteria:**
- [ ] 2-phase RB sweep: red cells → barrier → black cells
- [ ] Each pixel value from `problem.eval(i, j)`
- [ ] `schedule(static)` on the row loop
- [ ] `reduction(+:mse)` for convergence check
- [ ] No data races (each phase updates disjoint cells)
- [ ] Self-registers with key `GaussSeidelRBOMP` / CLI `gauss-seidel-omp`

**Verification:**
- [ ] Build succeeds with `/openmp`
- [ ] `echo "200 50 200 50 200 50 200 50 true" | solver.exe --problem laplace --optimizer gauss-seidel-omp` runs to completion
- [ ] MSE converges comparably to `gauss-seidel-seq` (not identical — RB
      ordering differs from pure sequential GS)
- [ ] Multiple threads observed (via `omp_get_num_threads()` log at start)

**Dependencies:** Task 4

**Files likely touched:**
- `EC Quadratic Markov Measure/optimizer/gauss_seidel/GaussSeidelRBOMP.h`
- `EC Quadratic Markov Measure/optimizer/gauss_seidel/GaussSeidelRBOMP.cpp`
- `EC Quadratic Markov Measure/EC Quadratic Markov Measure.vcxproj` (add files)

**Estimated scope:** Small (2 new files + vcxproj)

---

### Task 11: JacobiOMP optimizer (new)

**Description:** Create `optimizer/jacobi/JacobiOMP.h` and `.cpp`. Implement
Jacobi iteration with OpenMP parallelism. Maintains its own `u_kp1` scratch
buffer. Reads from `grid` via `problem.eval(i, j)`, writes to `u_kp1`.
Row loop parallelised with `#pragma omp parallel for schedule(static)
reduction(+:mse)`. Copies `u_kp1` → `grid` after each sweep.
Register in `OptimizerRegistry`.

**Acceptance criteria:**
- [ ] `run()` maintains a scratch buffer `u_kp1`
- [ ] Reads from grid (via `problem.eval(i,j)`), writes to `u_kp1`
- [ ] `schedule(static)`, `reduction(+:mse)` on the row loop
- [ ] Copies `u_kp1` → `grid` after each sweep
- [ ] No false sharing (each thread processes contiguous rows; row boundary
      is 4 KB aligned with cache lines)
- [ ] Self-registers with key `JacobiOMP` / CLI `jacobi-omp`

**Verification:**
- [ ] Build succeeds with `/openmp`
- [ ] `echo "200 50 200 50 200 50 200 50 true" | solver.exe --problem laplace --optimizer jacobi-omp` runs to completion
- [ ] Output matches `jacobi-seq` (Jacobi parallelism is semantics-preserving)
- [ ] Multiple threads observed (via `omp_get_num_threads()` log at start)

**Dependencies:** Task 4

**Files likely touched:**
- `EC Quadratic Markov Measure/optimizer/jacobi/JacobiOMP.h`
- `EC Quadratic Markov Measure/optimizer/jacobi/JacobiOMP.cpp`
- `EC Quadratic Markov Measure/EC Quadratic Markov Measure.vcxproj` (add files)

**Estimated scope:** Small (2 new files + vcxproj)

---

## Checkpoint: OpenMP Optimizers
- [ ] `--optimizer gauss-seidel-omp` runs with multiple threads
- [ ] `--optimizer jacobi-omp` runs with multiple threads, output matches seq
- [ ] All 6 optimizers listed in `--help`
- [ ] Build succeeds Debug and Release

---

## Phase 6: Integration and Polish

### Task 12: CLI polish + smoke-test script

**Description:** Final integration pass. Ensure `--help` output is complete
and well-formatted. Add timing output (processing time in seconds) to all
strategies. Verify that `--problem ec-quadratic-markov` exits cleanly.
Create `spec/smoke_test.ps1` that builds Release, then pipes stdin to
run each of the 6 optimizer × `laplace` combinations with `--max-iter 500`,
asserting exit code 0 for all. Also test the ec-quadratic-markov error path
(assert exit code 1).

**Acceptance criteria:**
- [ ] `--help` lists all 6 optimizers and 2 problems with descriptions
- [ ] Processing time printed after each run (matches legacy format)
- [ ] `--problem ec-quadratic-markov` exits 1 with clean error message
- [ ] Unknown `--optimizer foo` exits 1 with descriptive error
- [ ] `smoke_test.ps1` runs all 7 test cases (6 laplace + 1 ec error) and
      exits 0 on success
- [ ] Zero new compiler warnings in Debug and Release builds

**Verification:**
- [ ] Run `smoke_test.ps1` — exits 0
- [ ] Manual: `--help` output reviewed
- [ ] Manual: `--problem ec-quadratic-markov` error message reviewed
- [ ] `msbuild` Debug and Release with `/warnaserror` or warning count check

**Dependencies:** Tasks 6–11 (all optimizers complete)

**Files likely touched:**
- `EC Quadratic Markov Measure/main.cpp` (polish)
- `spec/smoke_test.ps1` (new)

**Estimated scope:** Small (1 file edit + 1 new script)

---

## Checkpoint: Complete
- [ ] All 6 strategies work with `--problem laplace`
- [ ] `--problem ec-quadratic-markov` exits with "not implemented" (exit 1)
- [ ] Unknown strategies produce descriptive errors (exit 1)
- [ ] `--help` lists all strategies and problems
- [ ] Smoke-test script exits 0
- [ ] Zero new compiler warnings in Debug and Release
- [ ] Legacy files present in repo, excluded from build
