# Implementation Plan: Optimizer Framework Refactor — V1

Source spec: [spec/SPEC-optimizer-framework.md](../spec/SPEC-optimizer-framework.md)

## Overview

Refactor four independent `main()`-based Laplace solvers into a single
binary using the Strategy + Registry pattern for both problems and optimizers.
Deliver all 6 optimizer strategies (including 2 new OMP implementations) and
scaffold the ECQuadraticMarkov problem stub.

## Dependency Graph

```
shared/types.h                          ← enums, SolverConfig (foundation)
shared/registry.h                       ← templated Registry<K,V>
    │
    ├── problem/Problem.h               ← abstract Problem interface
    │   problem/ProblemRegistry.h       ← ProblemRegistry singleton
    │       │
    │       ├── problem/laplace/LaplaceEquations.h/.cpp
    │       │       (boundary setup, eval(), promptUser(), displayResult())
    │       │
    │       └── problem/ec_quadratic/ECQuadraticMarkov.h/.cpp  (stub)
    │
    └── optimizer/Optimizer.h           ← abstract Optimizer interface
        optimizer/OptimizerRegistry.h   ← OptimizerRegistry singleton
            │
            ├── optimizer/gauss_seidel/GaussSeidelSeq.h/.cpp
            ├── optimizer/gauss_seidel/GaussSeidelRBCuda.h/.cu
            ├── optimizer/gauss_seidel/GaussSeidelRBOMP.h/.cpp  ★ new
            ├── optimizer/jacobi/JacobiSeq.h/.cpp
            ├── optimizer/jacobi/JacobiCuda.h/.cu                ★ refactored
            └── optimizer/jacobi/JacobiOMP.h/.cpp                ★ new
                    │
                    └── main.cpp        ← CLI → Registry lookup → run()
```

## Architecture Decisions

- **Templated `Registry<Key, Base>`** — A single generic registry template
  instantiated as `Registry<ProblemType, Problem>` and
  `Registry<OptimizationStrategy, Optimizer>`. Avoids duplicating factory
  logic. Meyers singleton pattern. Registration via static initializers in
  each concrete `.cpp`.

- **CUDA kernel deduplication** — Both `.cu` files define identical
  `iDivUp()`, `mse_kernel()`, and `actualizar_kernel()` functions. These
  cause linker errors when both `.cu` files are compiled into the same binary.
  Solution: move shared device utilities into a `cuda/cuda_utils.cu/.h` module,
  or give them `static` / anonymous-namespace linkage. The kernel-specific
  functions (`GSRB_kernel`, `Jacobi_kernel`) stay in their respective files.

- **`.vcxproj` currently compiles all four `main()` files** — This cannot
  link as-is (four `main` symbols). The legacy files must be excluded from
  build and the new `main.cpp` added, along with all new source files,
  the `/openmp` flag, and additional include dirs for the new subdirectories.

- **Existing raw-pointer patterns kept internal** — The `Optimizer` subclass
  wraps the existing `float*` loop logic. The public interface uses
  `cv::Mat&` and `Problem&` exclusively.

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| CUDA kernel duplicate symbols at link time (`iDivUp`, `mse_kernel`, `actualizar_kernel`) | High — won't link | Deduplicate shared CUDA utils into a separate `cuda_utils.cu/h` or use `static` linkage; resolve in Task 3 before any CUDA optimizer task |
| `.vcxproj` changes break existing build | High | Save backup of original vcxproj; make vcxproj changes in a single dedicated task; test immediately |
| `eval()` per-pixel virtual dispatch perf on CUDA path | Medium — can't call host virtual from device | CUDA optimizers retain the hard-coded stencil in device code and use `Problem` only for host-side setup and MSE; `eval()` is for CPU-side strategies only |
| OpenMP not enabled in current project | Low | Add `/openmp` to `ClCompile` in vcxproj; straightforward MSVC flag |
| Four legacy files each define `condicionesIniciales` with identical signatures | Medium — won't link | Exclude legacy files from build; the function moves into `LaplaceEquations.cpp` |

## Task List

See [tasks/todo.md](todo.md) for the full ordered task list with acceptance
criteria, verification steps, and dependency tracking.

### Phase 1: Foundation (Tasks 1–3)
Shared types, registry template, abstract interfaces.
Buildable but no concrete implementations yet.

### Checkpoint: Foundation
- [ ] Project compiles with the new headers (even if no concrete classes yet)
- [ ] Legacy files excluded from build, new `main.cpp` is a minimal stub
- [ ] `/openmp` flag is set in vcxproj

### Phase 2: Problem Layer (Tasks 4–5)
LaplaceEquations (extracted from legacy) and ECQuadraticMarkov stub.

### Checkpoint: Problem Layer
- [ ] `LaplaceEquations` compiles and can apply boundary conditions
- [ ] `ECQuadraticMarkov` compiles (stub)
- [ ] Both register in ProblemRegistry at static-init time

### Phase 3: Sequential Optimizers (Tasks 6–7)
GaussSeidelSeq and JacobiSeq — extracted from legacy code, using `Problem&`.

### Checkpoint: Sequential Optimizers
- [ ] `main.cpp` can run `--problem laplace --optimizer gauss-seidel-seq`
  end-to-end (interactive prompt → solve → display)
- [ ] Output is pixel-identical to legacy `gauss_seidel.cpp`

### Phase 4: CUDA Optimizers (Tasks 8–9)
Deduplicate CUDA utils, wrap kernels in Optimizer subclasses.

### Checkpoint: CUDA Optimizers
- [ ] `--optimizer gauss-seidel-rb-cuda` and `--optimizer jacobi-cuda` run
  without CUDA errors
- [ ] Results match legacy binaries

### Phase 5: OpenMP Optimizers (Tasks 10–11)
New implementations: GaussSeidelRBOMP and JacobiOMP.

### Checkpoint: OpenMP Optimizers
- [ ] Both OMP strategies run to completion with multiple threads
- [ ] MSE converges comparably to sequential versions

### Phase 6: Integration (Task 12)
CLI polish (`--help`, error handling), smoke-test script.

### Checkpoint: Complete
- [ ] All 6 strategies work with `--problem laplace`
- [ ] `--problem ec-quadratic-markov` exits with "not implemented"
- [ ] Unknown strategies produce descriptive errors
- [ ] Smoke-test script exits 0
- [ ] Zero new compiler warnings in Debug and Release

## Open Questions

None — all design decisions resolved in the spec.
