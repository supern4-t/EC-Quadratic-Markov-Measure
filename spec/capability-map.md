# Capability Map: Optimizer Framework Refactor — V1

## Initiative

Refactor four independent `main()`-based solver programs into a single,
extensible framework driven by a **Strategy + Registry** pattern for both
problems and optimizers. The long-term goal is that any optimizer can run
any problem through a uniform interface; V1 ships the framework and all
existing implementations while scaffolding the future `ECQuadraticMarkov`
problem.

## Modules

| Module id        | Responsibility                                                                                         | Depends on                   |
|------------------|--------------------------------------------------------------------------------------------------------|------------------------------|
| `shared-types`   | Common value types: `OptimizationStrategy` enum, `ProblemType` enum, `SolverConfig` struct, error type | —                            |
| `problem-iface`  | `Problem` abstract base class + `ProblemRegistry` (factory map keyed by `ProblemType`)                 | `shared-types`               |
| `optimizer-iface`| `Optimizer` abstract base class + `OptimizerRegistry` (factory map keyed by `OptimizationStrategy`)    | `shared-types`, `problem-iface` |
| `laplace-problem`| `LaplaceEquations` concrete `Problem`: boundary conditions, `eval(x,y)`, image I/O                     | `problem-iface`              |
| `gs-seq`         | `GaussSeidelSeq` concrete `Optimizer` (sequential, existing logic extracted from `gauss_seidel.cpp`)    | `optimizer-iface`, `laplace-problem` |
| `gs-rb-cuda`     | `GaussSeidelRBCuda` concrete `Optimizer` (CUDA RB kernel, extracted from `gauss_seidel_rb_kernel.cu`)  | `optimizer-iface`, `cuda-kernel-gs` |
| `gs-rb-omp`      | `GaussSeidelRBOMP` concrete `Optimizer` (**new** OpenMP Red-Black implementation)                       | `optimizer-iface`            |
| `jacobi-seq`     | `JacobiSeq` concrete `Optimizer` (sequential, extracted from `jacobi.cpp`)                             | `optimizer-iface`            |
| `jacobi-cuda`    | `JacobiCuda` concrete `Optimizer` (CUDA kernel, extracted from `jacobi_kernel.cu`)                     | `optimizer-iface`, `cuda-kernel-jacobi` |
| `jacobi-omp`     | `JacobiOMP` concrete `Optimizer` (**new** OpenMP implementation)                                        | `optimizer-iface`            |
| `cuda-kernel-gs` | `GaussSeidelKernel` CUDA device code (already in `gauss_seidel_rb_kernel.cu`)                          | —                            |
| `cuda-kernel-jacobi` | `JacobiKernel` CUDA device code (already in `jacobi_kernel.cu`)                                   | —                            |
| `ec-problem`     | `ECQuadraticMarkov` concrete `Problem` stub — scaffolded, **not implemented** in V1                    | `problem-iface`              |
| `main-entry`     | Single `main.cpp`: CLI arg parsing → Registry lookup → `Optimizer::run(Problem)`                       | `optimizer-iface`, `problem-iface`, all concrete modules |

## Build Order

```
shared-types
  → problem-iface, optimizer-iface (parallel)
      → laplace-problem, ec-problem (parallel, after problem-iface)
      → cuda-kernel-gs, cuda-kernel-jacobi (parallel, no deps)
          → gs-seq, gs-rb-cuda, gs-rb-omp, jacobi-seq, jacobi-cuda, jacobi-omp (parallel, after optimizer-iface + respective kernels)
              → main-entry (last — depends on all concrete modules)
```

Abbreviated linear order (respecting dependencies):

1. `shared-types`
2. `problem-iface` + `optimizer-iface`
3. `laplace-problem` + `ec-problem` + `cuda-kernel-gs` + `cuda-kernel-jacobi`
4. `gs-seq` + `gs-rb-cuda` + `gs-rb-omp` + `jacobi-seq` + `jacobi-cuda` + `jacobi-omp`
5. `main-entry`
