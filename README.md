# EC Quadratic Markov Measure

A C++17 / CUDA / OpenMP solver framework for 2D grid and image optimization problems, built around the **Strategy** and **Registry** patterns so different numerical solvers can run different problems through a single CLI.

## Project Structure

```
EC Quadratic Markov Measure/
├── EC Quadratic Markov Measure/       # Visual Studio C++/CUDA project
│   ├── main.cpp                       # Single CLI entry point & CSV/log output
│   ├── shared/                        # Enums, SolverConfig, and Registry<K,V> template
│   ├── problem/
│   │   ├── Problem.h                  # Abstract Problem interface
│   │   ├── ProblemRegistry.h          # Problem factory registry
│   │   ├── laplace/                   # 2D Laplace heat-transfer problem
│   │   └── ec_quadratic/              # EC-QMMF RGB image denoising problem
│   ├── optimizer/
│   │   ├── Optimizer.h                # Abstract Optimizer interface
│   │   ├── OptimizerRegistry.h        # Optimizer factory registry
│   │   ├── gauss_seidel/              # GaussSeidelSeq, GaussSeidelRBOMP, GaussSeidelRBCuda
│   │   └── jacobi/                    # JacobiSeq, JacobiOMP, JacobiCuda
│   ├── gauss_seidel_rb_kernel.cu/.h   # CUDA Red-Black Gauss-Seidel kernels
│   └── jacobi_kernel.cu/.h            # CUDA Jacobi kernels
├── scripts/
│   └── run_experiments.ps1            # Parameter sweep & backend scaling benchmark runner
└── spec/                              # Specifications & smoke test script
```

## Problems & Optimizers

- **Problems (`--problem`):**
  - `laplace` — 2D Laplace heat-transfer equation with interactive boundary conditions.
  - `ec-quadratic-markov` — Entropy-Controlled Quadratic Markov Measure Field (EC-QMMF) RGB image smoothing with 4- or 8-neighborhoods.
- **Optimizers (`--optimizer`):**
  - `gauss-seidel-seq`, `gauss-seidel-omp`, `gauss-seidel-rb-cuda`
  - `jacobi-seq`, `jacobi-omp`, `jacobi-cuda`

## Quick Usage

Build **Release | x64** in Visual Studio, then run:

```powershell
# Show all registered problems, optimizers, and CLI options
& ".\x64\Release\EC Quadratic Markov Measure.exe" --help

# Run EC-QMMF on an RGB image using CUDA
& ".\x64\Release\EC Quadratic Markov Measure.exe" `
    --problem ec-quadratic-markov --optimizer gauss-seidel-rb-cuda `
    --input .\images\noisy.png --output .\denoised.png --lambda 1.0 --neighborhood 4 --no-display

# Run the parameter sweep & backend scaling benchmark
.\scripts\run_experiments.ps1
```
