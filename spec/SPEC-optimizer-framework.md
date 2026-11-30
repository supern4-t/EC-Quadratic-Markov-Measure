# Spec: Optimizer Framework Refactor — V1

> **Status:** implemented, smoke-tested, merged into `main` branch 
> **Capability map:** [spec/capability-map.md](capability-map.md)

---

## Objective

The codebase currently implements four independent programs that solve the
Laplace heat-transfer equation using different numerical strategies (sequential
Gauss-Seidel, Red-Black Gauss-Seidel on GPU, sequential Jacobi, Jacobi on
GPU). Each program duplicates boundary-condition setup, image I/O, and the
`main()` entry point.

**Goal:** Refactor into a single executable that selects both the **problem**
and the **optimization strategy** at runtime via CLI arguments, using the
**Strategy** and **Registry** design patterns. The framework must be open for
extension: adding a new optimizer or a new problem must not require touching
existing concrete classes.

**Users / consumers:**

- Academic / research engineer running solver experiments on a single binary.
- Future developer adding new problems (e.g., `ECQuadraticMarkov`) or new
  optimizer backends (e.g., multi-GPU) without forking the entry point.

**Success looks like:**

```
solver.exe --problem laplace --optimizer gauss-seidel-seq   [params...]
solver.exe --problem laplace --optimizer jacobi-cuda        [params...]
solver.exe --problem laplace --optimizer gauss-seidel-omp   [params...]
```

All produce the same OpenCV visualisation window as today; the user does not
notice a behavioural difference, only the unified CLI.

---

## Assumptions

> Correct these before approving the spec.

1. **Build system stays Visual Studio / `.vcxproj`** (the solution file is
   `.slnx`; no CMake migration in V1).
2. **C++17** is the minimum standard (already implied by `<chrono>` usage).
3. **OpenCV** and **CUDA Toolkit** are pre-installed on the dev machine; no
   package-manager integration is added in V1.
4. **OpenMP** is available through the MSVC `/openmp` flag — no third-party
   threading library is introduced.
5. `cv::Mat` (OpenCV) remains the canonical grid/image type passed through the
   framework. The `unsigned char*`/`float*` raw-pointer aliasing in the
   existing solvers is an internal implementation detail that will be hidden
   behind the `Problem` interface.
6. The `ECQuadraticMarkov` class is **scaffolded only** in V1 — it compiles,
   is registered, but calling `run()` on it may `throw` or return early with
   a "not implemented" error.
7. No unit-test framework is mandated for V1 (the project has none today).
   A simple **smoke-test script** (PowerShell) that builds and runs all
   strategy × problem combinations is sufficient.
8. The `JacobiSeq` strategy (sequential Jacobi without CUDA) is the same
   algorithm present in both `jacobi.cpp` and `jacobi_main.cpp`; a single
   canonical implementation will be kept.
9. All user-facing strings (window titles, prompts) may remain in Spanish;
   no i18n work is in scope.

---

## Tech Stack

| Component      | Choice                                      |
|----------------|---------------------------------------------|
| Language       | C++17                                       |
| Build          | Visual Studio 2022, MSVC + NVCC             |
| GPU            | CUDA (existing kernels unchanged)           |
| CPU parallel   | OpenMP (MSVC `/openmp`)                     |
| Image I/O      | OpenCV 4.x (`CV_32FC1` working type)        |
| CLI parsing    | Hand-rolled `argv` parsing (no extra deps)  |

---

## Commands

```powershell
# Build (from VS Developer PowerShell or MSBuild CLI)
msbuild "EC Quadratic Markov Measure.slnx" /p:Configuration=Debug   /p:Platform=x64
msbuild "EC Quadratic Markov Measure.slnx" /p:Configuration=Release /p:Platform=x64

# Run — Laplace + sequential GS
.\x64\Release\solver.exe --problem laplace --optimizer gauss-seidel-seq

# Run — Laplace + CUDA Jacobi
.\x64\Release\solver.exe --problem laplace --optimizer jacobi-cuda

# Smoke test (all combinations)
.\spec\smoke_test.ps1
```

---

## Proposed Project Structure

```
EC Quadratic Markov Measure/
│
├── spec/
│   ├── capability-map.md          ← module dependency map
│   └── SPEC-optimizer-framework.md← this file
│
└── EC Quadratic Markov Measure/   ← MSVC project root
    │
    ├── main.cpp                   ← NEW: single entry point (CLI → Registry)
    │
    ├── shared/
    │   ├── types.h                ← OptimizationStrategy enum, ProblemType enum,
    │   │                             SolverConfig struct
    │   └── registry.h             ← templated Registry<Key, Base> helper
    │
    ├── problem/
    │   ├── Problem.h              ← abstract Problem base class
    │   ├── ProblemRegistry.h      ← ProblemRegistry singleton
    │   ├── laplace/
    │   │   ├── LaplaceEquations.h
    │   │   └── LaplaceEquations.cpp   ← boundary setup + eval() + image I/O
    │   └── ec_quadratic/
    │       ├── ECQuadraticMarkov.h
    │       └── ECQuadraticMarkov.cpp  ← STUB only in V1
    │
    ├── optimizer/
    │   ├── Optimizer.h            ← abstract Optimizer base class
    │   ├── OptimizerRegistry.h    ← OptimizerRegistry singleton
    │   ├── gauss_seidel/
    │   │   ├── GaussSeidelSeq.h / .cpp    ← extracted from gauss_seidel.cpp
    │   │   ├── GaussSeidelRBCuda.h / .cu  ← extracted from gauss_seidel_rb_*.cu/.cpp
    │   │   └── GaussSeidelRBOMP.h / .cpp  ← NEW OpenMP implementation
    │   └── jacobi/
    │       ├── JacobiSeq.h / .cpp         ← extracted from jacobi.cpp
    │       ├── JacobiCuda.h / .cu         ← extracted from jacobi_kernel.*
    │       └── JacobiOMP.h / .cpp         ← NEW OpenMP implementation
    │
    ├── [legacy files kept, not compiled]
    │   gauss_seidel.cpp / gauss_seidel_rb_main.cpp
    │   jacobi.cpp / jacobi_main.cpp
    │   gauss_seidel_rb_kernel.cu / .h
    │   jacobi_kernel.cu / .h
    │
    └── x64/Debug|Release/         ← build output (unchanged)
```

---

## Class Diagram

The diagram below reflects the target architecture described by the user,
with clarifications on visibility and registry plumbing.

```plantuml
@startuml
skinparam packageStyle rectangle

package shared {
  enum OptimizationStrategy {
    GaussSeidelRBCuda
    GaussSeidelSeq
    GaussSeidelRBOMP
    JacobiSeq
    JacobiOMP
    JacobiCuda
  }

  enum ProblemType {
    ECQuadraticMarkov
    LaplaceEquations
  }

  struct SolverConfig {
    + int maxIter
    + float tol
    + int imageW
    + int imageH
  }
}

package problem_module {
  abstract class Problem {
    + {static} Problem* instantiate(ProblemType)
    + {abstract} double eval(int x, int y)
    + {abstract} cv::Mat& getGrid()
    + {abstract} void applyBoundaryConditions()
    + {abstract} void displayResult()
  }

  class ProblemRegistry {
    + {static} ProblemRegistry& instance()
    + void registerProblem(ProblemType, FactoryFn)
    + Problem* create(ProblemType)
  }

  class LaplaceEquations {
    + cv::Mat heatmap
    + double eval(int x, int y)
    + cv::Mat& getGrid()
    + void applyBoundaryConditions()
    + void displayResult()
  }

  class ECQuadraticMarkov {
    + float lambda
    + cv::Mat noisy_image
    + double eval(int x, int y)
    + cv::Mat& getGrid()
    + void applyBoundaryConditions()
    + void displayResult()
  }
}

package optimizer_module {
  abstract class Optimizer {
    + {static} Optimizer* instantiate(OptimizationStrategy)
    + {abstract} cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg)
  }

  class OptimizerRegistry {
    + {static} OptimizerRegistry& instance()
    + void registerOptimizer(OptimizationStrategy, FactoryFn)
    + Optimizer* create(OptimizationStrategy)
  }

  class GaussSeidelSeq {
    + cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg)
  }
  class GaussSeidelRBCuda {
    + cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg)
  }
  class GaussSeidelRBOMP {
    + cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg)
  }
  class JacobiSeq {
    + cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg)
  }
  class JacobiCuda {
    + cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg)
  }
  class JacobiOMP {
    + cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg)
  }
}

package cuda_module {
  class GaussSeidelKernel
  class JacobiKernel
}

class Main {
  + int main(int argc, char** argv)
}

' Relationships
Main --> OptimizerRegistry
Main --> ProblemRegistry
Problem <|-- LaplaceEquations
Problem <|-- ECQuadraticMarkov
ProblemRegistry --> ProblemType
ProblemRegistry --> Problem
Optimizer <|-- GaussSeidelSeq
Optimizer <|-- GaussSeidelRBCuda
Optimizer <|-- GaussSeidelRBOMP
Optimizer <|-- JacobiSeq
Optimizer <|-- JacobiCuda
Optimizer <|-- JacobiOMP
OptimizerRegistry --> OptimizationStrategy
OptimizerRegistry --> Optimizer
GaussSeidelRBCuda --> GaussSeidelKernel
JacobiCuda --> JacobiKernel
GaussSeidelRBCuda --> Problem
GaussSeidelSeq --> Problem
GaussSeidelRBOMP --> Problem
JacobiSeq --> Problem
JacobiCuda --> Problem
JacobiOMP --> Problem
@enduml
```

---

## Code Style

All new code follows existing project conventions (MSVC C++17). Key rules:

```cpp
// 1. Headers use include guards (not #pragma once, to match existing files)
#ifndef OPTIMIZER_H
#define OPTIMIZER_H
// ...
#endif // OPTIMIZER_H

// 2. Abstract interfaces use pure-virtual methods; no default implementations
//    unless behaviour is truly universal (e.g., timing wrapper in Optimizer::run).
class Optimizer {
public:
    virtual cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg) = 0;
    virtual ~Optimizer() = default;
};

// 3. Registry is a Meyers singleton with a std::unordered_map factory table.
//    Registration happens via static initializers in each concrete .cpp file.
using OptimizerFactory = std::function<std::unique_ptr<Optimizer>()>;

// 4. Enum values match the class name exactly (screaming-snake-case avoided).
enum class OptimizationStrategy {
    GaussSeidelSeq,
    GaussSeidelRBCuda,
    GaussSeidelRBOMP,
    JacobiSeq,
    JacobiCuda,
    JacobiOMP,
};

// 5. CLI strings are kebab-case and map 1-to-1 to enum values:
//    "gauss-seidel-seq"  → OptimizationStrategy::GaussSeidelSeq
//    "jacobi-cuda"       → OptimizationStrategy::JacobiCuda

// 6. Existing raw-pointer / float* patterns inside solver loops are kept
//    as-is for performance; they remain internal to concrete Optimizer classes.
```

---

## Interface Contract

### `Problem`

```cpp
class Problem {
public:
    // Returns the per-pixel residual / energy at (x, y) used by the optimizer.
    virtual double eval(int x, int y) = 0;

    // Returns a reference to the working grid (CV_32FC1 mat).
    virtual cv::Mat& getGrid() = 0;

    // Applies boundary conditions (called once before run()).
    virtual void applyBoundaryConditions() = 0;

    // Interactive stdin prompt for problem-specific parameters.
    // Called by main() after instantiation, before run().
    virtual void promptUser() = 0;

    // Renders / saves the result after run() completes.
    virtual void displayResult() = 0;

    virtual ~Problem() = default;
};
```

### `Optimizer`

```cpp
class Optimizer {
public:
    // Runs the iterative solve in-place on grid, consulting problem for
    // per-pixel eval. Returns a reference to the modified grid.
    virtual cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg) = 0;

    virtual ~Optimizer() = default;
};
```

### `SolverConfig`

```cpp
struct SolverConfig {
    int   maxIter = 50000;
    float tol     = 1e-6f;
    int   imageW  = 1024;
    int   imageH  = 1024;
};
```

---

## Testing Strategy

No external test framework is introduced in V1. Correctness is validated by:

1. **Visual regression** — output of refactored `gauss-seidel-seq` on a fixed
   input must produce pixel-identical result to the legacy `gauss_seidel.cpp`
   binary (compare via `cv::norm`).
2. **Smoke test script** (`spec/smoke_test.ps1`) — builds Release, then runs
   each `--optimizer` × `--problem laplace` combination with a short
   `--max-iter 500` flag, asserting exit code 0.
3. **Build gate** — Debug and Release both compile with zero errors and zero
   new warnings compared to baseline.

---

## Boundaries

- **Always do:**
  - Keep all new code inside the `EC Quadratic Markov Measure/` project folder.
  - Preserve existing CUDA kernel logic byte-for-byte (refactor wrapper, not kernel).
  - Compile-test after every new header or `.cpp` before moving to the next.
  - Register each new concrete class in its own `.cpp` via a static initializer.

- **Ask first:**
  - Changing the MSVC project file (`.vcxproj`) structure beyond adding new
    source file entries.
  - Introducing `std::shared_ptr` or other ownership models if `std::unique_ptr`
    proves insufficient.
  - Switching from include guards to `#pragma once`.
  - Any change to `gauss_seidel_rb_kernel.cu` or `jacobi_kernel.cu` internals.
  - Deciding how `ECQuadraticMarkov::eval()` should behave (problem definition
    is out of scope for V1; stub is enough).

- **Never do:**
  - Delete or rename the legacy `.cpp`/`.cu` files — keep them excluded from
    the build but present in the repo.
  - Add new external dependencies (libraries, NuGet packages) without approval.
  - Alter the CUDA kernel device code or launch parameters.
  - Silently change solver convergence behaviour (tol, boundary conditions).

---

## Success Criteria

1. `solver.exe --problem laplace --optimizer gauss-seidel-seq` produces a
   result pixel-identical (within float epsilon) to the legacy
   `gauss_seidel.cpp` binary on the same boundary inputs.
2. `solver.exe --problem laplace --optimizer gauss-seidel-rb-cuda` and
   `--optimizer jacobi-cuda` run to completion without CUDA errors.
3. `solver.exe --problem laplace --optimizer gauss-seidel-omp` and
   `--optimizer jacobi-omp` run to completion using multiple CPU threads
   (verified by profiler or thread count log).
4. `solver.exe --problem ec-quadratic-markov --optimizer <any>` exits with a
   clear "not implemented" message and non-zero exit code.
5. All five strategies appear in `--help` output with their CLI key names.
6. `solver.exe --optimizer unknown-strategy` exits with error code 1 and a
   descriptive message.
7. Debug and Release build produce zero new compiler warnings.
8. The smoke-test script (`spec/smoke_test.ps1`) exits 0.

---

## Out of Scope (Deferred)

- **ECQuadraticMarkov full implementation** — problem definition (λ, noisy
  image input/output) is deferred to a follow-up spec; only the class stub and
  registry entry are delivered in V1.
- **Multi-GPU / distributed strategies** — no new CUDA stream or multi-device
  code.
- **CMake migration** — the build system stays Visual Studio in V1.
- **Unit-test framework** (e.g., Google Test, Catch2) — out of scope; smoke
  tests suffice for V1.
- **Config file input** — boundary conditions and solver params remain CLI
  arguments or interactive stdin prompts in V1.
- **Python bindings / REST API** — not planned.
- **JacobiSeq deduplication audit** — `jacobi.cpp` and `jacobi_main.cpp` both
  contain a `Laplace_Jacobi` function; a single canonical copy will be kept
  without formal test coverage of numerical equivalence beyond visual comparison.

---

## Resolved Design Decisions

The following questions were discussed and resolved prior to planning.

### 1. `eval(x,y)` — per-pixel virtual dispatch ✅

`Optimizer::run()` calls `problem.eval(i, j)` once per interior pixel per
iteration. The returned `double` is the new value for that cell. All
problem-specific state is owned by the `Problem` subclass and never leaked to
the optimizer.

**Read/write buffer protocol:**
- **Jacobi:** optimizer maintains its own scratch buffer `u_kp1`. Calls
  `eval(i,j)` (reads from `problem.getGrid()`, which is never modified
  mid-sweep), writes result into `u_kp1`, copies `u_kp1 → getGrid()` at end
  of sweep.
- **Gauss-Seidel:** optimizer calls `eval(i,j)` and immediately writes the
  result back into `getGrid().at<float>(i,j)` in-place. Subsequent calls in
  the same sweep see updated neighbours — correct GS semantics.

Virtual dispatch overhead is negligible at this granularity: once the concrete
type is established the CPU branch predictor reaches ~100% accuracy, reducing
extra cost to 1–2 cycles vs a direct call — far less than the memory latency of
reading four grid neighbours.

The `Problem` interface gains one more virtual method for interactive setup:

```cpp
virtual void promptUser() = 0;  // reads boundary / problem params from stdin
```

### 2. `GaussSeidelRBOMP` colouring — 2-phase RB sweep ✅

Matches the CUDA kernel exactly. Phase 1 updates all "red" cells
`(i+j) % 2 == 0`; Phase 2 updates all "black" cells `(i+j) % 2 == 1`.
An implicit OpenMP barrier between the two `parallel for` regions separates
the phases. No synchronisation needed within a phase.

### 3. `JacobiOMP` on Ryzen 7 5800X3D ✅

Working set (2 × 1024² float buffers) = 8 MB — fits in the 96 MB 3D V-Cache
L3. With 8 threads, each thread handles ~128 rows ≈ 512 KB — fits in L2 per
core, minimising cross-core traffic.

```cpp
float mse = 0.0f;
#pragma omp parallel for schedule(static) reduction(+:mse)
for (int i = 1; i < H-1; i++) {
    for (int j = 1; j < W-1; j++) {
        long idx = (long)i * W + j;
        u_kp1[idx] = (float)problem.eval(i, j);
        float d = u_kp1[idx] - u_kp0[idx];
        mse += d * d;
    }
}
mse /= (float)(W * H);
```

- `schedule(static)` with default chunk — all rows cost equal work.
- `reduction(+:mse)` — compiler emits a tree reduction (better than atomics).
- No hard-coded `num_threads()` — `OMP_NUM_THREADS` controls thread count at
  runtime (benchmark 8 physical vs 16 logical cores; start with 16).

### 4. CLI and interactive params ✅

`--problem <key>` and `--optimizer <key>` are required flags. After flag
parsing, `main()` calls `problem->promptUser()` for the problem-specific
interactive stdin prompt. Smoke-test automation pipes stdin:

```powershell
echo "200 50 200 50 200 50 200 50 true" |
    .\solver.exe --problem laplace --optimizer gauss-seidel-seq --max-iter 500
```

No `--bc` flags are added in V1; stdin pipe is sufficient for scripting.

### 5. Project layout — real filesystem subdirectories ✅

New `problem/` and `optimizer/` trees are actual directories on disk.
The `.vcxproj` references source files via relative paths into the
subdirectory tree. Visual Studio creates matching virtual filter names
automatically, giving IDE-consistent navigation. The layout is
self-documenting in any editor, file explorer, or `git` view.
