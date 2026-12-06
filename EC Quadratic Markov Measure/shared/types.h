#ifndef SHARED_TYPES_H
#define SHARED_TYPES_H

#include <optional>
#include <string>

enum class OptimizationStrategy {
    GaussSeidelSeq,
    GaussSeidelRBCuda,
    GaussSeidelRBOMP,
    JacobiSeq,
    JacobiCuda,
    JacobiOMP
};

enum class ProblemType {
    LaplaceEquations,
    ECQuadraticMarkov
};

struct SolverConfig {
    int maxIter = 50000;
    float tol = 1e-6f;
    int imageW = 1024;
    int imageH = 1024;
    int threads = 0;           // 0 = OpenMP default
    int cudaBlockX = 32;
    int cudaBlockY = 32;
    bool stopWhenConverged = true;
};

inline std::string optimizationStrategyToString(OptimizationStrategy strat) {
    switch (strat) {
        case OptimizationStrategy::GaussSeidelSeq:    return "gauss-seidel-seq";
        case OptimizationStrategy::GaussSeidelRBCuda: return "gauss-seidel-rb-cuda";
        case OptimizationStrategy::GaussSeidelRBOMP:  return "gauss-seidel-omp";
        case OptimizationStrategy::JacobiSeq:         return "jacobi-seq";
        case OptimizationStrategy::JacobiCuda:        return "jacobi-cuda";
        case OptimizationStrategy::JacobiOMP:         return "jacobi-omp";
    }
    return "unknown";
}

inline std::optional<OptimizationStrategy> stringToOptimizationStrategy(const std::string& str) {
    if (str == "gauss-seidel-seq")     return OptimizationStrategy::GaussSeidelSeq;
    if (str == "gauss-seidel-rb-cuda") return OptimizationStrategy::GaussSeidelRBCuda;
    if (str == "gauss-seidel-omp")     return OptimizationStrategy::GaussSeidelRBOMP;
    if (str == "jacobi-seq")           return OptimizationStrategy::JacobiSeq;
    if (str == "jacobi-cuda")          return OptimizationStrategy::JacobiCuda;
    if (str == "jacobi-omp")           return OptimizationStrategy::JacobiOMP;
    return std::nullopt;
}

inline std::string problemTypeToString(ProblemType prob) {
    switch (prob) {
        case ProblemType::LaplaceEquations:  return "laplace";
        case ProblemType::ECQuadraticMarkov: return "ec-quadratic-markov";
    }
    return "unknown";
}

inline std::optional<ProblemType> stringToProblemType(const std::string& str) {
    if (str == "laplace")             return ProblemType::LaplaceEquations;
    if (str == "ec-quadratic-markov") return ProblemType::ECQuadraticMarkov;
    return std::nullopt;
}

#endif // SHARED_TYPES_H
