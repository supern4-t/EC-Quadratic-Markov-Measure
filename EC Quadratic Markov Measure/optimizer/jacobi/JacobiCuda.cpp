#include "optimizer/jacobi/JacobiCuda.h"

#include <memory>

#include "jacobi_kernel.h"
#include "optimizer/OptimizerRegistry.h"
#include "problem/ec_quadratic/ECQuadraticMarkov.h"
#include "shared/types.h"

namespace {

const bool registered = []() {
    OptimizerRegistry::instance().registerFactory(
        OptimizationStrategy::JacobiCuda,
        []() { return std::make_unique<JacobiCuda>(); });
    return true;
}();

} // namespace

cv::Mat& JacobiCuda::run(cv::Mat& grid, Problem& problem, SolverConfig cfg) {
    if (problem.type() == ProblemType::ECQuadraticMarkov) {
        auto& ec = static_cast<ECQuadraticMarkov&>(problem);
        EC_Jacobi_GPU(
            grid.data,
            ec.getNoisyGrid().data,
            ec.getLambda(),
            ec.getNeighborhood(),
            ec.channels(),
            cfg.maxIter,
            cfg.tol,
            cfg.stopWhenConverged,
            grid.cols,
            grid.rows,
            cfg.cudaBlockX,
            cfg.cudaBlockY,
            &lastIterations_,
            &lastMse_);
    } else {
        Laplace_Jacobi_GPU(grid.data, cfg.maxIter, cfg.tol, grid.cols, grid.rows);
    }
    return grid;
}
