#include "optimizer/jacobi/JacobiCuda.h"

#include <memory>

#include "jacobi_kernel.h"
#include "optimizer/OptimizerRegistry.h"
#include "shared/types.h"

namespace {

const bool registered = []() {
    OptimizerRegistry::instance().registerFactory(
        OptimizationStrategy::JacobiCuda,
        []() { return std::make_unique<JacobiCuda>(); });
    return true;
}();

} // namespace

cv::Mat& JacobiCuda::run(cv::Mat& grid, Problem& /*problem*/, SolverConfig cfg) {
    Laplace_Jacobi_GPU(grid.data, cfg.maxIter, cfg.tol, grid.cols, grid.rows);
    return grid;
}
