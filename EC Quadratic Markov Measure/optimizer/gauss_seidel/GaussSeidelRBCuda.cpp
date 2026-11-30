#include "optimizer/gauss_seidel/GaussSeidelRBCuda.h"

#include <memory>

#include "gauss_seidel_rb_kernel.h"
#include "optimizer/OptimizerRegistry.h"
#include "shared/types.h"

namespace {

const bool registered = []() {
    OptimizerRegistry::instance().registerFactory(
        OptimizationStrategy::GaussSeidelRBCuda,
        []() { return std::make_unique<GaussSeidelRBCuda>(); });
    return true;
}();

} // namespace

cv::Mat& GaussSeidelRBCuda::run(cv::Mat& grid, Problem& /*problem*/, SolverConfig cfg) {
    Laplace_GSRB_GPU(grid.data, cfg.maxIter, cfg.tol, grid.cols, grid.rows);
    return grid;
}
