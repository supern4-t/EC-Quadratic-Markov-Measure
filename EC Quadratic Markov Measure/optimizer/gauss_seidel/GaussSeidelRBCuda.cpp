#include "optimizer/gauss_seidel/GaussSeidelRBCuda.h"

#include <iostream>
#include <memory>

#include "gauss_seidel_rb_kernel.h"
#include "optimizer/OptimizerRegistry.h"
#include "problem/ec_quadratic/ECQuadraticMarkov.h"
#include "shared/types.h"

namespace {

const bool registered = []() {
    OptimizerRegistry::instance().registerFactory(
        OptimizationStrategy::GaussSeidelRBCuda,
        []() { return std::make_unique<GaussSeidelRBCuda>(); });
    return true;
}();

} // namespace

cv::Mat& GaussSeidelRBCuda::run(cv::Mat& grid, Problem& problem, SolverConfig cfg) {
    if (problem.type() == ProblemType::ECQuadraticMarkov) {
        auto& ec = static_cast<ECQuadraticMarkov&>(problem);
        if (ec.getNeighborhood() == 8) {
            std::cerr << "Advertencia: Gauss-Seidel Red-Black de 2 fases con vecindad 8 "
                         "presenta dependencias diagonales de misma paridad.\n";
        }
        EC_GSRB_GPU(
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
        Laplace_GSRB_GPU(grid.data, cfg.maxIter, cfg.tol, grid.cols, grid.rows);
    }
    return grid;
}
