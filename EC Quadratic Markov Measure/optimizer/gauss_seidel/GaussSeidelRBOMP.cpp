#include "optimizer/gauss_seidel/GaussSeidelRBOMP.h"

#include <cstdio>
#include <memory>
#include <omp.h>

#include "optimizer/OptimizerRegistry.h"
#include "shared/types.h"

namespace {

const bool registered = []() {
    OptimizerRegistry::instance().registerFactory(
        OptimizationStrategy::GaussSeidelRBOMP,
        []() { return std::make_unique<GaussSeidelRBOMP>(); });
    return true;
}();

} // namespace

cv::Mat& GaussSeidelRBOMP::run(cv::Mat& grid, Problem& problem, SolverConfig cfg) {
    const int W = grid.cols;
    const int H = grid.rows;
    const long int tam_imag = static_cast<long int>(W) * H;

    std::printf("\nGaussSeidelRBOMP ejecutando con hasta %d hilos OpenMP.\n", omp_get_max_threads());

    cv::Mat prev = grid.clone();
    float* u_kp0 = prev.ptr<float>(0);
    float* u_kp1 = grid.ptr<float>(0);

    int k = 0;
    float mse = 1e7f;

    for (k = 0; k < cfg.maxIter && mse > cfg.tol; ++k) {
        // Phase 1: Red cells (i + j) % 2 == 0
        #pragma omp parallel for schedule(static)
        for (int i = 1; i < H - 1; ++i) {
            int j_start = 1 + ((i + 1) % 2);
            for (int j = j_start; j < W - 1; j += 2) {
                u_kp1[static_cast<long int>(i) * W + j] =
                    static_cast<float>(problem.eval(j, i));
            }
        }

        // Phase 2: Black cells (i + j) % 2 == 1
        #pragma omp parallel for schedule(static)
        for (int i = 1; i < H - 1; ++i) {
            int j_start = 1 + (i % 2);
            for (int j = j_start; j < W - 1; j += 2) {
                u_kp1[static_cast<long int>(i) * W + j] =
                    static_cast<float>(problem.eval(j, i));
            }
        }

        mse = 0.0f;
        #pragma omp parallel for schedule(static) reduction(+:mse)
        for (long int idx = 0; idx < tam_imag; ++idx) {
            float diff = u_kp1[idx] - u_kp0[idx];
            mse += diff * diff;
        }
        mse /= static_cast<float>(tam_imag);

        if (k % 5000 == 0) {
            std::printf("\niter: %d, mse: %.10f", k, mse);
        }

        #pragma omp parallel for schedule(static)
        for (int i = 1; i < H - 1; ++i) {
            for (int j = 1; j < W - 1; ++j) {
                long int idx = static_cast<long int>(i) * W + j;
                u_kp0[idx] = u_kp1[idx];
            }
        }
    }

    std::printf("\nNúmero de Iteraciones: %d, mse: %e", k, mse);
    return grid;
}
