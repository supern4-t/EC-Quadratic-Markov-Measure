#ifndef OPTIMIZER_GAUSS_SEIDEL_RB_CUDA_H
#define OPTIMIZER_GAUSS_SEIDEL_RB_CUDA_H

#include "optimizer/Optimizer.h"

class GaussSeidelRBCuda : public Optimizer {
public:
    cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg) override;
};

#endif // OPTIMIZER_GAUSS_SEIDEL_RB_CUDA_H
