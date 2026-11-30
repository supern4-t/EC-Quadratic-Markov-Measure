#ifndef OPTIMIZER_JACOBI_CUDA_H
#define OPTIMIZER_JACOBI_CUDA_H

#include "optimizer/Optimizer.h"

class JacobiCuda : public Optimizer {
public:
    cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg) override;
};

#endif // OPTIMIZER_JACOBI_CUDA_H
