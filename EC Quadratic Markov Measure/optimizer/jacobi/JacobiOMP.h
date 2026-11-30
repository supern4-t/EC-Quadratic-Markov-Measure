#ifndef OPTIMIZER_JACOBI_OMP_H
#define OPTIMIZER_JACOBI_OMP_H

#include "optimizer/Optimizer.h"

class JacobiOMP : public Optimizer {
public:
    cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg) override;
};

#endif // OPTIMIZER_JACOBI_OMP_H
