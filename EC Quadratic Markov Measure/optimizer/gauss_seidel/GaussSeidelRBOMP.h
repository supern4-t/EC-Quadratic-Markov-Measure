#ifndef OPTIMIZER_GAUSS_SEIDEL_RB_OMP_H
#define OPTIMIZER_GAUSS_SEIDEL_RB_OMP_H

#include "optimizer/Optimizer.h"

class GaussSeidelRBOMP : public Optimizer {
public:
    cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg) override;
};

#endif // OPTIMIZER_GAUSS_SEIDEL_RB_OMP_H
