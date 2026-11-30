#ifndef OPTIMIZER_GAUSS_SEIDEL_SEQ_H
#define OPTIMIZER_GAUSS_SEIDEL_SEQ_H

#include "optimizer/Optimizer.h"

class GaussSeidelSeq : public Optimizer {
public:
    cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg) override;
};

#endif // OPTIMIZER_GAUSS_SEIDEL_SEQ_H
