#ifndef OPTIMIZER_JACOBI_SEQ_H
#define OPTIMIZER_JACOBI_SEQ_H

#include "optimizer/Optimizer.h"

class JacobiSeq : public Optimizer {
public:
    cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg) override;
};

#endif // OPTIMIZER_JACOBI_SEQ_H
