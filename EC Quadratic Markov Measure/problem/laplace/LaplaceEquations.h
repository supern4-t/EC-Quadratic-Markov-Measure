#ifndef PROBLEM_LAPLACE_EQUATIONS_H
#define PROBLEM_LAPLACE_EQUATIONS_H

#include <opencv2/core.hpp>
#include "problem/Problem.h"

class LaplaceEquations : public Problem {
public:
    LaplaceEquations(int imageW = 1024, int imageH = 1024);

    ProblemType type() const override { return ProblemType::LaplaceEquations; }
    double eval(int x, int y, int c = 0) override;
    cv::Mat& getGrid() override;
    void applyBoundaryConditions() override;
    void promptUser() override;
    void displayResult() override;

private:
    int imageW_;
    int imageH_;
    cv::Mat heatmap_;

    float temp_1_ = 200.0f, width_pct_1_ = 50.0f;
    float temp_2_ = 200.0f, height_pct_2_ = 50.0f;
    float temp_3_ = 200.0f, width_pct_3_ = 50.0f;
    float temp_4_ = 200.0f, height_pct_4_ = 50.0f;
    bool centered_ = true;
};

#endif // PROBLEM_LAPLACE_EQUATIONS_H
