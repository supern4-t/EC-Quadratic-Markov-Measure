#ifndef PROBLEM_EC_QUADRATIC_MARKOV_H
#define PROBLEM_EC_QUADRATIC_MARKOV_H

#include <string>
#include <opencv2/core.hpp>
#include "problem/Problem.h"

class ECQuadraticMarkov : public Problem {
public:
    ProblemType type() const override { return ProblemType::ECQuadraticMarkov; }
    int channels() const override { return noisy_image_.empty() ? 3 : noisy_image_.channels(); }

    double eval(int x, int y, int c = 0) override;
    cv::Mat& getGrid() override;
    void applyBoundaryConditions() override;
    void promptUser() override;
    void displayResult() override;
    void saveResult(const std::string& path) override;

    void configure(const std::string& inputPath, float lambda, int neighborhood);

    float getLambda() const { return lambda_; }
    int getNeighborhood() const { return neighborhood_; }
    const cv::Mat& getNoisyGrid() const { return noisy_image_; }

private:
    void loadImage();

    float lambda_ = 1.0f;
    int neighborhood_ = 4; // 4-vecindad (rho = 1) or 8-vecindad (rho = sqrt(2))
    std::string image_path_;
    cv::Mat noisy_image_;    // g (observed noisy image, CV_32FC3)
    cv::Mat denoised_image_; // f (working smoothed image, CV_32FC3)
};

#endif // PROBLEM_EC_QUADRATIC_MARKOV_H
