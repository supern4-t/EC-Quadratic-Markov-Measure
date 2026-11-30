#include "problem/ec_quadratic/ECQuadraticMarkov.h"

#include <memory>
#include <stdexcept>

#include "problem/ProblemRegistry.h"
#include "shared/types.h"

namespace {

const bool registered = []() {
    ProblemRegistry::instance().registerFactory(
        ProblemType::ECQuadraticMarkov,
        []() { return std::make_unique<ECQuadraticMarkov>(); });
    return true;
}();

} // namespace

double ECQuadraticMarkov::eval(int /*x*/, int /*y*/) {
    throw std::runtime_error("ECQuadraticMarkov not implemented");
}

cv::Mat& ECQuadraticMarkov::getGrid() {
    throw std::runtime_error("ECQuadraticMarkov not implemented");
}

void ECQuadraticMarkov::applyBoundaryConditions() {
    throw std::runtime_error("ECQuadraticMarkov not implemented");
}

void ECQuadraticMarkov::promptUser() {
    throw std::runtime_error("ECQuadraticMarkov not implemented");
}

void ECQuadraticMarkov::displayResult() {
    throw std::runtime_error("ECQuadraticMarkov not implemented");
}
