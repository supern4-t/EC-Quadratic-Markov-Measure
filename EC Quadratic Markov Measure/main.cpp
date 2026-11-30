#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

#include "optimizer/Optimizer.h"
#include "optimizer/OptimizerRegistry.h"
#include "problem/Problem.h"
#include "problem/ProblemRegistry.h"
#include "shared/types.h"

namespace {

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " --problem <name> --optimizer <name> [options]\n\n"
              << "Options:\n"
              << "  --problem <name>     Problem to solve\n"
              << "  --optimizer <name>   Optimization strategy\n"
              << "  --max-iter <N>       Maximum iterations (default: 50000)\n"
              << "  --tol <val>          Convergence tolerance (default: 1e-6)\n"
              << "  --no-display         Skip OpenCV display window (useful for benchmarks/tests)\n"
              << "  --help               Show this help message\n\n";

    std::cout << "Registered problems:\n";
    auto probKeys = ProblemRegistry::instance().keys();
    if (probKeys.empty()) {
        std::cout << "  (none)\n";
    } else {
        for (const auto& k : probKeys) {
            std::cout << "  " << problemTypeToString(k) << "\n";
        }
    }

    std::cout << "\nRegistered optimizers:\n";
    auto optKeys = OptimizerRegistry::instance().keys();
    if (optKeys.empty()) {
        std::cout << "  (none)\n";
    } else {
        for (const auto& k : optKeys) {
            std::cout << "  " << optimizationStrategyToString(k) << "\n";
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string problemStr;
    std::string optimizerStr;
    SolverConfig cfg;
    bool noDisplay = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--problem" && i + 1 < argc) {
            problemStr = argv[++i];
        } else if (arg == "--optimizer" && i + 1 < argc) {
            optimizerStr = argv[++i];
        } else if (arg == "--max-iter" && i + 1 < argc) {
            cfg.maxIter = std::stoi(argv[++i]);
        } else if (arg == "--tol" && i + 1 < argc) {
            cfg.tol = std::stof(argv[++i]);
        } else if (arg == "--no-display") {
            noDisplay = true;
        } else {
            std::cerr << "Error: Unknown or incomplete argument '" << arg << "'.\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    if (problemStr.empty() || optimizerStr.empty()) {
        std::cerr << "Error: Both --problem and --optimizer are required.\n";
        printUsage(argv[0]);
        return 1;
    }

    auto probType = stringToProblemType(problemStr);
    if (!probType.has_value()) {
        std::cerr << "Error: Unknown problem '" << problemStr << "'.\n";
        return 1;
    }

    auto optStrat = stringToOptimizationStrategy(optimizerStr);
    if (!optStrat.has_value()) {
        std::cerr << "Error: Unknown optimizer '" << optimizerStr << "'.\n";
        return 1;
    }

    auto problem = ProblemRegistry::instance().create(*probType);
    if (!problem) {
        std::cerr << "Error: Problem '" << problemStr << "' is not registered.\n";
        return 1;
    }

    auto optimizer = OptimizerRegistry::instance().create(*optStrat);
    if (!optimizer) {
        std::cerr << "Error: Optimizer '" << optimizerStr << "' is not registered.\n";
        return 1;
    }

    try {
        problem->promptUser();
        problem->applyBoundaryConditions();

        auto t_ini = std::chrono::high_resolution_clock::now();
        optimizer->run(problem->getGrid(), *problem, cfg);
        auto t_fin = std::chrono::high_resolution_clock::now();

        auto proc_time = std::chrono::duration_cast<std::chrono::duration<double>>(t_fin - t_ini);
        std::printf("\nTiempo de procesamiento: %lf segundos.\n", proc_time.count());

        if (!noDisplay) {
            problem->displayResult();
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
