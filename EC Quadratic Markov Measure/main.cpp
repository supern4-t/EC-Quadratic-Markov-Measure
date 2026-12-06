#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "gauss_seidel_rb_kernel.h"
#include "optimizer/Optimizer.h"
#include "optimizer/OptimizerRegistry.h"
#include "problem/Problem.h"
#include "problem/ProblemRegistry.h"
#include "problem/ec_quadratic/ECQuadraticMarkov.h"
#include "shared/types.h"

namespace {

std::string utcTimestampIso() {
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tmUtc{};
#ifdef _WIN32
    gmtime_s(&tmUtc, &t);
#else
    gmtime_r(&t, &tmUtc);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tmUtc);
    return std::string(buf);
}

void appendLogLine(const std::string& logPath, const std::string& msg) {
    if (logPath.empty()) return;
    std::ofstream out(logPath, std::ios::app);
    if (out) {
        out << utcTimestampIso() << " [SOLVER] " << msg << "\n";
    }
}

void printCapabilities() {
#ifdef _OPENMP
    std::cout << "OpenMP: yes\n";
#else
    std::cout << "OpenMP: no\n";
#endif
    int maxThreads = 0;
    bool hasCuda = queryCudaCapabilities(maxThreads);
    std::cout << "CUDA: " << (hasCuda ? "yes" : "no") << "\n";
    std::cout << "CUDA max threads/block: " << maxThreads << "\n";
}

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " --problem <name> --optimizer <name> [options]\n\n"
              << "Options:\n"
              << "  --problem <name>         Problem to solve\n"
              << "  --optimizer <name>       Optimization strategy\n"
              << "  --max-iter <N>           Maximum iterations (default: 50000)\n"
              << "  --tol <val>              Convergence tolerance (default: 1e-6)\n"
              << "  --input <path>           Input image path (non-interactive for ec-quadratic-markov)\n"
              << "  --output <path>          Output image path\n"
              << "  --lambda <val>           Smoothing weight lambda (default: 1.0)\n"
              << "  --neighborhood <4|8>     Neighborhood type: 4 or 8 (default: 4)\n"
              << "  --threads <N>            OpenMP thread count (0 = default)\n"
              << "  --cuda-block-x <N>       CUDA block X dimension (default: 32)\n"
              << "  --cuda-block-y <N>       CUDA block Y dimension (default: 32)\n"
              << "  --stop-when-converged    Stop early when MSE <= tol (default)\n"
              << "  --fixed-iterations       Run all max-iter steps without early stopping\n"
              << "  --csv <path>             Append timing row to CSV file\n"
              << "  --overwrite-csv          Overwrite CSV file with fresh header\n"
              << "  --log <path>             Append timestamped log line\n"
              << "  --run-id <id>            Run identifier for CSV\n"
              << "  --experiment-id <id>     Experiment identifier for CSV\n"
              << "  --repeat-index <N>       Repeat index for CSV\n"
              << "  --no-display             Skip OpenCV display window\n"
              << "  --list-capabilities      Print OpenMP/CUDA capabilities and exit\n"
              << "  --help                   Show this help message\n\n";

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

    std::string inputPath;
    std::string outputPath;
    float lambda = 1.0f;
    int neighborhood = 4;

    std::string csvPath;
    bool overwriteCsv = false;
    std::string logPath;
    std::string runId;
    std::string experimentId;
    int repeatIndex = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--list-capabilities") {
            printCapabilities();
            return 0;
        } else if (arg == "--problem" && i + 1 < argc) {
            problemStr = argv[++i];
        } else if (arg == "--optimizer" && i + 1 < argc) {
            optimizerStr = argv[++i];
        } else if (arg == "--max-iter" && i + 1 < argc) {
            cfg.maxIter = std::stoi(argv[++i]);
        } else if (arg == "--tol" && i + 1 < argc) {
            cfg.tol = std::stof(argv[++i]);
        } else if (arg == "--input" && i + 1 < argc) {
            inputPath = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            outputPath = argv[++i];
        } else if (arg == "--lambda" && i + 1 < argc) {
            lambda = std::stof(argv[++i]);
        } else if (arg == "--neighborhood" && i + 1 < argc) {
            neighborhood = std::stoi(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            cfg.threads = std::stoi(argv[++i]);
        } else if (arg == "--cuda-block-x" && i + 1 < argc) {
            cfg.cudaBlockX = std::stoi(argv[++i]);
        } else if (arg == "--cuda-block-y" && i + 1 < argc) {
            cfg.cudaBlockY = std::stoi(argv[++i]);
        } else if (arg == "--stop-when-converged") {
            cfg.stopWhenConverged = true;
        } else if (arg == "--fixed-iterations") {
            cfg.stopWhenConverged = false;
        } else if (arg == "--csv" && i + 1 < argc) {
            csvPath = argv[++i];
        } else if (arg == "--overwrite-csv") {
            overwriteCsv = true;
        } else if (arg == "--log" && i + 1 < argc) {
            logPath = argv[++i];
        } else if (arg == "--run-id" && i + 1 < argc) {
            runId = argv[++i];
        } else if (arg == "--experiment-id" && i + 1 < argc) {
            experimentId = argv[++i];
        } else if (arg == "--repeat-index" && i + 1 < argc) {
            repeatIndex = std::stoi(argv[++i]);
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
        if (!inputPath.empty() && problem->type() == ProblemType::ECQuadraticMarkov) {
            static_cast<ECQuadraticMarkov&>(*problem).configure(inputPath, lambda, neighborhood);
        } else {
            problem->promptUser();
        }
        problem->applyBoundaryConditions();

        auto t_ini = std::chrono::high_resolution_clock::now();
        optimizer->run(problem->getGrid(), *problem, cfg);
        auto t_fin = std::chrono::high_resolution_clock::now();

        auto proc_sec = std::chrono::duration_cast<std::chrono::duration<double>>(t_fin - t_ini);
        double elapsed_ms = proc_sec.count() * 1000.0;
        std::printf("\nTiempo de procesamiento: %lf segundos.\n", proc_sec.count());

        if (!outputPath.empty()) {
            problem->saveResult(outputPath);
        }
        if (!noDisplay) {
            problem->displayResult();
        }

        const cv::Mat& grid = problem->getGrid();
        appendLogLine(
            logPath,
            "run_id=" + runId +
            " experiment_id=" + experimentId +
            " problem=" + problemStr +
            " optimizer=" + optimizerStr +
            " iters=" + std::to_string(optimizer->lastIterations()) +
            " mse=" + std::to_string(optimizer->lastMse()) +
            " elapsed_ms=" + std::to_string(elapsed_ms));

        if (!csvPath.empty()) {
            bool writeHeader = overwriteCsv || !std::filesystem::exists(csvPath) ||
                               std::filesystem::file_size(csvPath) == 0;
            std::ofstream csv(csvPath, overwriteCsv ? std::ios::trunc : std::ios::app);
            if (!csv) {
                throw std::runtime_error("No se pudo abrir CSV: " + csvPath);
            }
            if (writeHeader) {
                csv << "timestamp_utc,run_id,experiment_id,repeat,problem,optimizer,"
                       "threads,block_x,block_y,lambda,neighborhood,max_iter,tol,"
                       "stop_when_converged,iterations_run,final_mse,elapsed_ms,"
                       "image_w,image_h,channels,input_path,output_path\n";
            }
            csv << utcTimestampIso() << ","
                << runId << ","
                << experimentId << ","
                << repeatIndex << ","
                << problemStr << ","
                << optimizerStr << ","
                << cfg.threads << ","
                << cfg.cudaBlockX << ","
                << cfg.cudaBlockY << ","
                << lambda << ","
                << neighborhood << ","
                << cfg.maxIter << ","
                << cfg.tol << ","
                << (cfg.stopWhenConverged ? 1 : 0) << ","
                << optimizer->lastIterations() << ","
                << optimizer->lastMse() << ","
                << elapsed_ms << ","
                << grid.cols << ","
                << grid.rows << ","
                << grid.channels() << ","
                << "\"" << inputPath << "\","
                << "\"" << outputPath << "\"\n";
        }
    } catch (const std::exception& ex) {
        appendLogLine(logPath, std::string("ERROR: ") + ex.what());
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
