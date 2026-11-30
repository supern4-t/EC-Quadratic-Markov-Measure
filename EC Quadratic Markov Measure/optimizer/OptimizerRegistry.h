#ifndef OPTIMIZER_REGISTRY_H
#define OPTIMIZER_REGISTRY_H

#include "optimizer/Optimizer.h"
#include "shared/registry.h"
#include "shared/types.h"

using OptimizerRegistry = Registry<OptimizationStrategy, Optimizer>;

#endif // OPTIMIZER_REGISTRY_H
