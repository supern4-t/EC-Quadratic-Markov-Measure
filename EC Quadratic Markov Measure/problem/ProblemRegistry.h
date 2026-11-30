#ifndef PROBLEM_REGISTRY_H
#define PROBLEM_REGISTRY_H

#include "problem/Problem.h"
#include "shared/registry.h"
#include "shared/types.h"

using ProblemRegistry = Registry<ProblemType, Problem>;

#endif // PROBLEM_REGISTRY_H
