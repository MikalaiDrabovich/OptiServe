#pragma once
#include "optiserve_core.h"

namespace optiserve {

    class IScheduler {
    public:
        virtual ~IScheduler() = default;

        // Interface for the Lookahead Logic
        // To be defined by the Scheduler Engineer
    };
}
