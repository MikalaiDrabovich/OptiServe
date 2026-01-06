#pragma once
#include <vector>
#include <cstdint>

namespace optiserve {

    enum class KernelStatus {
        COMPLETED,
        WAITING_FOR_IO,
        ERROR
    };

    struct AttentionState {
        float* partial_out;     // The running output accumulator (O)
        float* partial_lse;     // The running Log-Sum-Exp (L) for softmax normalization
        float* partial_max;     // The running maximum value (m) for numerical stability
        int blocks_processed;   // How many blocks we have finished
        
        // Tracking missing data
        std::vector<uint64_t> missing_pages; 
    };

}
