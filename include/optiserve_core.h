#pragma once
#include <cstdint>
#include <vector>

namespace optiserve {

    // Tier definitions for our hardware topology
    enum class MemoryTier {
        HBM_HOT,        // Tier 1: GPU High Bandwidth Memory
        HOST_WARM,      // Tier 2: Host RAM (CXL/PCIe)
        OPTICAL_COLD    // Tier 3: Optical Interconnect / NVMe Array
    };

    // A "Page" is the atomic unit of transfer (e.g., 16 tokens of KV Cache)
    struct Page {
        uint64_t page_id;
        MemoryTier current_tier;
        void* device_ptr;      // Pointer to HBM (if resident)
        void* host_ptr;        // Pointer to Host/Mapped File (if evicted)
        bool is_dirty;         // True if new tokens were written and need syncing to SSD
        bool is_locked;        // True if currently being used by a Kernel
    };

    // The Request Object passed from Python to C++
    struct InferenceRequest {
        uint64_t request_id;
        std::vector<int32_t> prompt_tokens;
        std::vector<Page*> block_table; // Virtual Memory Map
        int priority;                   // 0 = Interactive, 1 = Batch
    };
}
