#pragma once
#include "optiserve_core.h"
#include <future>

namespace optiserve {

    class IMemoryBackend {
    public:
        virtual ~IMemoryBackend() = default;

        // The critical "Async Fetch" command
        // Returns a future that resolves when the page is safely in HBM
        virtual std::future<void> prefetch_page(Page* page) = 0;

        // Evict a page from HBM to Optical SSD to free up space
        virtual void evict_page(Page* page) = 0;

        // Allocate a new empty page in the requested tier
        virtual Page* allocate_page(MemoryTier tier) = 0;
    };
}
