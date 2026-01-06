#pragma once
#include "../../include/memory_backend.h"
#include <liburing.h>
#include <cuda_runtime.h>
#include <unordered_map>
#include <mutex>
#include <thread>
#include <atomic>
#include <vector>

namespace optiserve {

    class OpticalBackend : public IMemoryBackend {
    public:
        OpticalBackend(const std::string& backing_file, size_t pool_size, size_t page_size, size_t max_hbm_pages);
        virtual ~OpticalBackend();

        // IMemoryBackend interface
        std::future<void> prefetch_page(Page* page) override;
        void evict_page(Page* page) override;
        Page* allocate_page(MemoryTier tier) override;

    private:
        void process_completions();

        struct io_uring ring;
        void* pinned_buffer_pool;
        size_t page_size;
        size_t max_hbm_pages;
        int backing_fd;

        cudaStream_t transfer_stream;
        
        std::unordered_map<uint64_t, std::promise<void>> pending_fetches;
        std::mutex fetch_mutex;

        std::thread completion_worker;
        std::atomic<bool> running;

        // Simple CLOCK algorithm state
        std::vector<Page*> hbm_pages;
        size_t clock_hand = 0;
        std::mutex clock_mutex;

        // Map to manage pinned buffer slots
        // In a real system, we'd have a proper allocator for pinned_buffer_pool
        struct Slot {
            void* ptr;
            bool busy;
        };
        std::vector<Slot> buffer_slots;
        int get_free_slot();
        void release_slot(int slot_idx);
    };

}
