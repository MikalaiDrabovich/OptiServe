#include "optical_backend.h"
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <atomic>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <cstring>

namespace optiserve {

    struct IOContext {
        Page* page;
        int slot_idx;
        OpticalBackend* backend;
    };

    OpticalBackend::OpticalBackend(const std::string& backing_file, size_t pool_size, size_t page_size, size_t max_hbm_pages)
        : page_size(page_size), max_hbm_pages(max_hbm_pages), running(true) {
        
        // 1. Open backing store
        backing_fd = open(backing_file.c_str(), O_RDWR | O_DIRECT | O_CREAT, 0644);
        if (backing_fd < 0) {
            throw std::runtime_error("Failed to open backing file: " + backing_file);
        }

        // ... (rest of constructor same) ...
        // Initialize io_uring
        if (io_uring_queue_init(256, &ring, 0) < 0) {
            throw std::runtime_error("Failed to initialize io_uring");
        }

        // Allocate Pinned Memory Pool
        if (posix_memalign(&pinned_buffer_pool, 4096, pool_size) != 0) {
            throw std::runtime_error("Failed to allocate memory for pool");
        }

        cudaError_t err = cudaHostRegister(pinned_buffer_pool, pool_size, cudaHostRegisterDefault);
        if (err != cudaSuccess) {
            throw std::runtime_error("cudaHostRegister failed: " + std::string(cudaGetErrorString(err)));
        }

        struct iovec iov;
        iov.iov_base = pinned_buffer_pool;
        iov.iov_len = pool_size;
        if (io_uring_register_buffers(&ring, &iov, 1) < 0) {
            throw std::runtime_error("io_uring_register_buffers failed");
        }

        size_t num_slots = pool_size / page_size;
        for (size_t i = 0; i < num_slots; ++i) {
            buffer_slots.push_back({(char*)pinned_buffer_pool + (i * page_size), false});
        }

        cudaStreamCreate(&transfer_stream);
        completion_worker = std::thread(&OpticalBackend::process_completions, this);
    }

    OpticalBackend::~OpticalBackend() {
        running = false;
        if (completion_worker.joinable()) {
            completion_worker.join();
        }
        
        io_uring_queue_exit(&ring);
        cudaHostUnregister(pinned_buffer_pool);
        free(pinned_buffer_pool);
        close(backing_fd);
        cudaStreamDestroy(transfer_stream);
    }

    std::future<void> OpticalBackend::prefetch_page(Page* page) {
        std::lock_guard<std::mutex> lock(fetch_mutex);
        
        auto& promise = pending_fetches[page->page_id];
        std::future<void> future = promise.get_future();

        int slot_idx = get_free_slot();
        if (slot_idx < 0) {
            throw std::runtime_error("No free buffer slots in pinned pool");
        }

        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        if (!sqe) {
            throw std::runtime_error("Failed to get io_uring SQE");
        }

        IOContext* ctx = new IOContext{page, slot_idx, this};
        
        uint64_t offset = page->page_id * page_size;
        io_uring_prep_read_fixed(sqe, backing_fd, buffer_slots[slot_idx].ptr, page_size, offset, 0);
        io_uring_sqe_set_data(sqe, ctx);
        
        io_uring_submit(&ring);

        return future;
    }

    void OpticalBackend::process_completions() {
        while (running) {
            struct io_uring_cqe* cqe;
            // Use wait_cqe with a timeout to avoid busy spinning
            struct __kernel_timespec ts = {0, 10000000}; // 10ms
            int ret = io_uring_wait_cqe_timeout(&ring, &cqe, &ts);
            
            if (ret == 0 && cqe) {
                IOContext* ctx = (IOContext*)io_uring_cqe_get_data(cqe);
                
                if (cqe->res < 0) {
                    // Handle case where file is smaller than offset
                    // In a simulation we might need to handle this
                    std::cerr << "io_uring operation failed: " << cqe->res << std::endl;
                } else if (ctx) {
                    // Transfer SSD -> Pinned done. Now Pinned -> GPU
                    cudaMemcpyAsync(ctx->page->device_ptr, ctx->backend->buffer_slots[ctx->slot_idx].ptr, 
                                   page_size, cudaMemcpyHostToDevice, transfer_stream);
                    
                    ctx->page->current_tier = MemoryTier::HBM_HOT;

                    // Sync or use event to fulfillment
                    cudaStreamSynchronize(transfer_stream); 
                    
                    std::lock_guard<std::mutex> lock(fetch_mutex);
                    if (pending_fetches.count(ctx->page->page_id)) {
                        pending_fetches[ctx->page->page_id].set_value();
                        pending_fetches.erase(ctx->page->page_id);
                    }
                    release_slot(ctx->slot_idx);
                    delete ctx;
                }
                io_uring_cqe_seen(&ring, cqe);
            }
        }
    }

    void OpticalBackend::evict_page(Page* page) {
        std::lock_guard<std::mutex> lock(clock_mutex);
        
        Page* victim = page;
        if (!victim) {
            // CLOCK Algorithm: Find a victim
            if (hbm_pages.empty()) return;
            
            size_t start_hand = clock_hand;
            while (true) {
                Page* p = hbm_pages[clock_hand];
                if (!p->is_locked) {
                    victim = p;
                    // Remove from active list
                    hbm_pages.erase(hbm_pages.begin() + clock_hand);
                    if (hbm_pages.empty()) clock_hand = 0;
                    else clock_hand %= hbm_pages.size();
                    break;
                }
                clock_hand = (clock_hand + 1) % hbm_pages.size();
                if (clock_hand == start_hand) return; // No evictable pages
            }
        }

        if (victim->is_dirty) {
            // Prep write to SSD
            int slot_idx = get_free_slot();
            if (slot_idx >= 0) {
                cudaMemcpy(buffer_slots[slot_idx].ptr, victim->device_ptr, page_size, cudaMemcpyDeviceToHost);
                struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                if (sqe) {
                    uint64_t offset = victim->page_id * page_size;
                    io_uring_prep_write_fixed(sqe, backing_fd, buffer_slots[slot_idx].ptr, page_size, offset, 0);
                    // For simplicity, wait for write completion or just fire and forget (assuming no overlapping read)
                    io_uring_submit(&ring);
                    // In a production system, we'd wait for this before marking clean
                }
                release_slot(slot_idx);
            }
        }

        victim->current_tier = MemoryTier::OPTICAL_COLD;
        // Mark as "not in HBM" - in a real system we'd free the device_ptr
    }

    Page* OpticalBackend::allocate_page(MemoryTier tier) {
        if (tier == MemoryTier::HBM_HOT) {
            bool needs_eviction = false;
            {
                std::lock_guard<std::mutex> lock(clock_mutex);
                if (hbm_pages.size() >= max_hbm_pages) {
                    needs_eviction = true;
                }
            }
            if (needs_eviction) {
                evict_page(nullptr); // Use CLOCK to free a slot
            }
        }

        Page* page = new Page();
        static std::atomic<uint64_t> next_id(0);
        page->page_id = next_id++;
        page->current_tier = tier;
        page->is_dirty = false;
        page->is_locked = false;
        
        if (tier == MemoryTier::HBM_HOT) {
            cudaMalloc(&page->device_ptr, page_size);
            std::lock_guard<std::mutex> lock(clock_mutex);
            hbm_pages.push_back(page);
        } else {
            page->device_ptr = nullptr;
        }
        
        return page;
    }

    int OpticalBackend::get_free_slot() {
        for (int i = 0; i < buffer_slots.size(); ++i) {
            if (!buffer_slots[i].busy) {
                buffer_slots[i].busy = true;
                return i;
            }
        }
        return -1;
    }

    void OpticalBackend::release_slot(int slot_idx) {
        if (slot_idx >= 0 && slot_idx < buffer_slots.size()) {
            buffer_slots[slot_idx].busy = false;
        }
    }

}
