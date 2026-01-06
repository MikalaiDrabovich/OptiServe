import asyncio
import time
from config import *

class OpticalSimulation:
    def __init__(self, lookahead_pages=0):
        self.lookahead_pages = lookahead_pages
        self.hbm_buffer = set()
        self.total_pages_needed = 100
        self.pages_consumed = 0
        self.stall_time = 0
        self.total_time = 0
        self.prefetch_queue = asyncio.Queue()
        self.pending_prefetches = set()

    async def producer_optical_link(self):
        """Simulates the SSD -> Optical -> HBM path."""
        while self.pages_consumed < self.total_pages_needed:
            page_id = await self.prefetch_queue.get()
            
            # 1. SSD Latency (Flash seek)
            await asyncio.sleep(SSD_LATENCY)
            
            # 2. Transfer Time (Bandwidth limited)
            transfer_time = KV_CACHE_PAGE_SIZE / OPTICAL_BANDWIDTH
            await asyncio.sleep(transfer_time)
            
            # 3. Deliver to HBM
            self.hbm_buffer.add(page_id)
            if page_id in self.pending_prefetches:
                self.pending_prefetches.remove(page_id)
            
            self.prefetch_queue.task_done()

    async def consumer_gpu(self):
        """Simulates the GPU consuming KV cache pages."""
        start_time = time.time()
        
        for page_id in range(self.total_pages_needed):
            # Speculative Lookahead: Issue prefetches for future pages
            for i in range(1, self.lookahead_pages + 1):
                future_id = page_id + i
                if future_id < self.total_pages_needed and \
                   future_id not in self.hbm_buffer and \
                   future_id not in self.pending_prefetches:
                    self.pending_prefetches.add(future_id)
                    await self.prefetch_queue.put(future_id)

            # Check if current page is ready
            # In demand paging (lookahead=0), we might need to issue it now
            if page_id not in self.hbm_buffer:
                if page_id not in self.pending_prefetches:
                    await self.prefetch_queue.put(page_id)
                    self.pending_prefetches.add(page_id)
                
                # STALL: Wait for page to arrive
                stall_start = time.time()
                while page_id not in self.hbm_buffer:
                    await asyncio.sleep(0.0001) # Poll arrival
                self.stall_time += (time.time() - stall_start)

            # GPU Work: Consume the page (Compute time)
            await asyncio.sleep(GPU_COMPUTE_TIME_PER_PAGE)
            self.pages_consumed += 1
            
        self.total_time = time.time() - start_time

    async def run(self):
        # Pre-load some pages if necessary (handled by lookahead/init logic)
        producer_task = asyncio.create_task(self.producer_optical_link())
        await self.consumer_gpu()
        producer_task.cancel()

def run_experiment(lookahead, label):
    sim = OpticalSimulation(lookahead_pages=lookahead)
    asyncio.run(sim.run())
    
    gpu_busy_time = sim.pages_consumed * GPU_COMPUTE_TIME_PER_PAGE
    utilization = (gpu_busy_time / (gpu_busy_time + sim.stall_time)) * 100
    
    print(f"--- Experiment: {label} (Lookahead={lookahead}) ---")
    print(f"Total Pages: {sim.total_pages_needed}")
    print(f"Total Stall Time: {sim.stall_time:.4f}s")
    print(f"GPU Utilization: {utilization:.2f}%")
    return utilization

if __name__ == "__main__":
    print("Starting OptiServe Hardware Simulation...\n")
    
    util_a = run_experiment(lookahead=0, label="Standard Demand Paging")
    print("\n")
    util_b = run_experiment(lookahead=5, label="OptiServe Speculative")
    
    print("\n" + "="*50)
    print(f"FINAL REPORT:")
    print(f"With Lookahead=5, we achieved {util_b:.1f}% GPU Utilization.")
    print(f"Without Lookahead, GPU stalled for {100-util_a:.1f}% of the time.")
    print("="*50)
