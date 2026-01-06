# 2026-era Hardware Specs

# Bandwidth (Bytes per second)
HBM_BANDWIDTH = 3000 * 1024**3  # 3 TB/s (H100/H200 tier)
OPTICAL_BANDWIDTH = 128 * 1024**3 # 128 GB/s (PCIe Gen6 / Optical CXL)
SSD_BANDWIDTH = 14 * 1024**3    # 14 GB/s (PCIe Gen5 NVMe)

# Latency (seconds)
HBM_LATENCY = 0.000_000_1       # 100ns (negligible)
OPTICAL_LATENCY = 0.000_000_2   # 200ns (CXL roundtrip)
SSD_LATENCY = 0.000_015_0       # 15us (NVMe Flash read)

# Model Specs (Llama-3-70B scale)
# 16 tokens * (Number of Layers * Hidden Dim * 2 for FP16) / Num Heads ... 
# Roughly 32KB per 16 tokens of KV cache for a large model block
KV_CACHE_PAGE_SIZE = 16 * 1024 * 2 # 32 KB per block
GPU_COMPUTE_TIME_PER_PAGE = 0.020   # 20ms to process/generate tokens for one block
