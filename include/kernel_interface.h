#include "kernel_state.h"

namespace optiserve {

    class IAttentionKernel {
    public:
        virtual ~IAttentionKernel() = default;

        // The "Stream" Attention
        // Returns the status of the computation.
        virtual KernelStatus forward_step(
            InferenceRequest* req, 
            AttentionState* state,
            float* query_buffer
        ) = 0;
    };
}
