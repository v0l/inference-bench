extern "C" __global__ void __launch_bounds__(256) swiglu(const float* gate_up, float* out) {
    constexpr int WIDTH = 3072;
    gate_up += (size_t)blockIdx.y * 2 * WIDTH;
    out += (size_t)blockIdx.y * WIDTH;
    const bool aligned = (((size_t)gate_up & 15) | ((size_t)out & 7)) == 0;
    if (aligned) {
        for (int vj = blockIdx.x * blockDim.x + threadIdx.x; vj < WIDTH / 2; vj += gridDim.x * blockDim.x) {
            alignas(16) float vl_gate_up[4];
            ((float4*)vl_gate_up)[0] = ((const float4*)gate_up)[vj];
            alignas(8) float vs_out[2];
            #pragma unroll
            for (int lane = 0; lane < 2; lane++) {
                float g = vl_gate_up[2 * lane];
                float a = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
                vs_out[lane] = a * vl_gate_up[2 * lane + 1];
            }
            ((float2*)out)[vj] = ((float2*)vs_out)[0];
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < WIDTH; i += gridDim.x * blockDim.x) {
            float g = gate_up[i * 2];
            float a = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
            out[i] = a * gate_up[i * 2 + 1];
        }
    }
}

