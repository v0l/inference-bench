__device__ __forceinline__ float kir_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ float kir_block_sum(float v, float* scratch) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = (blockDim.x + 31) >> 5;
    v = kir_warp_sum(v);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < warps; i++) r += scratch[i];
    return r;
}

extern "C" __global__ void __launch_bounds__(1024) rmsnorm(const float* x, const float* weight, float* out) {
    constexpr int WIDTH = 1024;
    __shared__ float scratch[32];
    x += (size_t)blockIdx.x * WIDTH;
    out += (size_t)blockIdx.x * WIDTH;
    const bool aligned = (((size_t)x & 15) | ((size_t)weight & 15) | ((size_t)out & 15)) == 0;
    alignas(16) float kr_x[1][4];
    float ss = 0.0f;
    if (aligned) {
        #pragma unroll
        for (int vr = 0; vr < 1; vr++) {
            int vj = threadIdx.x + vr * 1024;
            if (vj >= WIDTH / 4) break;
            alignas(16) float vl_x[4];
            ((float4*)vl_x)[0] = ((const float4*)x)[vj];
            ((float4*)kr_x[vr])[0] = ((float4*)vl_x)[0];
            #pragma unroll
            for (int lane = 0; lane < 4; lane++) {
                ss += vl_x[lane] * vl_x[lane];
            }
        }
    } else {
        for (int vj = threadIdx.x; vj < WIDTH / 4; vj += blockDim.x) {
            #pragma unroll
            for (int lane = 0; lane < 4; lane++) {
                int i = 4 * vj + lane;
                ss += x[i] * x[i];
            }
        }
    }
    float inv = rsqrtf(kir_block_sum(ss, scratch) / WIDTH + 1e-6f);
    if (aligned) {
        #pragma unroll
        for (int vr = 0; vr < 1; vr++) {
            int vj = threadIdx.x + vr * 1024;
            if (vj >= WIDTH / 4) break;
            alignas(16) float vl_x[4];
            ((float4*)vl_x)[0] = ((float4*)kr_x[vr])[0];
            alignas(16) float vl_weight[4];
            ((float4*)vl_weight)[0] = ((const float4*)weight)[vj];
            alignas(16) float vs_out[4];
            #pragma unroll
            for (int lane = 0; lane < 4; lane++) {
                vs_out[lane] = vl_weight[lane] * (vl_x[lane] * inv);
            }
            ((float4*)out)[vj] = ((float4*)vs_out)[0];
        }
    } else {
        for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) out[i] = weight[i] * (x[i] * inv);
    }
}

