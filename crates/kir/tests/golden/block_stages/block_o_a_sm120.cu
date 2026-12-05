extern "C" __global__ void __launch_bounds__(128) block_o_a(const float* x, const float* w, float* y) {
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const float* xv = x + (size_t)row * 256 + (size_t)h * 128 + 0;
    const float* wv = w + (size_t)h * 4096 + 0;
    for (int o = blockIdx.z * (blockDim.x >> 5) + (threadIdx.x >> 5); o < 32; o += gridDim.z * (blockDim.x >> 5)) {
        const float* wo = wv + (size_t)o * 128;
        float acc = 0.0f;
        for (int i = lane; i < 128; i += 32) acc += xv[i] * wo[i];
        for (int s = 16; s > 0; s >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, s);
        if (lane == 0) {
            y[(size_t)row * 64 + (size_t)h * 32 + 0 + o] = acc;
    }
    }
}

