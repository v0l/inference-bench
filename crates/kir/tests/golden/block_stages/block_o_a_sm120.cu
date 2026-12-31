extern "C" __global__ void __launch_bounds__(128) block_o_a(const float* x, const float* w, float* y) {
    constexpr int ROWS = 8;
    const int h = blockIdx.x;
    const int first = blockIdx.y;
    if (first % ROWS) return;
    const int rows = gridDim.y - first < ROWS ? gridDim.y - first : ROWS;
    const int lane = threadIdx.x & 31;
    const float* xv = x + (size_t)first * 256 + (size_t)h * 128 + 0;
    const float* wv = w + (size_t)h * 4096 + 0;
    for (int o = blockIdx.z * (blockDim.x >> 5) + (threadIdx.x >> 5); o < 32; o += gridDim.z * (blockDim.x >> 5)) {
        const float* wo = wv + (size_t)o * 128;
        float sums[ROWS] = {};
        if (rows == 1) {
            for (int i = lane; i < 128; i += 32) sums[0] += xv[i] * wo[i];
        } else {
            for (int i = lane; i < 128; i += 32) {
                const float wi = wo[i];
#pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    if (r < rows) sums[r] += xv[(size_t)r * 256 + i] * wi;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            if (r >= rows) break;
            const int row = first + r;
            float acc = sums[r];
            for (int s = 16; s > 0; s >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, s);
            if (lane == 0) {
            y[(size_t)row * 64 + (size_t)h * 32 + 0 + o] = acc;
    }
        }
    }
}

