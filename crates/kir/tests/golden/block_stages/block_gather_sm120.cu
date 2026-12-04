extern "C" __global__ void __launch_bounds__(128) block_gather(const float* tap, float* joined, int first, int slot) {
    constexpr int H = 256;
    constexpr int RING = 21;
    constexpr int TAPS = 3;
    const int row = blockIdx.y;
    const int p = first + row;
    const int pc = p < 0 ? 0 : p;
    for (int t = 0; t < TAPS; t++) {
        const float* in = tap + (((size_t)slot * RING + pc % RING) * TAPS + t) * H;
        for (int d = threadIdx.x; d < H; d += blockDim.x) joined[((size_t)row * TAPS + t) * H + d] = in[d];
    }
}

