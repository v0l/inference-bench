extern "C" __global__ void __launch_bounds__(128) hyper_tap(const float* streams, float* tap, const int* pos, int layer, int pos_step, int row_step, const int* slots, int slot_base) {
    constexpr int N = 2;
    constexpr int H = 64;
    constexpr int WINDOW = 16;
    constexpr int TAPS = 3;
    const int row = blockIdx.y;
    if (layer < 0) return;
    if (row_step != 0 && row + WINDOW < (int)gridDim.y) return;
    const int p = pos[row * pos_step] + row * row_step;
    const int slot = slots[row] + slot_base;
    float* out = tap + (((size_t)slot * WINDOW + p % WINDOW) * TAPS + layer) * H;
    const float* in = streams + (size_t)row * N * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < N; k++) acc += in[k * H + d];
        out[d] = acc / N;
    }
}

