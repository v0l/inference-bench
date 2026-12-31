extern "C" __global__ void __launch_bounds__(128) confidence_head(const float* x, const int* prev, const float* embed, const float* proj, float* conf, int stride) {
    constexpr int H = 64;
    constexpr int RANK = 8;
    __shared__ float scratch[32];
    const int row = blockIdx.y;
    const float* e = embed + (size_t)prev[row] * RANK;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) acc += x[(size_t)row * stride * H + i] * proj[i];
    for (int i = threadIdx.x; i < RANK; i += blockDim.x) acc += e[i] * proj[H + i];
    const float total = kir_block_sum(acc, scratch);
    if (threadIdx.x == 0) conf[row] = total;
}

