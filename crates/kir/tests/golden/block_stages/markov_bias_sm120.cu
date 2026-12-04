extern "C" __global__ void __launch_bounds__(128) markov_bias(float* logits, const int* prev, const float* embed, const float* head) {
    constexpr int VOCAB = 512;
    constexpr int RANK = 32;
    const int row = blockIdx.y;
    const float* e = embed + (size_t)prev[row] * RANK;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < VOCAB; v += gridDim.x * blockDim.x) {
        const float* hv = head + (size_t)v * RANK;
        float acc = 0.0f;
        for (int r = 0; r < RANK; r++) acc += hv[r] * e[r];
        logits[(size_t)row * VOCAB + v] += acc;
    }
}

