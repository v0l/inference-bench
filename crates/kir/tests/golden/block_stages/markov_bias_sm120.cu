extern "C" __global__ void __launch_bounds__(128) markov_bias(const float* logits, float* biased, const int* prev, const float* embed, const float* head, int rows, int stride) {
    constexpr int VOCAB = 512;
    constexpr int RANK = 32;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < VOCAB; v += gridDim.x * blockDim.x) {
        const float* hv = head + (size_t)v * RANK;
        for (int row = 0; row < rows; row++) {
            const float* e = embed + (size_t)prev[row] * RANK;
            float acc = 0.0f;
            for (int r = 0; r < RANK; r++) acc += hv[r] * e[r];
            biased[(size_t)row * VOCAB + v] = logits[(size_t)row * stride * VOCAB + v] + acc;
        }
    }
}

