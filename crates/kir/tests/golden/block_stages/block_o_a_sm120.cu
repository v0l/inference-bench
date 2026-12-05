extern "C" __global__ void __launch_bounds__(128) block_o_a(const float* x, const float* w, float* y) {
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const float* xv = x + (size_t)row * 256 + (size_t)h * 128 + 0;
    const float* wv = w + (size_t)h * 4096 + 0;
    for (int o = threadIdx.x; o < 32; o += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < 128; i++) acc += xv[i] * wv[(size_t)i * 1 + (size_t)o * 128];
        y[(size_t)row * 64 + (size_t)h * 32 + 0 + o] = acc;
    }
}

