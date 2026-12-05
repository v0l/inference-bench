extern "C" __global__ void __launch_bounds__(128) block_main_proj(const float* x, const float* w, float* y) {
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const float* xv = x + (size_t)row * 768 + (size_t)h * 0 + 0;
    const float* wv = w + (size_t)h * 0 + 0;
    for (int o = threadIdx.x; o < 256; o += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < 768; i++) acc += xv[i] * wv[(size_t)i * 1 + (size_t)o * 768];
        y[(size_t)row * 256 + (size_t)h * 0 + 0 + o] = acc;
    }
}

