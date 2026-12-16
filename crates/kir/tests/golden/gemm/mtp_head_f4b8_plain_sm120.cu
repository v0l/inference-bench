// target Cuda cc=12.0 sms=188 warp=32 threads=1024 smem=101376 grid=65535 graphs=true pdl=true features=[WarpShuffle,CpAsync,Mma16816,Tma,ShaderF16,Fp8Mma,BlockScaledFp4]
// gemm mtp_head_f4b8_plain block=BatchRowsMma threads=128 smem=12288
//   Batch { shape: GemmShape { n: 248320, k: 5120, epi: Store, bias: false, act: Silu }, wf: Fp4, batch: BatchShape { tokens: 8, warps: 4, stages: 3, mj: 2 }, blocks_per_sm: 4, split: false, ahead: 2 }
extern "C" __global__ void __launch_bounds__(128, 4) mtp_head_f4b8_plain(const void* w, const unsigned char* s, const bf16_t* xh, const bf16_t* xl, float* out, bf16_t* oh, bf16_t* ol, float* part, int tokens, int splits) {
    gemv_f4b<248320, 5120, EPI_STORE, 1, 4, 3, 2, false, 2>(w, s, xh, xl, out, oh, ol, part, tokens, splits);
}

