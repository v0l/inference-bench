// target Cuda cc=12.0 sms=188 warp=32 threads=1024 smem=101376 grid=65535 graphs=true pdl=true features=[WarpShuffle,CpAsync,Mma16816,Tma,ShaderF16,Fp8Mma,BlockScaledFp4]
// gemm gate_up_f4a_tma block=BlockScaledFp4Mma threads=384 smem=99408
//   Fp4Act { shape: GemmShape { n: 34816, k: 5120, epi: Act, bias: false, act: Silu }, tile: Tile { bm: 256, bn: 128, wm: 4, wn: 2 }, stages: 3, pipe: Tma }
extern "C" __global__ void __launch_bounds__(384, 1) gate_up_f4a_tma(const __grid_constant__ f4a_tmap xq_map, const __grid_constant__ f4a_tmap xs_map, const __grid_constant__ f4a_tmap w_map, const __grid_constant__ f4a_tmap ws_map, const __grid_constant__ f4a_tmap xqh_map, const __grid_constant__ f4a_tmap xsh_map, const unsigned char* s, float* out, bf16_t* oh, bf16_t* ol, int tokens) {
    gemm_f4a_tma<34816, 5120, 256, 128, 4, 2, 3, EPI_ACT, 40, 232, 2>(&xq_map, &xs_map, &w_map, &ws_map, &xqh_map, &xsh_map, s, out, oh, ol, tokens);
}

