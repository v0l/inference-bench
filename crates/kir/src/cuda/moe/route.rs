use super::prim;
use crate::cuda::attention::prim::{Reduce, block_reduce, warp_reduce};

fn logits_norm(split: bool) -> String {
    let store = if split {
        "        float inv = rsqrtf(total / HIDDEN + EPS);
        for (int i = tid; i < HIDDEN; i += 256) {
            float v = xr[i] * inv;
            xs[j * HIDDEN + i] = v * ln[i];
            if (blockIdx.x == 0) xn[(size_t)t * HIDDEN + i] = v * xn_ln[i];
        }
"
    } else {
        "        float inv = MOE_INPUT_NORM ? rsqrtf(total / HIDDEN + EPS) : 1.0f;
        for (int i = tid; i < HIDDEN; i += 256) {
            float v = MOE_INPUT_NORM ? xr[i] * inv * ln[i] : xr[i];
            xs[j * HIDDEN + i] = v;
            if (blockIdx.x == 0) xn[(size_t)t * HIDDEN + i] = v;
        }
"
    };
    format!(
        r##"    extern __shared__ __align__(16) float xs[];
    __shared__ float red[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int t0 = blockIdx.y * MOE_LOGIT_TOKENS;
    int live = min(MOE_LOGIT_TOKENS, n - t0);
    if (blockIdx.x * {warps} * PER_WARP > MOE_E) return;
    for (int j = 0; j < live; j++) {{
        int t = t0 + j;
        const float* xr = x + (size_t)t * HIDDEN;
        float ss = 0.0f;
        for (int i = tid * 4; i < HIDDEN; i += 1024) {{
            float4 v = *(const float4*)(xr + i);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }}
        float total = {total};
{store}    }}
    __syncthreads();
"##,
        total = block_reduce(Reduce::Sum, "ss", "red"),
        warps = crate::moe::EXPERT_WARPS,
    )
}

fn logits_dot() -> String {
    format!(
        r##"    constexpr int AHEAD = 2 * MOE_LOGIT_PER_WARP / PER_WARP;
    float a[PER_WARP][TOKENS];
#pragma unroll
    for (int q = 0; q < PER_WARP; q++)
#pragma unroll
        for (int j = 0; j < TOKENS; j++) a[q][j] = 0.0f;
    int e0 = (blockIdx.x * {warps} + warp) * PER_WARP;
    if (e0 >= MOE_E + 1) return;
    for (int c0 = lane; c0 < HIDDEN / 8; c0 += 32 * AHEAD) {{
        uint4 rows[AHEAD][PER_WARP];
#pragma unroll
        for (int h = 0; h < AHEAD; h++)
#pragma unroll
            for (int q = 0; q < PER_WARP; q++)
                if (c0 + 32 * h < HIDDEN / 8 && e0 + q < MOE_E) rows[h][q] = __ldg((const uint4*)(router + (size_t)(e0 + q) * HIDDEN) + c0 + 32 * h);
#pragma unroll
        for (int h = 0; h < AHEAD; h++) {{
            int c = c0 + 32 * h;
            if (c >= HIDDEN / 8) continue;
            float4 xl[TOKENS], xh[TOKENS];
#pragma unroll
            for (int j = 0; j < TOKENS; j++) {{
                xl[j] = *(const float4*)(xs + j * HIDDEN + c * 8);
                xh[j] = *(const float4*)(xs + j * HIDDEN + c * 8 + 4);
            }}
#pragma unroll
            for (int q = 0; q < PER_WARP; q++) {{
                if (e0 + q >= MOE_E) continue;
                uint4 r = rows[h][q];
                {unpack}#pragma unroll
                for (int j = 0; j < TOKENS; j++) {{
                    a[q][j] += w[0] * xl[j].x + w[1] * xl[j].y + w[2] * xl[j].z + w[3] * xl[j].w + w[4] * xh[j].x + w[5] * xh[j].y + w[6] * xh[j].z + w[7] * xh[j].w;
                }}
            }}
        }}
    }}
    if (MOE_SHARED_GATE && e0 + PER_WARP > MOE_E && MOE_E >= e0) {{
        for (int i = lane; i < HIDDEN; i += 32) {{
#pragma unroll
            for (int j = 0; j < TOKENS; j++) a[MOE_E - e0][j] += shared_gate[i] * xs[j * HIDDEN + i];
        }}
    }}
#pragma unroll
    for (int q = 0; q < PER_WARP; q++) {{
        int e = e0 + q;
#pragma unroll
        for (int j = 0; j < TOKENS; j++) {{
            float v = {sum};
            if (MOE_ROUTER_BIAS && e < MOE_E) v += router_bias[e];
            if (lane == 0 && j < live && e < MOE_E + 1) logits[(size_t)(t0 + j) * (MOE_E + 1) + e] = v;
        }}
    }}
"##,
        unpack = prim::unpack_bf16x8("w", "r", 30),
        warps = crate::moe::EXPERT_WARPS,
        sum = warp_reduce(Reduce::Sum, "a[q][j]")
    )
}

pub fn route_logits(split: bool, single_wave_blocks: u32) -> String {
    use crate::moe::{LOGIT_PER_WARP, LOGIT_TOKENS};
    let ln = if split { "const float* ln, const float* xn_ln" } else { "const float* ln" };
    let pass = if split { "ln, xn_ln" } else { "ln" };
    let params = format!("const float* x, {ln}, const bf16_t* router, const float* shared_gate, const float* router_bias, float* xn, float* logits, int n");
    format!(
        "constexpr int MOE_LOGIT_PER_WARP = {LOGIT_PER_WARP};\nconstexpr int MOE_LOGIT_TOKENS = {LOGIT_TOKENS};\n\ntemplate <int PER_WARP, int TOKENS>\n{}{}",
        prim::device("void", "moe_route_logits_impl", &params, &format!("{}{}", logits_norm(split), logits_dot())),
        prim::global(
            Some(crate::moe::EXPERT_THREADS),
            "moe_route_logits",
            &params,
            &format!(
                "    if (n == 1) moe_route_logits_impl<1, 1>(x, {pass}, router, shared_gate, router_bias, xn, logits, n);
    else if (gridDim.x * gridDim.y <= {single_wave_blocks}) moe_route_logits_impl<1, MOE_LOGIT_TOKENS>(x, {pass}, router, shared_gate, router_bias, xn, logits, n);
    else moe_route_logits_impl<MOE_LOGIT_PER_WARP, MOE_LOGIT_TOKENS>(x, {pass}, router, shared_gate, router_bias, xn, logits, n);
"
            )
        )
    )
}

fn probabilities(image_bias: bool) -> String {
    let body = r##"    __shared__ float probs[MOE_E];
    __shared__ float sel[MOE_E];
    __shared__ float group_score[MOE_GROUPS];
    __shared__ bool group_kept[MOE_GROUPS];
    __shared__ float top_v[MOE_K];
    __shared__ int top_i[MOE_K];
    int t = blockIdx.x;
    int lane = threadIdx.x;
    const float* lg = logits + (size_t)t * (MOE_E + 1);
    float gate_logit = lg[MOE_E];
    if (MOE_SIGMOID) {
        for (int e = lane; e < MOE_E; e += 32) probs[e] = 1.0f / (1.0f + expf(-lg[e]));
    } else if (MOE_SOFTPLUS) {
        for (int e = lane; e < MOE_E; e += 32) probs[e] = sqrtf(lg[e] > 20.0f ? lg[e] : log1pf(expf(lg[e])));
    } else {
        float m = NEG_INF;
        for (int e = lane; e < MOE_E; e += 32) m = fmaxf(m, lg[e]);
        m = WARP_MAX_M;
        float s = 0.0f;
        for (int e = lane; e < MOE_E; e += 32) {
            float p = expf(lg[e] - m);
            probs[e] = p;
            s += p;
        }
        s = WARP_SUM_S;
        for (int e = lane; e < MOE_E; e += 32) probs[e] /= s;
    }
    __syncwarp();
    if (MOE_HASH && hashed) {
        for (int e = lane; e < MOE_E; e += 32) sel[e] = -3.0e30f;
        __syncwarp();
        if (lane == 0) {
            for (int k = 0; k < MOE_K; k++) sel[table[(size_t)tokens[t] * MOE_K + k]] = 1.0f - 1.0e-3f * k;
        }
        __syncwarp();
    } else {
    for (int e = lane; e < MOE_E; e += 32) sel[e] = MOE_BIAS ? probs[e] + BIAS_PICK : probs[e];
    __syncwarp();
    if (MOE_GROUPS > 1) {
        constexpr int PER = MOE_E / MOE_GROUPS;
        for (int g = lane; g < MOE_GROUPS; g += 32) {
            float a = -3.0e30f, b = -3.0e30f;
            for (int j = 0; j < PER; j++) {
                float v = sel[g * PER + j];
                if (v > a) { b = a; a = v; } else if (v > b) { b = v; }
            }
            group_score[g] = a + b;
            group_kept[g] = false;
        }
        __syncwarp();
        if (lane == 0) {
            for (int r = 0; r < MOE_TOPK_GROUP; r++) {
                int best = -1;
                for (int g = 0; g < MOE_GROUPS; g++) {
                    if (!group_kept[g] && (best < 0 || group_score[g] > group_score[best])) best = g;
                }
                group_kept[best] = true;
            }
        }
        __syncwarp();
        for (int e = lane; e < MOE_E; e += 32) {
            if (!group_kept[e / PER]) sel[e] = -1.0e30f;
        }
        __syncwarp();
    }
    }
"##;
    let pick = if image_bias { "(MOE_IMAGE_BIAS && tokens[t] == image_id ? bias_vl[e] : bias[e])" } else { "bias[e]" };
    body.replace("BIAS_PICK", pick).replace("WARP_MAX_M", &warp_reduce(Reduce::Max, "m")).replace("WARP_SUM_S", &warp_reduce(Reduce::Sum, "s"))
}

fn top_k() -> String {
    crate::cuda::topk::warp_top_k(&crate::cuda::topk::TopK {
        sel: "sel",
        vals: "probs",
        count: "MOE_E",
        k: "MOE_K",
        out_v: "top_v",
        out_i: "top_i",
        sum: "picked",
        floor: "-3.0e30f",
        taken: "-2.0e30f",
    })
}

fn emit_pairs(expert_scale: bool) -> String {
    let scaled = if expert_scale { " * expert_scale[top_i[k]]" } else { "" };
    format!(
        r##"    for (int k = lane; k < MOE_K; k += 32) {{
        int local = top_i[k] - first;
        bool mine = local >= 0 && local < MOE_LOCAL;
        idx[t * MOE_PAIRS + k] = mine ? local : -1;
        coef[t * MOE_PAIRS + k] = mine ? (MOE_NORM_TOPK ? top_v[k] / picked : top_v[k]) * MOE_ROUTED_SCALE{scaled} : 0.0f;
    }}
    if (MOE_SHARED == 1 && lane == 0) {{
        bool mine = !MOE_PARALLEL || first == 0;
        idx[t * MOE_PAIRS + MOE_K] = mine ? MOE_LOCAL : -1;
        coef[t * MOE_PAIRS + MOE_K] = !mine ? 0.0f : MOE_SHARED_GATE ? 1.0f / (1.0f + expf(-gate_logit)) : 1.0f;
    }}
    if (MOE_SHARED > 1) {{
        for (int s = lane; s < MOE_SHARED; s += 32) {{
            bool mine = !MOE_PARALLEL || first == 0;
            idx[t * MOE_PAIRS + MOE_K + s] = mine ? MOE_LOCAL + s : -1;
            coef[t * MOE_PAIRS + MOE_K + s] = !mine ? 0.0f : MOE_SHARED_GATE ? 1.0f / (1.0f + expf(-gate_logit)) : 1.0f;
        }}
    }}
"##
    )
}

pub fn route(expert_scale: bool, image_bias: bool) -> String {
    let scale = if expert_scale { "const float* expert_scale, " } else { "" };
    let image = if image_bias { ", const float* bias_vl, int image_id" } else { "" };
    format!(
        "constexpr bool MOE_PARALLEL = MOE_LOCAL != MOE_E;\n\n{}",
        prim::global(
            Some(crate::moe::ROUTE_THREADS),
            "moe_route",
            &format!("const float* logits, const float* bias, {scale}const int* table, const int* tokens, int hashed, int* idx, float* coef, int first{image}"),
            &format!("{}{}{}", probabilities(image_bias), top_k(), emit_pairs(expert_scale))
        )
    )
}

pub fn scale_inputs() -> String {
    prim::global(
        None,
        "moe_scale_inputs",
        "const float* xn, const int* idx, const float* coef, float* xp",
        r##"    int pair = blockIdx.y;
    int t = pair / MOE_PAIRS;
    int s = pair % MOE_PAIRS;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= MOE_WIDTH || idx[pair] < 0) return;
    xp[(size_t)pair * MOE_WIDTH + i] = xn[(size_t)t * MOE_WIDTH + i] * (s < MOE_K ? coef[pair] : 1.0f);
"##,
    )
}

pub fn combine() -> String {
    prim::global(
        None,
        "moe_combine",
        "float* x, const float* out, const float* coef",
        r##"    int t = blockIdx.y;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= MOE_WIDTH) return;
    float acc = 0.0f;
    for (int s = 0; s < MOE_PAIRS; s++) {
        float c = coef[t * MOE_PAIRS + s];
        if (c != 0.0f) acc += (MOE_INPUT_SCALED && s < MOE_K ? 1.0f : c) * out[((size_t)t * MOE_PAIRS + s) * MOE_WIDTH + i];
    }
    if (MOE_ASSIGN) x[(size_t)t * MOE_WIDTH + i] = MOE_OUT_SCALE * acc;
    else x[(size_t)t * MOE_WIDTH + i] += MOE_OUT_SCALE * acc;
"##,
    )
}

pub fn permute() -> String {
    format!(
        "constexpr int MOE_TJ = 2;\nconstexpr int MOE_SLOTS = MOE_LOCAL + MOE_SHARED;\n\n{}",
        prim::global(
            Some(crate::moe::PERMUTE_THREADS),
            "moe_permute",
            "const int* idx, int* offsets, int* sorted, int pairs",
            r##"    __shared__ int count[MOE_SLOTS + 1];
    __shared__ int cursor[MOE_SLOTS];
    for (int e = threadIdx.x; e <= MOE_SLOTS; e += blockDim.x) count[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) if (idx[p] >= 0) atomicAdd(&count[idx[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0;
        for (int e = 0; e < MOE_SLOTS; e++) {
            int c = count[e];
            offsets[e] = run;
            cursor[e] = run;
            run += c;
        }
        offsets[MOE_SLOTS] = run;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        if (idx[p] < 0) continue;
        int at = atomicAdd(&cursor[idx[p]], 1);
        sorted[at] = p;
    }
"##
        )
    )
}
