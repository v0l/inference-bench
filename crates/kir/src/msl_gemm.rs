use crate::expr::Expr;
use crate::gemm::{Epilogue, KernelInstance, Kind, Mainloop, SIMDGROUP_K_STEP, Tile, WeightFormat};
use crate::layout::Dialect;
use crate::msl_gemv::{ConstantKind, MslBuffer, MslConstant};
use crate::{Activation, Feature, Language};

const BLOCK: usize = 8;
const K_BLOCKS: usize = SIMDGROUP_K_STEP / BLOCK;

#[derive(Clone, Debug, PartialEq)]
pub struct MslGemm {
    pub name: String,
    pub source: String,
    pub buffers: Vec<MslBuffer>,
    pub constants: Vec<MslConstant>,
    pub threads: u32,
    pub smem_bytes: u32,
    pub tile: Tile,
}

fn bound(text: &str, names: &[(&str, &str)]) -> Result<String, String> {
    let e = Expr::parse(text)?;
    e.subst(&|n| names.iter().find(|(from, _)| *from == n).map(|(_, to)| Expr::Raw((*to).to_string()))).and_then(|e| e.lower(Dialect::Msl, &[]))
}

fn act_text(act: Activation) -> &'static str {
    match act {
        Activation::Silu => "silu(g) * u",
        Activation::GeluTanh => "gelu_tanh(g) * u",
    }
}

fn buffers(wf: WeightFormat, bias: bool) -> Vec<MslBuffer> {
    let read = |name| MslBuffer { name, write: false };
    let mut b = vec![read("w")];
    if wf == WeightFormat::Ggml {
        b.push(read("rows"));
    }
    if bias {
        b.push(read("bias"));
    }
    b.push(read("x"));
    b.push(MslBuffer { name: "out", write: true });
    b
}

fn weight_value(wf: WeightFormat) -> &'static str {
    match wf {
        WeightFormat::Ggml => "dequant_at(w, wbase, wcode, k0 + kk)",
        _ => "as_type<float>(uint(*(device const ushort*)(w + wbase + 2ul * (k0 + kk))) << 16u)",
    }
}

const DEQUANT16: &str = "inline void dequant16(device const uchar* w, ulong row, uint code, uint e, thread float* o) {
    ulong sb = row + (ulong)(e / 256u) * block_bytes(code);
    uint i = e % 256u;
    if (code == 0u) {
        uint j = i / 64u;
        uint within = i % 64u;
        bool hi = within >= 32u;
        uint dd = wu32(w, sb);
        float d = float(as_type<half>(ushort(dd & 0xffffu)));
        float dmin = float(as_type<half>(ushort(dd >> 16u)));
        uint2 sm = scale_min_k4(w, 2u * j + (hi ? 1u : 0u), sb);
        float scale = d * float(sm.x);
        float mn = dmin * float(sm.y);
        uint4 q = *reinterpret_cast<device const uint4*>(w + sb + 16ul + 32ul * j + (within % 32u));
        for (uint t = 0u; t < 4u; t++) {
            uint v = hi ? (q[t] >> 4u) : q[t];
            float4 c = float4(as_type<uchar4>(v & 0x0f0f0f0fu));
            for (uint u = 0u; u < 4u; u++) {
                o[4u * t + u] = scale * c[u] - mn;
            }
        }
    } else if (code == 2u) {
        uint hr = i / 128u;
        uint r = i % 128u;
        uint seg = r / 32u;
        uint l = r % 32u;
        uint4 ql = *reinterpret_cast<device const uint4*>(w + sb + 64ul * hr + l + ((seg & 1u) == 1u ? 32u : 0u));
        uint4 qh = *reinterpret_cast<device const uint4*>(w + sb + 128ul + 32ul * hr + l);
        float scale = wf16(w, sb + 208ul) * wi8(w, sb + 192ul + 8ul * hr + l / 16u + 2ul * seg);
        for (uint t = 0u; t < 4u; t++) {
            uint lo = seg >= 2u ? (ql[t] >> 4u) : ql[t];
            uint v = (lo & 0x0f0f0f0fu) | (((qh[t] >> (2u * seg)) & 0x03030303u) << 4u);
            float4 c = float4(as_type<uchar4>(v)) - 32.0f;
            for (uint u = 0u; u < 4u; u++) {
                o[4u * t + u] = scale * c[u];
            }
        }
    } else {
        for (uint u = 0u; u < 16u; u++) {
            o[u] = dequant_at(w, row, code, e + u);
        }
    }
}

";

fn weight_row(wf: WeightFormat) -> &'static str {
    match wf {
        WeightFormat::Ggml => "    uint entry = rows[wrow];\n    ulong wbase = (ulong)(entry >> 3u) * 16ul;\n    uint wcode = entry & 7u;\n",
        _ => "    ulong wbase = (ulong)wrow * K * 2ul;\n",
    }
}

pub fn emit(k: &KernelInstance) -> Result<MslGemm, String> {
    k.validate().map_err(|e| e.to_string())?;
    if k.target.language != Language::Msl {
        return Err(format!("{}: the MSL gemm emitter cannot target {:?}", k.name, k.target.language));
    }
    let Kind::Tile { shape, wf, main: Mainloop::Simdgroup { tile, half }, .. } = k.kind else {
        return Err(format!("{}: block {} has no MSL gemm lowering", k.name, k.kind.block()));
    };
    let (bm, bn) = (tile.bm, tile.bn);
    let threads = k.threads as usize;
    let per_w = bm * SIMDGROUP_K_STEP / threads;
    let per_x = bn * SIMDGROUP_K_STEP / threads;
    if per_w == 0 || per_x == 0 || !SIMDGROUP_K_STEP.is_multiple_of(per_w) || !SIMDGROUP_K_STEP.is_multiple_of(per_x) {
        return Err(format!("{}: tile {tile:?} does not divide over {threads} threads", k.name));
    }
    let (tpr_w, tpr_x) = (SIMDGROUP_K_STEP / per_w, SIMDGROUP_K_STEP / per_x);
    let (tb, rb) = (bn / (2 * BLOCK), bm / (2 * BLOCK));
    let ty = if half { "half" } else { "float" };
    let neural = k.needs().contains(&Feature::NeuralAccel);
    if neural && !half {
        return Err(format!("{}: the matmul2d mainloop multiplies half tiles", k.name));
    }
    let bufs = buffers(wf, shape.bias);
    let mut o = String::from("#include <metal_stdlib>\n");
    if neural {
        o.push_str("#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n");
    }
    o.push_str("using namespace metal;\n");
    if neural {
        o.push_str("using namespace mpp::tensor_ops;\n");
    }
    o.push('\n');
    if wf == WeightFormat::Ggml {
        o.push_str(&crate::ggml::msl_decoder());
        o.push('\n');
        o.push_str(crate::ggml::MSL_PACKED);
        o.push_str(DEQUANT16);
    }
    o.push_str("constant uint N [[function_constant(0)]];\nconstant uint K [[function_constant(1)]];\n\n");
    if neural {
        o.push_str(&format!("inline uint blk(uint r, uint c) {{\n    return r * {SIMDGROUP_K_STEP}u + c;\n}}\n\n"));
    } else {
        o.push_str(&format!("inline uint blk(uint r, uint c) {{\n    return ((r >> 3u) * {K_BLOCKS}u + (c >> 3u)) * 64u + (r & 7u) * 8u + (c & 7u);\n}}\n\n"));
    }
    o.push_str(&format!("kernel void {}(\n", k.name));
    for (i, b) in bufs.iter().enumerate() {
        let t = match (b.name, b.write) {
            ("w", _) => "device const uchar*",
            ("rows", _) => "device const uint*",
            (_, true) => "device float*",
            _ => "device const float*",
        };
        o.push_str(&format!("    {t} {} [[buffer({i})]],\n", b.name));
    }
    o.push_str(&format!(
        "    constant uint* p [[buffer({})]],\n    uint3 wid [[threadgroup_position_in_grid]],\n    uint sg [[simdgroup_index_in_threadgroup]],\n    uint tid [[thread_index_in_threadgroup]]) {{\n",
        bufs.len()
    ));
    o.push_str(&format!(
        "    threadgroup float shared[{}u];\n    threadgroup {ty}* sa = (threadgroup {ty}*)shared;\n    threadgroup {ty}* sb = sa + {}u;\n    threadgroup float* sc = shared;\n",
        k.smem_bytes / 4,
        bm * SIMDGROUP_K_STEP
    ));
    o.push_str(&format!("    uint tokens = p[0];\n    uint n0 = wid.x * {bm}u;\n    uint m0 = wid.y * {bn}u;\n"));
    o.push_str(&format!("    uint wrow = min(n0 + tid / {tpr_w}u, N - 1u);\n    uint wk = (tid % {tpr_w}u) * {per_w}u;\n"));
    o.push_str(weight_row(wf));
    o.push_str(&format!("    uint xrow = min(m0 + tid / {tpr_x}u, max(tokens, 1u) - 1u);\n    uint xk = (tid % {tpr_x}u) * {per_x}u;\n    uint wr = tid / {tpr_w}u;\n    uint xr = tid / {tpr_x}u;\n"));
    if neural {
        o.push_str(&format!(
            "    tensor<threadgroup half, dextents<int, 2>, tensor_inline> ta(sb, dextents<int, 2>({SIMDGROUP_K_STEP}, {bn}));\n    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tw(sa, dextents<int, 2>({SIMDGROUP_K_STEP}, {bm}));\n    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tc(sc, dextents<int, 2>({bm}, {bn}));\n    constexpr auto desc = matmul2d_descriptor({bn}, {bm}, {SIMDGROUP_K_STEP}, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n    matmul2d<desc, execution_simdgroups<{}>> op;\n    auto ct = op.get_destination_cooperative_tensor<decltype(ta), decltype(tw), float>();\n    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{\n        if (ct.is_valid_element(i)) {{\n            ct[i] = 0.0f;\n        }}\n    }}\n",
            threads / 32
        ));
    } else {
        o.push_str("    uint sgr = sg / 2u;\n    uint sgc = sg % 2u;\n");
        o.push_str(&format!("    simdgroup_float8x8 acc[{tb}][{rb}];\n"));
        o.push_str(&format!("    for (uint i = 0u; i < {tb}u; i++) {{\n        for (uint j = 0u; j < {rb}u; j++) {{\n            acc[i][j] = simdgroup_float8x8(0.0f);\n        }}\n    }}\n"));
    }
    o.push_str(&format!("    for (uint k0 = 0u; k0 < K; k0 += {SIMDGROUP_K_STEP}u) {{\n"));
    if wf == WeightFormat::Ggml {
        o.push_str(&format!("        float wv[{per_w}];\n        dequant16(w, wbase, wcode, k0 + wk, wv);\n        for (uint j = 0u; j < {per_w}u; j++) {{\n            sa[blk(wr, wk + j)] = {ty}(wv[j]);\n        }}\n"));
    } else {
        o.push_str(&format!("        for (uint j = 0u; j < {per_w}u; j++) {{\n            uint kk = wk + j;\n            sa[blk(wr, kk)] = {ty}({});\n        }}\n", weight_value(wf)));
    }
    o.push_str(&format!("        for (uint j = 0u; j < {per_x}u; j++) {{\n            uint kk = xk + j;\n            sb[blk(xr, kk)] = {ty}(x[(ulong)xrow * K + k0 + kk]);\n        }}\n"));
    o.push_str("        threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    if neural {
        o.push_str("        op.run(ta, tw, ct);\n");
    } else {
        o.push_str(&format!("        for (uint ks = 0u; ks < {K_BLOCKS}u; ks++) {{\n            simdgroup_matrix<{ty}, 8, 8> a[{tb}];\n            simdgroup_matrix<{ty}, 8, 8> b[{rb}];\n"));
        o.push_str(&format!("            for (uint i = 0u; i < {tb}u; i++) {{\n                simdgroup_load(a[i], sb + ((sgr * {tb}u + i) * {K_BLOCKS}u + ks) * 64u, 8);\n            }}\n"));
        o.push_str(&format!(
            "            for (uint j = 0u; j < {rb}u; j++) {{\n                simdgroup_load(b[j], sa + ((sgc * {rb}u + j) * {K_BLOCKS}u + ks) * 64u, 8, ulong2(0, 0), true);\n            }}\n"
        ));
        o.push_str(&format!("            for (uint i = 0u; i < {tb}u; i++) {{\n                for (uint j = 0u; j < {rb}u; j++) {{\n                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n                }}\n            }}\n        }}\n"));
    }
    o.push_str("        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n");
    let plain = shape.epi == Epilogue::Store && !shape.bias && !neural;
    if plain {
        o.push_str(&format!(
            "    if (m0 + {bn}u <= tokens && n0 + {bm}u <= N) {{\n        for (uint i = 0u; i < {tb}u; i++) {{\n            for (uint j = 0u; j < {rb}u; j++) {{\n                simdgroup_store(acc[i][j], out + (ulong)(m0 + (sgr * {tb}u + i) * 8u) * N + n0 + (sgc * {rb}u + j) * 8u, N);\n            }}\n        }}\n        return;\n    }}\n"
        ));
    }
    if neural {
        o.push_str("    ct.store(tc);\n");
    } else {
        o.push_str(&format!("    for (uint i = 0u; i < {tb}u; i++) {{\n        for (uint j = 0u; j < {rb}u; j++) {{\n            simdgroup_store(acc[i][j], sc + ((sgr * {tb}u + i) * 8u) * {bm}u + (sgc * {rb}u + j) * 8u, {bm}u);\n        }}\n    }}\n"));
    }
    o.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    o.push_str(&format!("    for (uint idx = tid; idx < {}u; idx += {threads}u) {{\n        uint t = idx / {bm}u;\n        uint c = idx % {bm}u;\n        uint m = m0 + t;\n        uint col = n0 + c;\n        if (m >= tokens || col >= N) {{\n            continue;\n        }}\n", bm * bn));
    match shape.epi {
        Epilogue::Act => {
            let gated = bound(act_text(shape.act), &[("g", "sc[idx]"), ("u", "sc[idx + 1u]")])?;
            o.push_str(&format!("        if ((c & 1u) == 0u) {{\n            out[(ulong)m * (N / 2u) + col / 2u] = {gated};\n        }}\n"));
        }
        epi => {
            let bias = if shape.bias { " + bias[col]" } else { "" };
            o.push_str(&format!("        float v = sc[idx]{bias};\n"));
            if epi == Epilogue::Residual {
                o.push_str("        v += out[(ulong)m * N + col];\n");
            }
            o.push_str("        out[(ulong)m * N + col] = v;\n");
        }
    }
    o.push_str("    }\n}\n");
    let constants = vec![MslConstant { name: "N", index: 0, kind: ConstantKind::Uint, optional: false }, MslConstant { name: "K", index: 1, kind: ConstantKind::Uint, optional: false }];
    Ok(MslGemm { name: k.name.clone(), source: o, buffers: bufs, constants, threads: k.threads, smem_bytes: k.smem_bytes, tile })
}
