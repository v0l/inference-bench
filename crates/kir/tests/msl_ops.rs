use kir::Target;
use kir::msl_ops::{MslOp, emit_op};
use kir::ops::WgslShape;
use kir::prims::{Prim, PrimKernel, RowSource};
use std::path::PathBuf;

fn golden(name: &str, actual: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden").join(name);
    if std::env::var_os("KIR_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, actual).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("missing golden {name}, run with KIR_BLESS=1"));
    assert_eq!(actual, want, "golden {name} differs");
}

fn shape(rope_kind: u32, head_dim: usize) -> WgslShape {
    WgslShape {
        hidden: 1024,
        inter: 3072,
        vocab: 151936,
        heads: 16,
        kv_heads: 8,
        head_dim,
        max_grid_span: Target::wgpu_baseline().max_grid_span(),
        qk_norm: true,
        eps: 1e-6,
        theta: 1e6,
        rope_kind,
        rope_factor: 4.0,
        rope_low: 1.0,
        rope_high: 4.0,
        rope_original: 8192.0,
        rope_mscale: 1.0,
        gated_gelu: false,
        max_ctx: 4096,
        q_dim: 16 * head_dim,
        qkv_row: 32 * head_dim,
        rotary_dim: head_dim,
    }
}

#[test]
fn msl_prim_goldens() {
    for (op, tag) in [(MslOp::Embed, "embed"), (MslOp::Rope, "rope"), (MslOp::FlashDecode, "flash_decode"), (MslOp::Bias, "bias"), (MslOp::Argmax, "argmax"), (MslOp::Dequant, "dequant")] {
        golden(&format!("msl_ops/{tag}.metal"), &emit_op(op, &shape(0, 128)).unwrap());
    }
}

#[test]
fn msl_flash_decode_splits_keys_over_simdgroups_and_merges_in_threadgroup_memory() {
    let src = emit_op(MslOp::FlashDecode, &shape(0, 128)).unwrap();
    assert_eq!(src.matches("kernel void ").count(), 1);
    for needle in ["simd_shuffle_xor", "simd_max", "simd_sum", "threadgroup float sm_acc[NSG * HEAD_DIM]", "device const float4* k_cache"] {
        assert!(src.contains(needle), "{needle}");
    }
    let indices: Vec<usize> = src.split("[[buffer(").skip(1).map(|r| r.split(")]]").next().unwrap().parse().unwrap()).collect();
    assert_eq!(indices, vec![0, 1, 2, 3, 4]);
    assert_eq!(kir::msl_ops::decode_smem_bytes(128), 8 * (2 + 128) * 4);
    assert!(kir::msl_ops::decode_smem_bytes(256) <= Target::named("apple7").unwrap().smem_limit);
    let bad = WgslShape { head_dim: 72, ..shape(0, 128) };
    assert!(emit_op(MslOp::FlashDecode, &bad).is_err());
    let wide = WgslShape { head_dim: 512, ..shape(0, 128) };
    assert!(emit_op(MslOp::FlashDecode, &wide).is_err());
}

#[test]
fn msl_rope_covers_every_kind_and_head_width() {
    for kind in 0..4 {
        for hd in [64, 128, 256] {
            let src = emit_op(MslOp::Rope, &shape(kind, hd)).unwrap();
            assert!(src.contains(&format!("ROPE_KIND = {kind}u")));
            assert!(src.contains("ROPE_KIND == 1u") && src.contains("ROPE_KIND == 2u") && src.contains("ROPE_KIND == 3u"));
            assert!(src.contains(&format!("HEAD_DIM = {hd}u")));
        }
    }
    golden("msl_ops/rope_yarn.metal", &emit_op(MslOp::Rope, &shape(3, 128)).unwrap());
}

#[test]
fn msl_rope_small_shape_for_the_mac_harness() {
    let s = WgslShape { heads: 4, kv_heads: 2, max_ctx: 16, q_dim: 256, qkv_row: 512, ..shape(0, 64) };
    golden("msl_ops/rope_small.metal", &emit_op(MslOp::Rope, &s).unwrap());
    let a = WgslShape { vocab: 4096, ..shape(0, 64) };
    golden("msl_ops/argmax_small.metal", &emit_op(MslOp::Argmax, &a).unwrap());
}

#[test]
fn msl_mac_harness_kernels() {
    for kind in 0..4 {
        for hd in [64, 128, 256] {
            let s = WgslShape { heads: 4, kv_heads: 2, max_ctx: 16, q_dim: 4 * hd, qkv_row: 8 * hd, rope_mscale: if kind == 3 { 1.25 } else { 1.0 }, ..shape(kind, hd) };
            golden(&format!("msl_ops/rope_k{kind}_h{hd}.metal"), &emit_op(MslOp::Rope, &s).unwrap());
        }
    }
    let t = Target::named("apple7").unwrap();
    let bf16 = PrimKernel::new(&t, "embed", Prim::Embed { width: 1024, scale: 2.0, source: RowSource::Bf16 }).unwrap();
    golden("msl_ops/embed_bf16.metal", &bf16.emit().unwrap());
}

#[test]
fn msl_ggml_decoders_are_typed_loads() {
    let src = kir::ggml::GgmlKernel::new(&Target::named("apple7").unwrap()).emit().unwrap();
    assert!(src.contains("device const uchar*") && src.contains("device const half*"));
    for f in ["dequant_q4_k", "dequant_q5_k", "dequant_q6_k", "dequant_q8_0", "dequant_bf16", "dequant_f16"] {
        assert!(src.contains(&format!("inline float {f}(")), "{f}");
    }
    assert!(!src.contains(">> 2u") && !src.contains("wdata"));
    golden("msl_ops/ggml_decoders.metal", &src);
}

#[test]
fn msl_prims_have_contiguous_buffers_and_one_kernel() {
    let t = Target::named("apple7").unwrap();
    let prims = [
        ("embed_ggml", Prim::Embed { width: 1024, scale: 1.0, source: RowSource::Ggml }, 5),
        ("embed_bf16", Prim::Embed { width: 1024, scale: 2.0, source: RowSource::Bf16 }, 4),
        ("bias", Prim::AddBias, 3),
        ("sample", Prim::Sample { vocab: 4096 }, 3),
        ("dequant", Prim::DequantRows, 4),
    ];
    for (name, p, buffers) in prims {
        let k = PrimKernel::new(&t, name, p).unwrap();
        let src = k.emit().unwrap();
        assert_eq!(src.matches("kernel void ").count(), 1, "{name}");
        let indices: Vec<usize> = src.split("[[buffer(").skip(1).map(|r| r.split(")]]").next().unwrap().parse().unwrap()).collect();
        assert_eq!(indices, (0..buffers).collect::<Vec<_>>(), "{name}");
    }
}

#[test]
fn msl_gumbel_matches_the_other_dialects_constants() {
    let src = emit_op(MslOp::Argmax, &shape(0, 128)).unwrap();
    for c in ["747796405u", "2891336453u", "2246822519u", "2246822507u", "3266489909u", "16777216.0f"] {
        assert!(src.contains(c), "{c}");
    }
}
