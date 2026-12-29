use kir::attention::{AttentionKernel, Family};
use kir::expr::Expr;
use kir::gemm::{Epilogue, Fp8Scale, GemmShape, KernelInstance, Tile, WeightFormat};
use kir::{Activation, BlockSum, Dialect, Feature, Kernel, Language, Target};

fn apple7() -> Target {
    Target::named("apple7").unwrap()
}

fn norm(t: &Target) -> Kernel {
    Kernel::rmsnorm(t, 1024, 1e-6, 256).unwrap()
}

#[test]
fn the_apple_targets_are_msl_simd32_with_simdgroup_matrices() {
    for (name, family, neural) in [("apple7", 7, false), ("apple10", 10, true)] {
        let t = Target::named(name).unwrap();
        assert_eq!(t.language, Language::Msl);
        assert_eq!(t.compute_capability, (family, 0));
        assert_eq!((t.warp_size, t.max_threads, t.smem_limit, t.graphs, t.pdl, t.max_regs), (32, 1024, 32768, false, false, u32::MAX));
        for f in [Feature::Subgroups, Feature::ShaderF16, Feature::SimdgroupMatrix] {
            assert!(t.has(f), "{name} {f:?}");
        }
        for f in [Feature::WarpShuffle, Feature::CpAsync, Feature::Mma16816, Feature::Tma, Feature::Fp8Mma, Feature::BlockScaledFp4, Feature::CoopMatrix] {
            assert!(!t.has(f), "{name} {f:?}");
        }
        assert_eq!(t.has(Feature::NeuralAccel), neural, "{name}");
        assert_eq!(t.validate(), Ok(()));
    }
    assert_eq!(
        Target::named("apple10").unwrap().describe(),
        "target Msl cc=10.0 sms=16 warp=32 threads=1024 smem=32768 grid=65535 graphs=false pdl=false features=[Subgroups,ShaderF16,SimdgroupMatrix,NeuralAccel]"
    );
}

#[test]
fn new_features_keep_the_existing_bits_and_descriptions() {
    assert_eq!(Feature::CoopMatrix as u32, 8);
    assert_eq!(Feature::SimdgroupMatrix as u32, 9);
    assert_eq!(Feature::NeuralAccel as u32, 10);
    assert_eq!(
        Target::sm_120().describe(),
        "target Cuda cc=12.0 sms=188 warp=32 threads=1024 smem=101376 grid=65535 graphs=true pdl=true features=[WarpShuffle,CpAsync,Mma16816,Tma,ShaderF16,Fp8Mma,BlockScaledFp4]"
    );
}

#[test]
fn block_sums_on_msl_are_simdgroup_sums() {
    assert_eq!(BlockSum::for_target(&apple7()), BlockSum::Subgroup);
    assert!(BlockSum::Subgroup.fits(Language::Msl) && BlockSum::SharedTree.fits(Language::Msl));
    assert!(!BlockSum::WarpShuffle.fits(Language::Msl));
    let k = norm(&apple7());
    assert!(matches!(k.body, kir::Body::RmsNorm { sum: BlockSum::Subgroup, .. }));
}

#[test]
fn expressions_lower_to_the_metal_function_table() {
    let e = Expr::parse("rsqrt(x) + exp(-x) * min(x, 2.0) + tanh(x)").unwrap().subst(&|n| (n == "x").then(|| Expr::Raw("v".into()))).unwrap();
    assert_eq!(e.lower(Dialect::Msl, &[]).unwrap(), "metal::rsqrt(v) + metal::exp(-v) * metal::fmin(v, 2.0f) + metal::tanh(v)");
    assert_eq!(e.lower(Dialect::Cuda, &[]).unwrap(), "rsqrtf(v) + expf(-v) * fminf(v, 2.0f) + tanhf(v)");
    assert_eq!(e.lower(Dialect::Wgsl, &[]).unwrap(), "inverseSqrt(v) + exp(-v) * min(v, 2.0) + tanh(v)");
    let sel = Expr::parse("select(x > 0.0, x, 1.0)").unwrap().subst(&|n| (n == "x").then(|| Expr::Raw("v".into()))).unwrap();
    assert_eq!(sel.lower(Dialect::Msl, &[]).unwrap(), "(v > 0.0f ? v : 1.0f)");
    let erf = Expr::parse("erf(x)").unwrap().subst(&|n| (n == "x").then(|| Expr::Raw("v".into()))).unwrap();
    assert!(erf.lower(Dialect::Msl, &[]).unwrap().contains("metal::exp("));
    let module = Expr::parse("e4m3(x)").unwrap().subst(&|n| (n == "x").then(|| Expr::Raw("v".into()))).unwrap();
    assert_eq!(module.lower(Dialect::Msl, &[]).unwrap_err(), "e4m3 is a CUDA module function with no MSL lowering");
}

#[test]
fn every_emitter_refuses_msl_by_name() {
    let t = apple7();
    let k = norm(&t);
    assert_eq!(kir::wgsl::emit_kernel(&k).unwrap_err(), "rmsnorm: the WGSL emitter cannot target Msl");
    assert_eq!(kir::cuda::emit_kernel(&k).unwrap_err(), "rmsnorm: the CUDA emitter cannot target Msl");
    assert_eq!(kir::cuda::emit_module(std::slice::from_ref(&k)).unwrap_err(), "rmsnorm: the CUDA emitter cannot target Msl");
    assert_eq!(kir::hip::emit_module(std::slice::from_ref(&k)).unwrap_err(), "rmsnorm: the HIP emitter cannot target Msl");
    let act = Kernel::gated_activation(&t, "swiglu", 3072, Activation::Silu, 256).unwrap();
    assert_eq!(kir::cuda::emit_kernel(&act).unwrap_err(), "swiglu: the CUDA emitter cannot target Msl");

    let shape = GemmShape::new(4096, 4096, Epilogue::Store, false);
    let gemm = KernelInstance::gemm(&t, "qkv", shape, WeightFormat::Fp4, Tile::SMALL, false, false).unwrap_err();
    assert!(gemm.is_unsupported() || gemm.to_string().contains("no nvfp4 decoder"));
    assert!(gemm.to_string().contains("qkv"));

    let gemv = kir::gemv::GemvKernel::new(&t, "lm_head", kir::gemv::Gemv::Bf16Rows { n: 64, k: 64 }).unwrap_err();
    assert_eq!(gemv, "lm_head: gemv has no Msl lowering");

    let ggml = kir::ggml::GgmlKernel::new(&t);
    assert!(ggml.emit().unwrap().contains("dequant_at"));
    assert_eq!(ggml.emit_cuda().unwrap_err(), "ggml: the CUDA emitter cannot target Msl");

    let dequant = kir::dequant::BlockDequant::new(&t, kir::dequant::Elem::E2m1, kir::dequant::Scale::E4m3, 16).unwrap_err();
    assert!(dequant.ends_with("has no Msl lowering"), "{dequant}");

    let prim = kir::prims::PrimKernel::new(&t, "add_rows", kir::prims::Prim::AddRows { width: 1024 }).unwrap_err();
    assert_eq!(prim, "add_rows: AddRows { width: 1024 } has no Msl lowering");
    let prim = kir::prims::PrimKernel { name: "add_rows", target: t, prim: kir::prims::Prim::AddRows { width: 1024 }, threads: 256 };
    assert!(prim.emit().unwrap_err().contains("has no Msl lowering"));

    let compose = kir::desc::Description::composed("swiglu").unwrap().build(&t, &kir::desc::Shape::new().num("inter", 3072.0).word("mlp_act", "silu"));
    assert!(compose.is_ok());
}

#[test]
fn msl_refuses_threadgroup_memory_over_the_limit() {
    let mut k = norm(&apple7());
    k.smem_bytes = 40000;
    assert_eq!(k.validate().unwrap_err(), "rmsnorm: 40000 bytes of threadgroup memory exceeds the limit 32768");
}

#[test]
fn msl_refuses_threads_over_1024() {
    let mut t = apple7();
    t.max_threads = 2048;
    assert_eq!(t.validate().unwrap_err(), "apple7: 2048 threads per threadgroup exceeds the Metal limit 1024");
    let mut k = norm(&apple7());
    k.threads = 2048;
    assert_eq!(k.validate().unwrap_err(), "rmsnorm: 2048 threads exceed the Metal threadgroup limit 1024");
}

#[test]
fn msl_refuses_threads_off_the_simdgroup_width_with_simdgroup_ops() {
    let mut k = norm(&apple7());
    k.threads = 48;
    assert_eq!(k.validate().unwrap_err(), "rmsnorm: 48 threads are not a multiple of the simdgroup width 32");
    let mut add = Kernel::add(&apple7(), "residual_add", 2048, 256).unwrap();
    add.threads = 16;
    assert_eq!(add.validate(), Ok(()));
}

#[test]
fn msl_refuses_cuda_only_features_by_name() {
    for f in [Feature::Mma16816, Feature::CpAsync, Feature::Tma, Feature::Fp8Mma, Feature::BlockScaledFp4] {
        let t = apple7().with_feature(f);
        assert_eq!(t.validate().unwrap_err(), format!("apple7: {f:?} is a CUDA feature with no MSL form"));
    }
    let t = apple7();
    let fp8 = KernelInstance::fp8_act(&Target::sm_120(), "down_f8", GemmShape::new(5120, 17408, Epilogue::Residual, false), Tile::SMALL, Fp8Scale::Block).unwrap();
    let fp8 = KernelInstance { target: t, ..fp8 };
    assert_eq!(fp8.validate().unwrap_err().to_string(), "down_f8: needs Fp8Mma, a CUDA feature with no MSL form");
    let flash = AttentionKernel { target: t, ..AttentionKernel::new(&Target::sm_120(), Family::FlashMma, attention_shape()).unwrap() };
    assert_eq!(flash.validate().unwrap_err().0, "FlashMma: needs Mma16816, a CUDA feature with no MSL form");
    let moe = kir::moe::MoeKernel::new(&t, kir::moe::Family::GroupedMma, moe_shape()).unwrap_err();
    assert_eq!(moe, "moe GroupedMma: needs BlockScaledFp4, a CUDA feature with no MSL form");
}

#[test]
fn msl_refuses_neural_accel_below_family_10() {
    let t = apple7().with_feature(Feature::NeuralAccel);
    assert_eq!(t.validate().unwrap_err(), "apple7: NeuralAccel needs Apple family 10 or later");
    let t9 = Target::apple(9, 10, 32768, Target::apple_features(9));
    assert!(!t9.has(Feature::NeuralAccel));
    assert_eq!(t9.check_msl("matmul", 128, 0, &[Feature::NeuralAccel]).unwrap_err(), "matmul: needs NeuralAccel, which Apple family 9 lacks (family 10 or later)");
    assert_eq!(Target::named("apple10").unwrap().check_msl("matmul", 128, 0, &[Feature::NeuralAccel]), Ok(()));
    let mut k = norm(&apple7());
    k.target = k.target.with_feature(Feature::NeuralAccel);
    assert_eq!(k.validate().unwrap_err(), "rmsnorm: apple7: NeuralAccel needs Apple family 10 or later");
}

fn attention_shape() -> kir::attention::AttentionShape {
    kir::attention::AttentionShape {
        heads: 16,
        kv_heads: 8,
        head_dim: 128,
        qkv_row: 4096,
        output_gate: false,
        qk_norm: true,
        qk_norm_unit: false,
        eps: 1e-6,
        rope: kir::attention::RopeShape {
            rotary_dim: 128,
            theta: 1000000.0,
            kind: 0,
            factor: 1.0,
            low: 1.0,
            high: 1.0,
            original: 1.0,
            mscale: 1.0,
            freq_factors: vec![],
            mrope: None,
            interleaved: false,
        },
        kv_layers: 4,
        kv_planes: 1,
        kv_fp8: false,
        kv_f16_layers: 0,
        query_scale: 1.0 / 128f64.sqrt(),
        softcap: 0.0,
        local_theta: 10000.0,
        local_rope: vec![false; 4],
        bidirectional: false,
        nope: vec![false; 4],
    }
}

fn moe_shape() -> kir::moe::MoeShape {
    kir::moe::MoeShape {
        hidden: 128,
        width: 128,
        assign: false,
        experts: 8,
        local: 8,
        top_k: 2,
        pairs: 3,
        inter: 32,
        shared: 1,
        norm_topk: true,
        routed_scale: 1.0,
        out_scale: 1.0,
        shared_gate: true,
        sigmoid: false,
        softplus: false,
        groups: 0,
        topk_group: 0,
        score_bias: false,
        image_bias: false,
        router_bias: false,
        expert_bias: false,
        hash: false,
        block_group: 0,
        mapped: false,
        input_scaled: false,
        input_norm: false,
        split_input: false,
        expert_scale: false,
        fp8_channel: false,
        pair1: false,
        block_shared_bf16: false,
    }
}

fn m1_kernels() -> Vec<(String, Kernel)> {
    let t = apple7();
    let shape = kir::desc::Shape::new()
        .num("hidden", 1024.0)
        .num("inter", 3072.0)
        .num("vocab", 4096.0)
        .num("norm_eps", 1e-6)
        .num("residual_scale", 0.22)
        .num("logit_scale", 0.5)
        .num("logit_softcap", 30.0)
        .word("mlp_act", "silu");
    let mut out: Vec<(String, Kernel)> = kir::desc::COMPOSED.iter().map(|(n, _)| (format!("compose_{n}"), kir::desc::Description::composed(n).unwrap().build(&t, &shape).unwrap())).collect();
    out.push(("rmsnorm".into(), Kernel::rmsnorm(&t, 1024, 1e-6, 256).unwrap()));
    out.push(("rmsnorm_segment".into(), Kernel::rmsnorm_segment(&t, "q_norm_rows", 64, 128, 0, 1e-6, 256).unwrap()));
    out.push(("add_rmsnorm".into(), Kernel::add_rmsnorm(&t, 1024, 1e-6, 1.0, 256).unwrap()));
    out.push(("norm_add".into(), Kernel::norm_add(&t, 1024, 1e-6, 0.0, 256).unwrap()));
    out.push(("add".into(), Kernel::add_scaled(&t, "residual_add", 1024, 0.5, 256).unwrap()));
    out.push(("scale".into(), Kernel::pointwise(&t, "logit_scale", 4096, kir::Pointwise::Scale(0.5), 256).unwrap()));
    out.push(("softcap".into(), Kernel::pointwise(&t, "logit_softcap", 4096, kir::Pointwise::SoftCap(30.0), 256).unwrap()));
    out.push(("fill".into(), Kernel::pointwise(&t, "clear_branch", 1024, kir::Pointwise::Fill(0.0), 256).unwrap()));
    out.push(("swiglu".into(), Kernel::gated_activation(&t, "swiglu", 3072, Activation::Silu, 256).unwrap()));
    out.push(("geglu".into(), Kernel::gated_activation(&t, "geglu", 3072, Activation::GeluTanh, 256).unwrap()));
    out
}

fn golden(name: &str, actual: &str) {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden").join(name);
    if std::env::var_os("KIR_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, actual).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("missing golden {name}, run with KIR_BLESS=1"));
    assert_eq!(actual, want, "golden {name} differs");
}

#[test]
fn msl_emission_terminates_for_every_m1_body() {
    for (name, k) in m1_kernels() {
        kir::msl::emit_kernel(&k).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

#[test]
fn msl_goldens() {
    for (name, k) in m1_kernels() {
        golden(&format!("msl/{name}.metal"), &kir::msl::emit_kernel(&k).unwrap());
    }
}

#[test]
fn msl_kernels_pass_the_static_check() {
    for (name, k) in m1_kernels() {
        let src = kir::msl::emit_kernel(&k).unwrap();
        assert_eq!(src.matches("kernel void ").count(), 1, "{name}");
        let indices: Vec<usize> = src.split("[[buffer(").skip(1).map(|r| r.split(")]]").next().unwrap().parse().unwrap()).collect();
        assert_eq!(indices, (0..indices.len()).collect::<Vec<_>>(), "{name}");
        assert!(indices.len() <= 31, "{name}");
        assert_eq!(indices.len(), k.params.len() + 1, "{name}");
        let bytes: u32 = src.lines().filter_map(|l| l.trim().strip_prefix("threadgroup float red[")).map(|r| r.split(']').next().unwrap().parse::<u32>().unwrap() * 4).sum();
        assert_eq!(bytes, k.smem_bytes, "{name}");
    }
}
