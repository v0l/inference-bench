use kir::{Activation, BlockSum, Kernel, Language, Target};
use std::path::PathBuf;

fn golden(name: &str, actual: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/hip").join(name);
    if std::env::var_os("KIR_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, actual).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("missing golden {name}, run with KIR_BLESS=1"));
    assert_eq!(actual, want, "golden {name} differs");
}

fn norm(t: &Target) -> Kernel {
    Kernel::rmsnorm(t, 1024, 1e-6, 1024).unwrap()
}

fn act(t: &Target, a: Activation) -> Kernel {
    Kernel::gated_activation(t, "swiglu", 3072, a, 256).unwrap()
}

#[test]
fn hip_rmsnorm_and_swiglu_goldens() {
    let t = Target::gfx1152();
    golden("rmsnorm_gfx1152.hip", &kir::hip::emit_module(&[norm(&t)]).unwrap());
    golden("swiglu_silu_gfx1152.hip", &kir::hip::emit_module(&[act(&t, Activation::Silu)]).unwrap());
    golden("swiglu_gelu_gfx1152.hip", &kir::hip::emit_module(&[act(&t, Activation::GeluTanh)]).unwrap());
}

#[test]
fn hip_text_is_the_cuda_body_with_hip_shuffles_and_no_ptx() {
    let hip = kir::hip::emit_module(&[norm(&Target::gfx1152())]).unwrap().into_string();
    let cuda = kir::cuda::emit_module(&[norm(&Target::sm_120())]).unwrap().into_string();
    assert!(hip.contains("__shfl_xor(v, o)") && !hip.contains("__shfl_xor_sync") && !hip.contains("asm"), "{hip}");
    assert_eq!(hip.replace("__shfl_xor(v, o)", "__shfl_xor_sync(0xffffffff, v, o)"), cuda);
    let swiglu = kir::hip::emit_module(&[act(&Target::gfx1152(), Activation::Silu)]).unwrap().into_string();
    assert_eq!(swiglu, kir::cuda::emit_module(&[act(&Target::sm_120(), Activation::Silu)]).unwrap().into_string());
}

#[test]
fn every_composed_description_lowers_to_hip() {
    let t = Target::gfx1152();
    let kernels = [
        Kernel::rmsnorm(&t, 2048, 1e-6, 256).unwrap(),
        Kernel::rmsnorm_offset(&t, 2048, 1e-6, 1.0, 256).unwrap(),
        Kernel::add_rmsnorm(&t, 2048, 1e-6, 0.0, 256).unwrap(),
        Kernel::norm_add(&t, 2048, 1e-6, 0.0, 256).unwrap(),
        Kernel::add(&t, "residual_add", 2048, 256).unwrap(),
        Kernel::gated_activation(&t, "swiglu", 6144, Activation::Silu, 256).unwrap(),
    ];
    for k in &kernels {
        let text = kir::hip::emit_module(std::slice::from_ref(k)).unwrap().into_string();
        assert!(text.contains(&format!("void __launch_bounds__({}) {}(", k.threads, k.name)), "{text}");
    }
}

#[test]
fn the_hip_target_is_named_hashed_and_wave32() {
    let t = Target::named("gfx1152").unwrap();
    assert_eq!(t.language, Language::Hip);
    assert_eq!(t.gfx_name().as_deref(), Some("gfx1152"));
    assert_eq!(Target::named("gfx1100").unwrap().gfx_name().as_deref(), Some("gfx1100"));
    assert_eq!(Target::sm_120().gfx_name(), None);
    assert_eq!(t.warp_size, 32);
    assert_eq!(BlockSum::for_target(&t), BlockSum::WarpShuffle);
    assert!(BlockSum::WarpShuffle.fits(Language::Hip) && !BlockSum::Subgroup.fits(Language::Hip));
    assert_ne!(norm(&t).hash(), norm(&Target::sm_120()).hash());
    assert!(t.describe().starts_with("target Hip cc=11.52"), "{}", t.describe());
}

#[test]
fn hip_refuses_what_it_cannot_lower_and_other_targets() {
    assert!(kir::hip::emit_module(&[norm(&Target::sm_120())]).unwrap_err().contains("cannot target Cuda"));
    assert!(kir::cuda::emit_module(&[norm(&Target::gfx1152())]).is_err());
    assert!(kir::wgsl::emit_kernel(&norm(&Target::gfx1152())).is_err());
    for f in [kir::Feature::CpAsync, kir::Feature::Mma16816, kir::Feature::Fp8Mma, kir::Feature::BlockScaledFp4, kir::Feature::Tma, kir::Feature::Subgroups] {
        assert!(!Target::gfx1152().has(f), "{f:?}");
    }
    let wgsl_norm = norm(&Target::wgpu_baseline());
    let mut moved = wgsl_norm.clone();
    moved.target = Target::gfx1152();
    assert!(kir::hip::emit_module(&[moved]).unwrap_err().contains("cannot run on Hip"));
}
