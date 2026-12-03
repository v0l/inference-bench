use kir::Target;
use kir::attention::{AttentionKernel, AttentionShape, Family, RopeShape};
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

fn shape(head_dim: usize) -> AttentionShape {
    AttentionShape {
        heads: 16,
        kv_heads: 8,
        head_dim,
        qkv_row: 4096,
        output_gate: false,
        qk_norm: true,
        qk_norm_unit: false,
        eps: 1e-6,
        rope: RopeShape { rotary_dim: head_dim, theta: 1e6, kind: 0, factor: 1.0, low: 1.0, high: 1.0, original: 1.0, mscale: 1.0, freq_factors: vec![], mrope: None, interleaved: false },
        kv_layers: 4,
        kv_planes: 1,
        kv_fp8: false,
        kv_f16_layers: 0,
        query_scale: 1.0 / (head_dim as f64).sqrt(),
        softcap: 0.0,
        local_theta: 10000.0,
        local_rope: vec![false; 4],
        bidirectional: false,
        nope: vec![false; 4],
    }
}

#[test]
fn flash_simdgroup_golden() {
    let k = AttentionKernel::new(&Target::named("apple7").unwrap(), Family::FlashSimdgroup, shape(128)).unwrap();
    assert_eq!(k.threads, 128);
    assert!(k.smem_bytes <= 32 * 1024);
    golden("msl_flash/flash_prefill_128.metal", &kir::msl_flash::emit(&k).unwrap());
}

#[test]
fn flash_simdgroup_is_msl_only_and_refuses_unfit_heads() {
    assert!(AttentionKernel::new(&Target::sm_120(), Family::FlashSimdgroup, shape(128)).is_err());
    let err = AttentionKernel::new(&Target::named("apple7").unwrap(), Family::FlashSimdgroup, shape(100)).unwrap_err();
    assert!(err.to_string().contains("multiple of 8"), "{err}");
    let err = AttentionKernel::new(&Target::named("apple7").unwrap(), Family::FlashSimdgroup, shape(256)).unwrap_err();
    assert!(err.to_string().contains("threadgroup memory"), "{err}");
}
