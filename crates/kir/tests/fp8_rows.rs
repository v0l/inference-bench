use kir::desc::{Description, Shape};
use kir::{Kernel, Target};

const WRITE: &str = include_str!("../../specrt/specs/kv_share_k_write.kir");
const OWN: &str = include_str!("../../specrt/specs/kv_share_own_attention.kir");
const SHARED: &str = include_str!("../../specrt/specs/kv_share_attention.kir");
const POOL: &str = include_str!("../../specrt/specs/qsa_index_pool.kir");

fn shape() -> Shape {
    let sizes = [
        ("heads", 4.0),
        ("kv_heads", 2.0),
        ("head_dim", 64.0),
        ("width", 64.0),
        ("q_dim", 256.0),
        ("qkv_row", 1024.0),
        ("k_layers", 3.0),
        ("near_k_layers", 2.0),
        ("near_sink", 4.0),
        ("near_window", 8.0),
        ("near_ring", 16.0),
        ("index_out", 32.0),
        ("index_pool_layers", 3.0),
        ("index_raw_layers", 3.0),
        ("index_heads", 4.0),
        ("index_head_dim", 64.0),
        ("index_ratio", 4.0),
        ("index_rot", 32.0),
        ("rotary_dim", 32.0),
        ("norm_eps", 1e-6),
    ];
    sizes.into_iter().fold(Shape::new().flag("norm_unit_offset", false), |s, (n, v)| s.num(n, v))
}

fn build(text: &str) -> Kernel {
    let toml = kirlang::convert::normalize(text).unwrap();
    Description::parse(&toml).unwrap().build(&Target::sm_120(), &shape()).unwrap()
}

fn cuda(k: &Kernel) -> String {
    kir::cuda::emit_module(std::slice::from_ref(k)).unwrap().to_string()
}

#[test]
fn an_fp8_state_write_stores_a_byte_per_value_and_one_scale_per_row() {
    let raw = build(WRITE);
    let source = cuda(&raw.clone().with_fp8_rows(1).unwrap());
    assert!(source.contains("constexpr int kv_share_k_write_dst_RAW = 1;"), "{source}");
    assert!(source.contains("kv_share_k_write_dst_ROWS * (64 + 4)"), "{source}");
    assert!(source.contains("amax / 448.0f"), "{source}");
    assert!(!cuda(&raw).contains("448"));
}

#[test]
fn fp8_scans_read_keys_and_values_through_their_scales() {
    for text in [OWN, SHARED] {
        let raw = build(text);
        let fp8 = raw.clone().with_fp8_rows(0).unwrap();
        assert_ne!(raw.describe(), fp8.describe());
        let source = cuda(&fp8);
        for scale in ["kv_at(kr, d, ksc", "kv_at(vr, 0 + d, vsc"] {
            assert!(source.contains(scale), "{scale}\n{source}");
        }
        assert!(!cuda(&raw).contains("ksc"));
    }
}

#[test]
fn a_split_past_the_layers_and_a_body_with_no_fp8_form_are_refused() {
    assert!(build(OWN).with_fp8_rows(4).unwrap_err().contains("f16 layers"));
    assert!(build(WRITE).with_fp8_rows(4).unwrap_err().contains("f16 layers"));
    assert!(build(POOL).with_fp8_rows(0).unwrap_err().contains("no fp8 form"));
}
