use kir::dequant::Affine;
use specrt::codegen::{Module, WeightKind, select};
use specrt::gemm::weight_format;
use specrt::spec::{Quant, Spec};

fn mlx_spec(config_tail: &str) -> Spec {
    let json = format!(
        r#"{{"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2","hidden_act":"silu","hidden_size":896,"intermediate_size":4864,"num_attention_heads":14,"num_hidden_layers":2,"num_key_value_heads":2,"rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true,"torch_dtype":"bfloat16","vocab_size":1024,"max_position_embeddings":4096{config_tail}}}"#
    );
    Spec::from_hf_config(&json).unwrap()
}

#[test]
fn an_mlx_config_selects_the_affine_weight_kind_and_the_gemv_family() {
    let spec = mlx_spec(r#","quantization":{"group_size":64,"bits":4}"#);
    assert_eq!(spec.quant, Quant::Affine);
    let kind = specrt::plan::weight_kind(&spec, spec.quant);
    let WeightKind::Affine(q) = kind else { panic!("{kind:?}") };
    assert_eq!((q.bits, q.group), (4, 64));
    let wf = kind.format();
    assert_eq!(wf, weight_format(&spec, Quant::Affine));
    assert!(matches!(wf, kir::gemm::WeightFormat::Affine(a) if a == Affine { scale: kir::Scalar::F32, ..Affine::mlx(4, 64, kir::Scalar::F32) }));
    let target = kir::Target::sm_120();
    for linear in ["qkv", "o", "gate_up", "down"] {
        let g = specrt::gemm::gemv(&spec, linear, kind, false).unwrap_or_else(|| panic!("no decode gemv for {linear}"));
        assert_eq!(g.rows_per_block, 8, "{linear}");
        let heavy = kir::heavy::Heavy::new(g.name, kir::heavy::Family::Gemv { wf }, kir::heavy::Problem { n: g.rows, k: 64, act: kir::Activation::Silu }, None);
        assert!(matches!(heavy.family, kir::heavy::Family::Gemv { wf: kir::gemm::WeightFormat::Affine(_) }));
        let _ = &target;
    }
}

#[test]
fn the_gate_up_act_and_norm_gemvs_are_generated_for_affine_weights() {
    let spec = mlx_spec(r#","quantization":{"group_size":64,"bits":4}"#);
    let target = kir::Target::sm_120();
    let m = Module::generate(&spec, 256).unwrap();
    let src = m.source.to_string();
    for needle in ["DecAffine_b4_g64_f32_bias_lsb", "gate_up_act", "qkv_proj_norm", "affine_dequant_bf16"] {
        assert!(src.contains(needle), "{needle} is not in the generated module");
    }
    for linear in ["qkv", "o", "gate_up", "down"] {
        let c = select(&spec, &target, linear, 512, specrt::plan::weight_kind(&spec, spec.quant)).unwrap();
        assert_eq!(c.path, specrt::codegen::GemmPath::Affb, "{linear} prefill dequantises to bf16 first");
        assert_eq!(c.quant, Some("affine_dequant_bf16"));
    }
}

#[test]
fn a_config_with_a_method_key_stays_off_the_affine_path() {
    let json = r#"{"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2","hidden_act":"silu","hidden_size":896,"intermediate_size":4864,"num_attention_heads":14,"num_hidden_layers":2,"num_key_value_heads":2,"rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true,"torch_dtype":"bfloat16","vocab_size":1024,"quantization_config":{"quant_method":"gptq","bits":4,"group_size":128}}"#;
    let err = Spec::from_hf_config(json).unwrap_err().to_string();
    assert!(err.contains("gptq") && err.contains("not supported"), "{err}");
}
