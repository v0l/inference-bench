use kir::Target;
use kir::moe::{Family, MoeKernel, MoeShape};

fn shape(input_norm: bool) -> MoeShape {
    MoeShape {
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
        input_norm,
        split_input: false,
        expert_scale: false,
        fp8_channel: false,
    }
}

#[test]
fn the_route_picks_the_image_bias_for_image_tokens_only_when_the_shape_asks() {
    let mut s = shape(true);
    s.score_bias = true;
    let plain = kir::cuda::emit_moe(&[MoeKernel::new(&Target::sm_120(), Family::Experts, s.clone()).unwrap()]).unwrap().into_string();
    assert!(plain.contains("constexpr bool MOE_IMAGE_BIAS = false;") && !plain.contains("bias_vl") || !plain.contains("const float* bias_vl"));
    s.image_bias = true;
    let image = kir::cuda::emit_moe(&[MoeKernel::new(&Target::sm_120(), Family::Experts, s).unwrap()]).unwrap().into_string();
    assert!(image.contains("constexpr bool MOE_IMAGE_BIAS = true;"));
    assert!(image.contains("int first, const float* bias_vl, int image_id)"));
    assert!(image.contains("tokens[t] == image_id ? bias_vl[e] : bias[e]"));
}

fn source(input_norm: bool) -> String {
    let k = MoeKernel::new(&Target::sm_120(), Family::Experts, shape(input_norm)).unwrap();
    kir::cuda::emit_moe(&[k]).unwrap().into_string()
}

#[test]
fn the_route_norms_its_input_only_when_the_shape_asks() {
    let normed = source(true);
    assert!(normed.contains("constexpr bool MOE_INPUT_NORM = true;"), "{normed}");
    let raw = source(false);
    assert!(raw.contains("constexpr bool MOE_INPUT_NORM = false;"), "{raw}");
    assert!(raw.contains("float inv = MOE_INPUT_NORM ? rsqrtf(total / HIDDEN + EPS) : 1.0f;"), "{raw}");
    assert!(raw.contains("float v = MOE_INPUT_NORM ? xr[i] * inv * ln[i] : xr[i];"), "{raw}");
    assert_ne!(MoeKernel::new(&Target::sm_120(), Family::Experts, shape(true)).unwrap().hash(), MoeKernel::new(&Target::sm_120(), Family::Experts, shape(false)).unwrap().hash());
}
