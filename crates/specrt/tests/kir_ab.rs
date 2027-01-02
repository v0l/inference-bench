use specrt::kir_ab::{self, Request};

#[test]
#[ignore = "needs a CUDA GPU with NVRTC"]
fn kir_ab_finds_equal_and_different_outputs() {
    let kernel = format!("{}/../kir/kernels/swiglu.kir", env!("CARGO_MANIFEST_DIR"));
    let dir = std::env::temp_dir().join(format!("kir-ab-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cubin = |act: &str| {
        let built = specrt::kir_build::source(&kernel, "sm_120", &["inter=3072".into(), format!("mlp_act={act}")]).unwrap();
        let path = dir.join(format!("{act}.cubin"));
        std::fs::write(&path, built.output(specrt::kir_build::Emit::Cubin, 1).unwrap()).unwrap();
        path.display().to_string()
    };
    let mut request = Request {
        old: cubin("silu"),
        new: cubin("silu"),
        kernel: Some("swiglu".into()),
        target: Some("sm_120".into()),
        sets: vec![],
        args: ["in:f32:24576", "out:f32:12288"].iter().map(|a| kir_ab::parse_arg(a).unwrap()).collect(),
        grid: [12, 4, 1],
        block: Some([256, 1, 1]),
        smem: None,
        rounds: 3,
        reps: 5,
        seed: 1,
        device: 0,
    };
    let same = kir_ab::run(&request).unwrap();
    assert!(same.differing.is_empty() && same.unstable.is_empty(), "{same}");
    request.new = cubin("gelu_tanh");
    let other = kir_ab::run(&request).unwrap();
    assert_eq!(other.exit_code(), kir_ab::OUTPUTS_DIFFER, "{other}");
    std::fs::remove_dir_all(&dir).unwrap();
}
