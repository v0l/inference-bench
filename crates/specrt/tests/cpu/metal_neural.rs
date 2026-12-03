use specrt::wgsl::{GemvKey, msl_gemm};

fn kernel(target: &kir::Target) -> specrt::wgsl::WgslKernel {
    msl_gemm(target, GemvKey { bf16: true, n: 4096, k: 4096, residual: false, bias: false, format: None }).unwrap().0
}

fn apple(family: u32) -> kir::Target {
    kir::Target::apple(family, 16, 32 * 1024, kir::Target::apple_features(family))
}

#[test]
fn only_family_10_gets_the_matmul2d_mainloop_and_the_metal4_compile() {
    for family in [7, 8, 9] {
        let k = kernel(&apple(family));
        assert!(!k.source.contains("matmul2d"), "apple{family}");
        assert!(!k.needs_metal4(), "apple{family}");
    }
    let k = kernel(&apple(10));
    assert!(k.source.contains("matmul2d"));
    assert!(k.needs_metal4());
}
