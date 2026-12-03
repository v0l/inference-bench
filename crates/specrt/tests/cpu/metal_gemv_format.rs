use specrt::wgsl::{Constant, GemvKey, msl_gemv, packed_gemv_format};

fn apple() -> kir::Target {
    kir::Target::apple(9, 16, 32 * 1024, kir::Target::apple_features(9))
}

fn constants(format: Option<u32>, bf16: bool) -> Vec<(u32, Constant)> {
    msl_gemv(&apple(), GemvKey { bf16, n: 4096, k: 4096, residual: false, bias: false, format }).unwrap().0.constants
}

#[test]
fn q4_k_and_q6_k_tables_pick_their_wide_path() {
    assert_eq!(packed_gemv_format(&[0, 8, 16]), Some(kir::msl_gemv::FORMAT_Q4_K));
    assert_eq!(packed_gemv_format(&[2, 10]), Some(kir::msl_gemv::FORMAT_Q6_K));
}

#[test]
fn mixed_and_other_formats_leave_the_constant_unset() {
    assert_eq!(packed_gemv_format(&[0, 2]), None);
    assert_eq!(packed_gemv_format(&[1, 9]), None);
    assert_eq!(packed_gemv_format(&[3]), None);
    assert_eq!(packed_gemv_format(&[]), None);
}

#[test]
fn the_pipeline_carries_the_format_constant() {
    let set = constants(Some(kir::msl_gemv::FORMAT_Q6_K), false);
    assert!(set.iter().any(|(i, c)| *i == kir::msl_gemv::FORMAT_CONSTANT_INDEX && matches!(c, Constant::Uint(2))));
    assert!(constants(None, false).iter().all(|(i, _)| *i != kir::msl_gemv::FORMAT_CONSTANT_INDEX));
    assert!(constants(Some(0), true).iter().all(|(i, _)| *i != kir::msl_gemv::FORMAT_CONSTANT_INDEX));
}
