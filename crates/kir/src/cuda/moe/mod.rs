use crate::moe::{Family, MoeKernel};

mod gemv;
mod mma;
mod mma8;
mod mma_bf16;
mod prim;
mod route;

fn experts(k: &MoeKernel) -> String {
    let mut out = prim::constants(&k.shape);
    out.push_str(&gemv::gemv(if k.shape.fp8_channel { 1 } else { crate::gemm::FP8_BLOCK }, k.shape.block_shared_bf16));
    out.push_str(&route::route_logits(k.shape.split_input, k.target.sm_count));
    out.push_str(&route::route(k.shape.expert_scale, k.shape.image_bias));
    out.push_str(&gemv::pair_entries());
    out.push_str(&route::combine());
    out.push_str(&route::scale_inputs());
    out.push_str(&route::permute());
    out.push_str(&gemv::grouped());
    out.push_str(&gemv::group_entries());
    out
}

pub fn emit_moe(kernels: &[MoeKernel]) -> Result<crate::KirSource, String> {
    let mut out = String::new();
    let mut trellis_prims = false;
    for k in kernels {
        k.validate()?;
        if matches!(k.family, Family::ExpertsTrellis | Family::ExpertTrellisTable | Family::ExpertTrellisGrouped) && !std::mem::replace(&mut trellis_prims, true) {
            out.push_str(&super::trellis::moe_trellis_prims(k.shape.pair1));
        }
        match k.family {
            Family::Experts => out.push_str(&experts(k)),
            Family::ExpertTable => {
                out.push_str(&gemv::table_gemv());
                out.push_str(&gemv::table_entries());
            }
            Family::ExpertsGgml => out.push_str(&gemv::ggml_experts()),
            Family::ExpertsTrellis => out.push_str(&super::trellis::moe_trellis_kernels(false, k.shape.pair1, crate::moe::trellis_threads(&k.target))),
            Family::ExpertTrellisTable => out.push_str(&super::trellis::moe_trellis_kernels(true, k.shape.pair1, crate::moe::trellis_threads(&k.target))),
            Family::ExpertTrellisGrouped => out.push_str(&super::trellis::moe_trellis_grouped(k.shape.pair1, crate::moe::trellis_threads(&k.target))),
            Family::GroupedMma => {
                out.push('\n');
                out.push_str(&mma::grouped(false));
            }
            Family::GroupedMx => {
                out.push('\n');
                out.push_str(&mma::grouped(true));
            }
            Family::GroupedMmaBf16 => {
                out.push('\n');
                out.push_str(&mma_bf16::grouped());
            }
            Family::GroupedMmaFp8 => {
                out.push('\n');
                out.push_str(&mma8::grouped());
            }
        }
    }
    Ok(crate::KirSource::emitted(out))
}
