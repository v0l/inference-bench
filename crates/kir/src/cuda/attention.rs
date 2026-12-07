use crate::attention::{AttentionError, AttentionKernel, Family, constants};

#[path = "attention/combine.rs"]
mod combine;
#[path = "attention/common.rs"]
mod common;
#[path = "attention/decode.rs"]
mod decode;
#[path = "attention/decode_common.rs"]
mod decode_common;
#[path = "attention/flash_legacy.rs"]
mod flash_legacy;
#[path = "attention/flash_mma.rs"]
mod flash_mma;
#[path = "attention/mma.rs"]
mod mma;
#[path = "attention/prim.rs"]
pub(crate) mod prim;
#[path = "attention/scan_tile.rs"]
pub(crate) mod scan_tile;
#[path = "attention/split.rs"]
mod split;

pub fn emit_attention_library(shape: &crate::attention::AttentionShape, target: &crate::Target) -> Result<crate::KirSource, AttentionError> {
    let mut out = constants(shape, &[], target);
    out.push('\n');
    out.push_str(&crate::rope::inv_freq_fn(crate::layout::Dialect::Cuda, &[1, 2, 3, 4]));
    out.push('\n');
    out.push_str(&common::body(shape));
    Ok(crate::KirSource::emitted(out))
}

pub fn emit_attention(kernels: &[AttentionKernel]) -> Result<crate::KirSource, AttentionError> {
    let Some(first) = kernels.first() else { return Ok(crate::KirSource::default()) };
    for k in kernels {
        k.validate()?;
        if k.shape != first.shape {
            return Err(AttentionError(format!("{}: kernels of one module must share a shape", k.family.block())));
        }
    }
    let families: Vec<Family> = kernels.iter().map(|k| k.family).collect();
    let has = |f: Family| families.contains(&f);
    let mut out = constants(&first.shape, &families, &first.target);
    let mut push = |s: &str| {
        out.push('\n');
        out.push_str(s);
    };
    push(&crate::rope::inv_freq_fn(crate::layout::Dialect::Cuda, &[1, 2, 3, 4]));
    push(&common::body(&first.shape));
    if has(Family::SplitDecode) {
        push(&split::body());
    }
    if has(Family::FlashLegacy) {
        push(&flash_legacy::body());
    }
    if has(Family::FlashMma) || has(Family::GroupedDecode) {
        push(&mma::body());
    }
    if has(Family::GroupedDecode) {
        push(&decode_common::body());
        push(&combine::body());
    }
    if has(Family::FlashMma) {
        push(&flash_mma::body());
    }
    if has(Family::GroupedDecode) {
        push(&decode::body());
    }
    Ok(crate::KirSource::emitted(out))
}
