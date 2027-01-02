use anyhow::{Result, anyhow};
use kir::desc::Shape;

pub const SAMPLE: &str = "kernels/sample.kir";
pub const DRAFT: &str = "kernels/draft.kir";
pub const DRAFT_STREAMS: &str = "kernels/draft_streams.kir";
pub const DUPLEX: &str = "kernels/duplex.kir";
pub const PROBES: &str = "kernels/probes.kir";
pub const SILU_SWEEP: &str = "kernels/silu_sweep.kir";
pub const SPIN_FOREVER: &str = "spin_forever";

pub fn kernels(file: &str, target: &kir::Target, shape: &Shape) -> Result<Vec<kir::Kernel>> {
    let linked = kirlang::link::link(file, &crate::spec::embedded_source).map_err(|e| anyhow!("{e}"))?;
    let mut module = linked.module;
    module.kernels.retain(|k| linked.own.contains(&k.name.text));
    kirlang::lower(&module, target, shape).map_err(|e| anyhow!("{file}: {e}"))
}

pub fn source(kernels: &[kir::Kernel]) -> Result<kir::KirSource> {
    kir::cuda::emit_module(kernels).map_err(|e| anyhow!("{e}"))
}

pub fn probe(name: &str, target: &kir::Target) -> Result<kir::Kernel> {
    kernels(PROBES, target, &Shape::new())?.into_iter().find(|k| k.name == name).ok_or_else(|| anyhow!("{PROBES} has no kernel {name}"))
}

pub fn sampling(vocab: usize, target: &kir::Target) -> Result<Vec<kir::Kernel>> {
    kernels(SAMPLE, target, &sampling_shape(vocab))
}

fn sampling_shape(vocab: usize) -> Shape {
    use kir::prims;
    [
        ("vocab", vocab),
        ("argmax_threads", prims::ARGMAX_THREADS as usize),
        ("sample_params", prims::SAMPLE_PARAMS),
        ("topk_bins", prims::TOPK_BINS),
        ("topk_chunk", prims::TOPK_CHUNK),
        ("topp_candidates", prims::TOPP_CANDIDATES),
        ("topp_steps", prims::TOPP_STEPS),
    ]
    .into_iter()
    .fold(Shape::new(), |s, (n, v)| s.num(n, v as f64))
}

pub fn drafting(spec: &crate::spec::Spec, target: &kir::Target) -> Result<Vec<kir::Kernel>> {
    if spec.speculative().is_none() {
        return Ok(Vec::new());
    }
    let shape = sampling_shape(spec.dims.vocab).num("hidden", spec.dims.hidden as f64).num("norm_eps", spec.norm.eps);
    let mut out = kernels(DRAFT, target, &shape)?;
    if spec.linear_attention.is_some() && spec.streamed_mtp() {
        out.extend(kernels(DRAFT_STREAMS, target, &shape)?);
    }
    Ok(out)
}

pub fn duplex(spec: &crate::spec::Spec, latent: usize, target: &kir::Target) -> Result<Vec<kir::Kernel>> {
    let shape = Shape::new().num("hidden", spec.dims.hidden as f64).num("vocab", spec.dims.vocab as f64).num("latent", latent as f64);
    kernels(DUPLEX, target, &shape)
}
