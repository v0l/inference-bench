use crate::codegen::Module;
use crate::jit::Jit;
use crate::vision::{Patches, VisionConfig};
use crate::weights::{Checkpoint, bf16_to_f32};
use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use std::collections::BTreeMap;
use std::sync::Arc;

use kir::vision::{FLASH_BQ, FLASH_THREADS, GEMM_BM, GEMM_BN, GEMM_SMEM, GEMM_THREADS, KERNELS, head_pad};

fn flash_smem(head_dim: usize) -> u32 {
    kir::vision::VisionKernel { target: crate::codegen::default_target(), head_dim, precise: false, tiled: false, padded: false, joint: false }.flash_smem()
}
pub const WORKSPACE_PATCHES: usize = 4800;

const LAYERNORM_EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 10000.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    None,
    GeluTanh,
    GeluErf,
}

impl Act {
    fn code(self) -> i32 {
        match self {
            Act::None => 0,
            Act::GeluTanh => 1,
            Act::GeluErf => 2,
        }
    }

    pub fn from_config(name: Option<&str>) -> Result<Self> {
        match name.unwrap_or("gelu_pytorch_tanh") {
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" => Ok(Act::GeluTanh),
            "gelu" => Ok(Act::GeluErf),
            other => bail!("vision hidden_act {other} is not supported"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum VisionOp {
    PatchEmbed,
    Norm { block: usize, which: u8 },
    Qkv { block: usize },
    Rope,
    Attention,
    Proj { block: usize },
    MlpUp { block: usize },
    MlpDown { block: usize },
    Merger,
    Pool,
    Shuffle,
    Adapter,
    FinalNorm,
    Align,
    DeepstackMerger { index: usize, after_block: usize },
}

impl VisionOp {
    pub fn label(&self) -> String {
        match self {
            VisionOp::PatchEmbed => "patch embed + pos embed".into(),
            VisionOp::Norm { block, which } => format!("block {block} norm{which}"),
            VisionOp::Qkv { block } => format!("block {block} qkv"),
            VisionOp::Rope => "2d rope".into(),
            VisionOp::Attention => "attention per frame".into(),
            VisionOp::Proj { block } => format!("block {block} proj"),
            VisionOp::MlpUp { block } => format!("block {block} mlp up"),
            VisionOp::MlpDown { block } => format!("block {block} mlp down"),
            VisionOp::Merger => "patch merger".into(),
            VisionOp::Pool => "post norm, average pool, soft embedding norm, projector".into(),
            VisionOp::Shuffle => "post norm, pixel shuffle".into(),
            VisionOp::Adapter => "adapter mlp, projector".into(),
            VisionOp::FinalNorm => "final rmsnorm".into(),
            VisionOp::Align => "unfold, aligner mlp, span delimiters".into(),
            VisionOp::DeepstackMerger { index, after_block } => format!("deepstack merger {index} after block {after_block}"),
        }
    }
}

pub fn plan(cfg: &VisionConfig) -> Vec<VisionOp> {
    crate::graph::Graph::decoder().vision_plan(cfg).expect("the embedded decoder graph lowers the vision tower")
}

struct Linear {
    w: CudaSlice<u16>,
    b: CudaSlice<u16>,
    rows: usize,
    cols: usize,
}

struct Norm {
    w: CudaSlice<u16>,
    b: CudaSlice<u16>,
}

struct Block {
    norm1: Norm,
    norm2: Norm,
    qkv: Linear,
    proj: Linear,
    up: Linear,
    down: Linear,
}

struct Merger {
    norm: Norm,
    up: Linear,
    down: Linear,
    post_shuffle_norm: bool,
}

struct Pool {
    post: Norm,
    soft_norm: CudaSlice<f32>,
    proj: Linear,
    kernel: usize,
    side: usize,
    eps: f32,
}

pub struct VisionEncoder {
    stream: Arc<CudaStream>,
    mma: CudaFunction,
    split: CudaFunction,
    layernorm: CudaFunction,
    pos: CudaFunction,
    rope_pack: CudaFunction,
    flash: CudaFunction,
    cfg: VisionConfig,
    act: Act,
    patch: Linear,
    pos_embed: CudaSlice<f32>,
    blocks: Vec<Block>,
    merger: Option<Merger>,
    pool: Option<Pool>,
    pool_fn: CudaFunction,
    tiled: Option<Tiled>,
    padded: Option<Padded>,
    deepstack: Vec<Merger>,
    workspace: std::sync::Mutex<Workspace>,
    ops: Vec<VisionOp>,
    max_patches: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VisionPrecision {
    #[default]
    Fast,
    Exact,
}

pub struct VisionOutput {
    pub embeds: Vec<f32>,
    pub deepstack: Vec<Vec<f32>>,
    pub tokens: usize,
}

struct Planes {
    hi: CudaSlice<u16>,
    lo: CudaSlice<u16>,
}

impl Planes {
    fn new(s: &Arc<CudaStream>, n: usize) -> Result<Self> {
        Ok(Planes { hi: unsafe { s.alloc::<u16>(n) }?, lo: unsafe { s.alloc::<u16>(n) }? })
    }
}

enum Out<'a> {
    Store(&'a mut CudaSlice<f32>),
    AddInPlace(&'a mut CudaSlice<f32>),
    Split(&'a mut Planes),
}

pub fn encoder_module(cfg: &VisionConfig, precision: VisionPrecision, target: &kir::Target) -> Result<Module> {
    let head_dim = cfg.hidden_size / cfg.num_heads.max(1);
    module(head_dim, precision == VisionPrecision::Exact, cfg.tiled(), cfg.padded(), target)
}

fn module(head_dim: usize, precise: bool, tiled: bool, padded: bool, target: &kir::Target) -> Result<Module> {
    let mut k = kir::vision::VisionKernel::new(target, head_dim, precise).map_err(anyhow::Error::msg)?;
    let mut kernels = KERNELS.to_vec();
    if tiled {
        k = k.tiled();
        kernels.extend_from_slice(kir::vision::TILED_KERNELS);
    }
    if padded {
        k = k.padded();
        kernels.extend_from_slice(kir::vision::PADDED_KERNELS);
    }
    let source = kir::cuda::emit_vision(&k).map_err(anyhow::Error::msg)?;
    Ok(Module { source, kernels, smem: BTreeMap::new(), arch_features: false, kir_hash: k.hash() })
}

struct Padded {
    final_norm: Norm,
    up: Linear,
    down: Linear,
    glu: CudaFunction,
    unfold: CudaFunction,
    delimiters: [Vec<f32>; 3],
    ratio: usize,
}

struct Tiled {
    assemble: CudaFunction,
    rope_pairs: CudaFunction,
    layernorm_f32: CudaFunction,
    shuffle_norm: CudaFunction,
    cls: CudaSlice<f32>,
    pre: Norm,
    post: Norm,
    adapter_up: Linear,
    adapter_down: Linear,
    proj: Linear,
    theta: f32,
}

fn tiled_prefix(ck: &Checkpoint) -> Option<&'static str> {
    ["vision_model", "model.vision_model"].into_iter().find(|p| ck.has(&format!("{p}.patch_embedding.linear.weight")))
}

fn tiled_projector_prefix(ck: &Checkpoint) -> &'static str {
    if ck.has("model.multi_modal_projector.linear_1.weight") { "model.multi_modal_projector" } else { "multi_modal_projector" }
}

fn bias_free(stream: &Arc<CudaStream>, ck: &Checkpoint, name: &str, rows: usize, cols: usize) -> Result<Linear> {
    ensure!(cols.is_multiple_of(8) && rows.is_multiple_of(2), "{name}: {rows}x{cols} is not a multiple of the mma tile steps");
    Ok(Linear { w: upload(stream, ck, name, &[rows, cols])?, b: stream.clone_htod(&vec![0u16; rows])?, rows, cols })
}

fn first_present(ck: &Checkpoint, names: &[String]) -> Result<String> {
    names.iter().find(|n| ck.has(n)).cloned().with_context(|| format!("the checkpoint has none of {names:?}"))
}

fn padded_name(ck: &Checkpoint, stem: &str, renames: &[(&str, &str)]) -> Result<String> {
    let mut names = vec![format!("{stem}.weight")];
    let mut renamed = stem.to_string();
    for (from, to) in renames {
        renamed = renamed.replace(from, to);
    }
    names.push(format!("{renamed}.weight"));
    first_present(ck, &names).map(|n| n.trim_end_matches(".weight").to_string())
}

fn rms_norm_weights(stream: &Arc<CudaStream>, ck: &Checkpoint, name: &str, width: usize) -> Result<Norm> {
    Ok(Norm { w: upload(stream, ck, name, &[width])?, b: stream.clone_htod(&vec![0u16; width])? })
}

fn host_vector(ck: &Checkpoint, name: &str, width: usize) -> Result<Vec<f32>> {
    Ok(ck.bf16(name, &[width])?.iter().map(|&v| bf16_to_f32(v)).collect())
}

fn padded_parts(stream: &Arc<CudaStream>, ck: &Checkpoint, cfg: &VisionConfig, loaded: &crate::jit::Loaded) -> Result<(Linear, Vec<Block>, Padded)> {
    let hidden = cfg.hidden_size;
    let raw = cfg.in_channels.unwrap_or(3) * cfg.patch_size * cfg.patch_size;
    let cols = raw.div_ceil(8) * 8;
    let proj = ck.bf16("vision.patch_embed.proj.weight", &[hidden, raw])?;
    let patch = Linear { w: stream.clone_htod(&padded_columns(&proj, hidden, raw, cols))?, b: upload(stream, ck, "vision.patch_embed.proj.bias", &[hidden])?, rows: hidden, cols };
    let mut blocks = Vec::with_capacity(cfg.depth);
    for i in 0..cfg.depth {
        let b = format!("vision.blocks.{i}");
        let rename = [(".attn.", ".self_attn."), (".w1", ".gate_proj"), (".w2", ".down_proj")];
        let (qkv, wo) = (padded_name(ck, &format!("{b}.attn.wqkv"), &rename)?, padded_name(ck, &format!("{b}.attn.wo"), &rename)?);
        let (w1, w2) = (padded_name(ck, &format!("{b}.mlp.w1"), &rename)?, padded_name(ck, &format!("{b}.mlp.w2"), &rename)?);
        blocks.push(Block {
            norm1: rms_norm_weights(stream, ck, &format!("{b}.norm1.weight"), hidden)?,
            norm2: rms_norm_weights(stream, ck, &format!("{b}.norm2.weight"), hidden)?,
            qkv: linear(stream, ck, &qkv, 3 * hidden, hidden)?,
            proj: linear(stream, ck, &wo, hidden, hidden)?,
            up: bias_free(stream, ck, &format!("{w1}.weight"), 2 * cfg.intermediate_size, hidden)?,
            down: bias_free(stream, ck, &format!("{w2}.weight"), hidden, cfg.intermediate_size)?,
        });
    }
    let ratio = cfg.downsample_ratio.context("vision_config has no downsample_ratio")?;
    let out = cfg.out_hidden_size;
    let padded = Padded {
        final_norm: rms_norm_weights(stream, ck, "vision.norm.weight", hidden)?,
        up: linear(stream, ck, &padded_name(ck, "aligner.w1", &[(".w1", ".gate_proj")])?, out, hidden * ratio * ratio)?,
        down: linear(stream, ck, &padded_name(ck, "aligner.w2", &[(".w2", ".down_proj")])?, out, out)?,
        glu: loaded.function("vis_glu")?,
        unfold: loaded.function("vis_unfold")?,
        delimiters: [host_vector(ck, "image_start", out)?, host_vector(ck, "image_end", out)?, host_vector(ck, "image_newline", out)?],
        ratio,
    };
    Ok((patch, blocks, padded))
}

fn tiled_parts(stream: &Arc<CudaStream>, ck: &Checkpoint, cfg: &VisionConfig, loaded: &crate::jit::Loaded) -> Result<(Linear, CudaSlice<f32>, Vec<Block>, Tiled)> {
    let p = tiled_prefix(ck).context("the checkpoint has no vision tower tensors")?;
    let hidden = cfg.hidden_size;
    let raw = cfg.in_channels.unwrap_or(3) * cfg.patch_size * cfg.patch_size;
    let cols = raw.div_ceil(8) * 8;
    let linear_w = ck.bf16(&format!("{p}.patch_embedding.linear.weight"), &[hidden, raw])?;
    let patch = Linear { w: stream.clone_htod(&padded_columns(&linear_w, hidden, raw, cols))?, b: stream.clone_htod(&vec![0u16; hidden])?, rows: hidden, cols };
    let side = cfg.side();
    let positions = ck.bf16(&format!("{p}.positional_embedding_vlm"), &[side * side + 1, hidden])?;
    let pos_embed = stream.clone_htod(&positions.iter().map(|&v| bf16_to_f32(v)).collect::<Vec<f32>>())?;
    let cls = stream.clone_htod(&ck.bf16(&format!("{p}.class_embedding"), &[hidden])?.iter().map(|&v| bf16_to_f32(v)).collect::<Vec<f32>>())?;
    let mut blocks = Vec::with_capacity(cfg.depth);
    for i in 0..cfg.depth {
        let b = format!("{p}.model.layers.{i}");
        let qkv: Vec<String> = ["q_proj", "k_proj", "v_proj"].iter().map(|n| format!("{b}.self_attn.{n}")).collect();
        blocks.push(Block {
            norm1: norm(stream, ck, &format!("{b}.input_layernorm"), hidden)?,
            norm2: norm(stream, ck, &format!("{b}.post_attention_layernorm"), hidden)?,
            qkv: stacked(stream, ck, &qkv, hidden, hidden)?,
            proj: linear(stream, ck, &format!("{b}.self_attn.o_proj"), hidden, hidden)?,
            up: linear(stream, ck, &format!("{b}.mlp.fc1"), cfg.intermediate_size, hidden)?,
            down: linear(stream, ck, &format!("{b}.mlp.fc2"), hidden, cfg.intermediate_size)?,
        });
    }
    let (proj_in, proj_out) = (cfg.projector_input_dim.context("projector_input_dim")?, cfg.projector_output_dim.context("projector_output_dim")?);
    let mp = tiled_projector_prefix(ck);
    let tiled = Tiled {
        assemble: loaded.function("vis_assemble")?,
        rope_pairs: loaded.function("vis_rope_pairs")?,
        layernorm_f32: loaded.function("vis_layernorm_f32")?,
        shuffle_norm: loaded.function("vis_shuffle_norm")?,
        cls,
        pre: norm(stream, ck, &format!("{p}.layernorm_pre"), hidden)?,
        post: norm(stream, ck, &format!("{p}.layernorm_post"), hidden)?,
        adapter_up: bias_free(stream, ck, &format!("{p}.vision_adapter.mlp.fc1.weight"), proj_in, 4 * hidden)?,
        adapter_down: bias_free(stream, ck, &format!("{p}.vision_adapter.mlp.fc2.weight"), proj_out, proj_out)?,
        proj: bias_free(stream, ck, &format!("{mp}.linear_1.weight"), cfg.out_hidden_size, proj_out)?,
        theta: cfg.rope_theta.unwrap_or(10000.0) as f32,
    };
    Ok((patch, pos_embed, blocks, tiled))
}

fn prefix(ck: &Checkpoint) -> Result<&'static str> {
    for p in ["model.visual", "visual"] {
        if ck.has(&format!("{p}.patch_embed.proj.weight")) {
            return Ok(p);
        }
    }
    bail!("the checkpoint has no vision tensors")
}

pub fn has_tower(ck: &Checkpoint, cfg: &VisionConfig) -> bool {
    if cfg.padded() {
        ck.has("vision.patch_embed.proj.weight")
    } else if cfg.tiled() {
        tiled_prefix(ck).is_some()
    } else if cfg.pooled() {
        pooled_prefix(ck).is_some()
    } else {
        prefix(ck).is_ok()
    }
}

fn pooled_prefix(ck: &Checkpoint) -> Option<&'static str> {
    ["vision_tower.vision_model", "model.vision_tower.vision_model", "model.vision_tower", "vision_tower"].into_iter().find(|p| ck.has(&format!("{p}.embeddings.patch_embedding.weight")))
}

fn projector_prefix(ck: &Checkpoint) -> &'static str {
    if ck.has("model.multi_modal_projector.mm_input_projection_weight") { "model.multi_modal_projector" } else { "multi_modal_projector" }
}

fn stacked(stream: &Arc<CudaStream>, ck: &Checkpoint, bases: &[String], rows: usize, cols: usize) -> Result<Linear> {
    let mut w: Vec<u16> = Vec::with_capacity(bases.len() * rows * cols);
    let mut b: Vec<u16> = Vec::with_capacity(bases.len() * rows);
    for base in bases {
        w.extend_from_slice(ck.bf16(&format!("{base}.weight"), &[rows, cols]).with_context(|| base.clone())?.as_ref());
        b.extend_from_slice(ck.bf16(&format!("{base}.bias"), &[rows]).with_context(|| base.clone())?.as_ref());
    }
    Ok(Linear { w: stream.clone_htod(&w)?, b: stream.clone_htod(&b)?, rows: bases.len() * rows, cols })
}

fn padded_columns(w: &[u16], rows: usize, cols: usize, to: usize) -> Vec<u16> {
    let mut out = vec![0u16; rows * to];
    for r in 0..rows {
        out[r * to..r * to + cols].copy_from_slice(&w[r * cols..(r + 1) * cols]);
    }
    out
}

fn pooled_parts(stream: &Arc<CudaStream>, ck: &Checkpoint, cfg: &VisionConfig) -> Result<(Linear, CudaSlice<f32>, Vec<Block>, Pool)> {
    let p = pooled_prefix(ck).context("the checkpoint has no SigLIP tensors")?;
    let hidden = cfg.hidden_size;
    let channels = cfg.in_channels.unwrap_or(3);
    let raw = channels * cfg.patch_size * cfg.patch_size;
    let cols = raw.div_ceil(8) * 8;
    let conv = ck.bf16(&format!("{p}.embeddings.patch_embedding.weight"), &[hidden, channels, cfg.patch_size, cfg.patch_size])?;
    let patch = Linear { w: stream.clone_htod(&padded_columns(&conv, hidden, raw, cols))?, b: upload(stream, ck, &format!("{p}.embeddings.patch_embedding.bias"), &[hidden])?, rows: hidden, cols };
    let positions = ck.bf16(&format!("{p}.embeddings.position_embedding.weight"), &[cfg.num_position_embeddings, hidden])?;
    let positions: Vec<f32> = positions.iter().map(|&v| bf16_to_f32(v)).collect();
    let pos_embed = stream.clone_htod(&positions)?;
    let mut blocks = Vec::with_capacity(cfg.depth);
    for i in 0..cfg.depth {
        let b = format!("{p}.encoder.layers.{i}");
        let qkv: Vec<String> = ["q_proj", "k_proj", "v_proj"].iter().map(|n| format!("{b}.self_attn.{n}")).collect();
        blocks.push(Block {
            norm1: norm(stream, ck, &format!("{b}.layer_norm1"), hidden)?,
            norm2: norm(stream, ck, &format!("{b}.layer_norm2"), hidden)?,
            qkv: stacked(stream, ck, &qkv, hidden, hidden)?,
            proj: linear(stream, ck, &format!("{b}.self_attn.out_proj"), hidden, hidden)?,
            up: linear(stream, ck, &format!("{b}.mlp.fc1"), cfg.intermediate_size, hidden)?,
            down: linear(stream, ck, &format!("{b}.mlp.fc2"), hidden, cfg.intermediate_size)?,
        });
    }
    let mp = projector_prefix(ck);
    let soft = ck.bf16(&format!("{mp}.mm_soft_emb_norm.weight"), &[hidden])?;
    let soft_norm = stream.clone_htod(&soft.iter().map(|&v| 1.0 + bf16_to_f32(v)).collect::<Vec<f32>>())?;
    let out = cfg.out_hidden_size;
    let projection = ck.bf16(&format!("{mp}.mm_input_projection_weight"), &[hidden, out])?;
    let mut transposed = vec![0u16; out * hidden];
    for k in 0..hidden {
        for n in 0..out {
            transposed[n * hidden + k] = projection[k * out + n];
        }
    }
    let proj = Linear { w: stream.clone_htod(&transposed)?, b: stream.clone_htod(&vec![0u16; out])?, rows: out, cols: hidden };
    let pool = Pool { post: norm(stream, ck, &format!("{p}.post_layernorm"), hidden)?, soft_norm, proj, kernel: cfg.pool_kernel(), side: cfg.side(), eps: cfg.layer_norm_eps.unwrap_or(1e-6) as f32 };
    Ok((patch, pos_embed, blocks, pool))
}

fn upload(stream: &Arc<CudaStream>, ck: &Checkpoint, name: &str, shape: &[usize]) -> Result<CudaSlice<u16>> {
    let w = ck.bf16(name, shape).with_context(|| name.to_string())?;
    Ok(stream.clone_htod(w.as_ref())?)
}

fn linear(stream: &Arc<CudaStream>, ck: &Checkpoint, base: &str, rows: usize, cols: usize) -> Result<Linear> {
    ensure!(cols.is_multiple_of(8) && rows.is_multiple_of(2), "{base}: {rows}x{cols} is not a multiple of the mma tile steps");
    Ok(Linear { w: upload(stream, ck, &format!("{base}.weight"), &[rows, cols])?, b: upload(stream, ck, &format!("{base}.bias"), &[rows])?, rows, cols })
}

fn norm(stream: &Arc<CudaStream>, ck: &Checkpoint, base: &str, width: usize) -> Result<Norm> {
    Ok(Norm { w: upload(stream, ck, &format!("{base}.weight"), &[width])?, b: upload(stream, ck, &format!("{base}.bias"), &[width])? })
}

fn merger(stream: &Arc<CudaStream>, ck: &Checkpoint, base: &str, cfg: &VisionConfig, post_shuffle_norm: bool) -> Result<Merger> {
    let merged = cfg.hidden_size * cfg.spatial_merge_size * cfg.spatial_merge_size;
    Ok(Merger {
        norm: norm(stream, ck, &format!("{base}.norm"), if post_shuffle_norm { merged } else { cfg.hidden_size })?,
        up: linear(stream, ck, &format!("{base}.linear_fc1"), merged, merged)?,
        down: linear(stream, ck, &format!("{base}.linear_fc2"), cfg.out_hidden_size, merged)?,
        post_shuffle_norm,
    })
}

pub fn position_ids(grid: [usize; 3], merge: usize) -> Vec<(usize, usize)> {
    let [t, h, w] = grid;
    let mut frame = Vec::with_capacity(h * w);
    for bh in 0..h / merge {
        for bw in 0..w / merge {
            for mh in 0..merge {
                for mw in 0..merge {
                    frame.push((bh * merge + mh, bw * merge + mw));
                }
            }
        }
    }
    (0..t).flat_map(|_| frame.iter().copied()).collect()
}

fn axis_taps(index: usize, size: usize, side: usize) -> [(usize, f32); 2] {
    let src = if size > 1 { index as f32 * (side - 1) as f32 / (size - 1) as f32 } else { 0.0 };
    let floor = src.floor();
    let lo = (floor as usize).min(side - 1);
    let hi = (floor as usize + 1).min(side - 1);
    [(lo, (1.0 - (src - floor)).max(0.0)), (hi, (1.0 - (floor + 1.0 - src).abs()).max(0.0))]
}

pub fn position_taps(side: usize, grid: [usize; 3], merge: usize) -> (Vec<i32>, Vec<f32>) {
    let [_, h, w] = grid;
    let ids = position_ids(grid, merge);
    let mut taps = Vec::with_capacity(ids.len() * 4);
    let mut weights = Vec::with_capacity(ids.len() * 4);
    for &(row, col) in &ids {
        for (ri, rw) in axis_taps(row, h, side) {
            for (ci, cw) in axis_taps(col, w, side) {
                taps.push((ri * side + ci) as i32);
                weights.push(rw * cw);
            }
        }
    }
    (taps, weights)
}

pub fn interpolated_positions(table: &[f32], hidden: usize, side: usize, grid: [usize; 3], merge: usize) -> Vec<f32> {
    let (taps, weights) = position_taps(side, grid, merge);
    let mut out = vec![0f32; taps.len() / 4 * hidden];
    for (i, dst) in out.chunks_mut(hidden).enumerate() {
        for k in 0..4 {
            let at = taps[i * 4 + k] as usize * hidden;
            for (d, s) in dst.iter_mut().zip(&table[at..at + hidden]) {
                *d += weights[i * 4 + k] * s;
            }
        }
    }
    out
}

pub fn rope_tables(grid: [usize; 3], merge: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let ids = position_ids(grid, merge);
    let quarter = head_dim / 4;
    let inv: Vec<f32> = (0..quarter).map(|i| 1.0 / ROPE_THETA.powf(2.0 * i as f32 / (head_dim / 2) as f32)).collect();
    let mut cos = Vec::with_capacity(ids.len() * head_dim);
    let mut sin = Vec::with_capacity(ids.len() * head_dim);
    for &(h, w) in &ids {
        let freqs: Vec<f32> = inv.iter().map(|f| h as f32 * f).chain(inv.iter().map(|f| w as f32 * f)).collect();
        for _ in 0..2 {
            cos.extend(freqs.iter().map(|f| f.cos()));
            sin.extend(freqs.iter().map(|f| f.sin()));
        }
    }
    (cos, sin)
}

struct Workspace {
    patches: usize,
    input: CudaSlice<f32>,
    x: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    packed: CudaSlice<u16>,
    xn: Planes,
    att: Planes,
    mid: Planes,
    scratch: Planes,
    up: Planes,
    align: Planes,
    out: CudaSlice<f32>,
}

impl Workspace {
    fn new(s: &Arc<CudaStream>, cfg: &VisionConfig, patch_cols: usize, patches: usize) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let unit = cfg.spatial_merge_size * cfg.spatial_merge_size;
        let hdp = head_pad(hidden / cfg.num_heads);
        let (wide, ratio2) = match cfg.padded() {
            true => (hidden.max(cfg.out_hidden_size), cfg.downsample_ratio.unwrap_or(1).pow(2)),
            false => (hidden, 1),
        };
        Ok(Workspace {
            patches,
            input: unsafe { s.alloc::<f32>(patches * patch_cols) }?,
            x: unsafe { s.alloc::<f32>(patches * hidden) }?,
            qkv: unsafe { s.alloc::<f32>(patches * (3 * hidden).max(2 * cfg.intermediate_size)) }?,
            packed: unsafe { s.alloc::<u16>(6 * cfg.num_heads * patches * hdp) }?,
            xn: Planes::new(s, patches * hidden)?,
            att: Planes::new(s, patches * hidden)?,
            mid: Planes::new(s, patches * cfg.intermediate_size.max(patch_cols).max(hidden))?,
            scratch: Planes::new(s, patches * hidden)?,
            up: Planes::new(s, patches * wide)?,
            align: Planes::new(s, if cfg.padded() { patches * hidden * ratio2 } else { 1 })?,
            out: unsafe { s.alloc::<f32>(patches / unit * cfg.out_hidden_size) }?,
        })
    }
}

struct BatchLayout {
    tokens: usize,
    taps: Vec<i32>,
    tap_weights: Vec<f32>,
    hw: Vec<i32>,
    seg_lo: Vec<i32>,
    seg_hi: Vec<i32>,
    merged_rows: Vec<usize>,
    grids: Vec<[usize; 2]>,
}

impl VisionEncoder {
    pub fn load(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, jit: &Jit, ck: &Checkpoint, cfg: &VisionConfig) -> Result<Self> {
        Self::load_with(ctx, stream, jit, ck, cfg, VisionPrecision::default())
    }

    pub fn load_with(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, jit: &Jit, ck: &Checkpoint, cfg: &VisionConfig, precision: VisionPrecision) -> Result<Self> {
        let precise = precision == VisionPrecision::Exact;
        ensure!(cfg.hidden_size.is_multiple_of(cfg.num_heads), "vision hidden_size must divide by num_heads");
        let head_dim = cfg.hidden_size / cfg.num_heads;
        let target = crate::codegen::cuda_target(ctx)?;
        ensure!(
            head_dim.is_multiple_of(8) && head_dim as u32 <= target.vision_head_dim(),
            "vision head_dim {head_dim} is not supported, at most {} on {}",
            target.vision_head_dim(),
            target.smem_fact()
        );
        let act = Act::from_config(cfg.hidden_act.as_deref())?;
        let loaded = jit.load(&encoder_module(cfg, precision, &target)?)?;
        let mut tiled = None;
        let mut padded = None;
        let (mut patch, pos_embed, mut blocks, mut main, mut deepstack, mut pool) = if cfg.padded() {
            let (patch, blocks, p) = padded_parts(stream, ck, cfg, &loaded)?;
            padded = Some(p);
            (patch, stream.alloc_zeros::<f32>(1)?, blocks, None, Vec::new(), None)
        } else if cfg.tiled() {
            let (patch, pos_embed, blocks, t) = tiled_parts(stream, ck, cfg, &loaded)?;
            tiled = Some(t);
            (patch, pos_embed, blocks, None, Vec::new(), None)
        } else if cfg.pooled() {
            let (patch, pos_embed, blocks, pool) = pooled_parts(stream, ck, cfg)?;
            (patch, pos_embed, blocks, None, Vec::new(), Some(pool))
        } else {
            let p = prefix(ck)?;
            let channels = cfg.in_channels.unwrap_or(3);
            let patch_cols = channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
            ensure!(patch_cols.is_multiple_of(8), "patch of {patch_cols} values is not a multiple of 8");
            let patch = Linear {
                w: upload(stream, ck, &format!("{p}.patch_embed.proj.weight"), &[cfg.hidden_size, channels, cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size])?,
                b: upload(stream, ck, &format!("{p}.patch_embed.proj.bias"), &[cfg.hidden_size])?,
                rows: cfg.hidden_size,
                cols: patch_cols,
            };
            let table = ck.bf16(&format!("{p}.pos_embed.weight"), &[cfg.num_position_embeddings, cfg.hidden_size])?;
            let table: Vec<f32> = table.iter().map(|&v| bf16_to_f32(v)).collect();
            let pos_embed = stream.clone_htod(&table)?;
            let mut blocks = Vec::with_capacity(cfg.depth);
            for i in 0..cfg.depth {
                let b = format!("{p}.blocks.{i}");
                blocks.push(Block {
                    norm1: norm(stream, ck, &format!("{b}.norm1"), cfg.hidden_size)?,
                    norm2: norm(stream, ck, &format!("{b}.norm2"), cfg.hidden_size)?,
                    qkv: linear(stream, ck, &format!("{b}.attn.qkv"), 3 * cfg.hidden_size, cfg.hidden_size)?,
                    proj: linear(stream, ck, &format!("{b}.attn.proj"), cfg.hidden_size, cfg.hidden_size)?,
                    up: linear(stream, ck, &format!("{b}.mlp.linear_fc1"), cfg.intermediate_size, cfg.hidden_size)?,
                    down: linear(stream, ck, &format!("{b}.mlp.linear_fc2"), cfg.hidden_size, cfg.intermediate_size)?,
                });
            }
            let main = merger(stream, ck, &format!("{p}.merger"), cfg, false)?;
            let mut deepstack = Vec::new();
            for i in 0..cfg.deepstack_visual_indexes.len() {
                deepstack.push(merger(stream, ck, &format!("{p}.deepstack_merger_list.{i}"), cfg, true)?);
            }
            (patch, pos_embed, blocks, Some(main), deepstack, None)
        };
        let patch_cols = patch.cols;
        let mma = loaded.function("vis_mma")?;
        let flash = loaded.function("vis_flash")?;
        {
            use cudarc::driver::sys::CUfunction_attribute as A;
            mma.set_attribute(A::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, GEMM_SMEM as i32)?;
            flash.set_attribute(A::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, flash_smem(head_dim) as i32)?;
        }
        if !precise {
            let to_f16 = loaded.function("vis_to_f16")?;
            let convert = |w: &mut CudaSlice<u16>| -> Result<()> {
                let n = w.len() as i32;
                let mut b = stream.launch_builder(&to_f16);
                b.arg(w).arg(&n);
                unsafe { b.launch(LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
                Ok(())
            };
            convert(&mut patch.w)?;
            for blk in &mut blocks {
                for l in [&mut blk.qkv, &mut blk.proj, &mut blk.up, &mut blk.down] {
                    convert(&mut l.w)?;
                }
            }
            for m in main.iter_mut().chain(deepstack.iter_mut()) {
                convert(&mut m.up.w)?;
                convert(&mut m.down.w)?;
            }
            if let Some(p) = pool.as_mut() {
                convert(&mut p.proj.w)?;
            }
            if let Some(p) = padded.as_mut() {
                for l in [&mut p.up, &mut p.down] {
                    convert(&mut l.w)?;
                }
            }
            if let Some(t) = tiled.as_mut() {
                for l in [&mut t.adapter_up, &mut t.adapter_down, &mut t.proj] {
                    convert(&mut l.w)?;
                }
            }
        }
        let workspace = std::sync::Mutex::new(Workspace::new(stream, cfg, patch_cols, WORKSPACE_PATCHES)?);
        stream.synchronize()?;
        Ok(VisionEncoder {
            workspace,
            stream: stream.clone(),
            mma,
            split: loaded.function("vis_split")?,
            layernorm: loaded.function("vis_layernorm")?,
            pos: loaded.function("vis_pos")?,
            rope_pack: loaded.function("vis_rope_pack")?,
            flash,
            ops: plan(cfg),
            cfg: cfg.clone(),
            act,
            patch,
            pos_embed,
            blocks,
            merger: main,
            pool,
            pool_fn: loaded.function("vis_pool")?,
            tiled,
            padded,
            deepstack,
            max_patches: target.max_grid_dim as usize,
        })
    }

    pub fn plan(&self) -> Vec<VisionOp> {
        self.ops.clone()
    }

    fn raw_cols(&self) -> usize {
        let cfg = &self.cfg;
        cfg.in_channels.unwrap_or(3) * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size
    }

    pub fn config(&self) -> &VisionConfig {
        &self.cfg
    }

    fn gemm(&self, l: &Linear, a: &Planes, out: Out<'_>, rows: usize, act: Act) -> Result<()> {
        let (m, n, k, code) = (rows as i32, l.rows as i32, l.cols as i32, act.code());
        let null = 0u64;
        let ptr = match &out {
            Out::AddInPlace(o) => o.device_ptr(&self.stream).0,
            _ => 0,
        };
        let cfg = LaunchConfig { grid_dim: ((l.rows as u32).div_ceil(GEMM_BN), (rows as u32).div_ceil(GEMM_BM), 1), block_dim: (GEMM_THREADS, 1, 1), shared_mem_bytes: GEMM_SMEM };
        let mut b = self.stream.launch_builder(&self.mma);
        b.arg(&a.hi).arg(&a.lo).arg(&l.w).arg(&l.b);
        match out {
            Out::Store(o) => {
                b.arg(&null).arg(o).arg(&null).arg(&null);
            }
            Out::AddInPlace(_) => {
                b.arg(&ptr).arg(&ptr).arg(&null).arg(&null);
            }
            Out::Split(p) => {
                b.arg(&null).arg(&null).arg(&mut p.hi).arg(&mut p.lo);
            }
        }
        b.arg(&m).arg(&n).arg(&k).arg(&code);
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    fn layernorm(&self, x: &CudaSlice<f32>, nm: &Norm, out: &mut Planes, rows: usize, width: usize) -> Result<()> {
        ensure!(width.is_multiple_of(2), "layernorm width {width} is odd");
        let w = width as i32;
        let eps = self.cfg.eps();
        let rms = i32::from(self.cfg.padded());
        let mut b = self.stream.launch_builder(&self.layernorm);
        b.arg(x).arg(&nm.w).arg(&nm.b).arg(&mut out.hi).arg(&mut out.lo).arg(&w).arg(&eps).arg(&rms);
        unsafe { b.launch(LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    }

    fn run_merger(&self, m: &Merger, x: &CudaSlice<f32>, tokens: usize, scratch: &mut Planes, up: &mut Planes, out: &mut CudaSlice<f32>) -> Result<Vec<f32>> {
        let unit = self.cfg.spatial_merge_size * self.cfg.spatial_merge_size;
        let merged_rows = tokens / unit;
        if m.post_shuffle_norm {
            self.layernorm(x, &m.norm, scratch, merged_rows, self.cfg.hidden_size * unit)?;
        } else {
            self.layernorm(x, &m.norm, scratch, tokens, self.cfg.hidden_size)?;
        }
        self.gemm(&m.up, scratch, Out::Split(up), merged_rows, Act::GeluErf)?;
        let n = merged_rows * self.cfg.out_hidden_size;
        self.gemm(&m.down, up, Out::Store(out), merged_rows, Act::None)?;
        let mut host = vec![0f32; n];
        self.stream.memcpy_dtoh(&out.slice(..n), &mut host)?;
        Ok(host)
    }

    fn layout(&self, items: &[&Patches]) -> Result<BatchLayout> {
        let cfg = &self.cfg;
        let merge = cfg.spatial_merge_size;
        let side = cfg.side();
        let mut l = BatchLayout { tokens: 0, taps: Vec::new(), tap_weights: Vec::new(), hw: Vec::new(), seg_lo: Vec::new(), seg_hi: Vec::new(), merged_rows: Vec::new(), grids: Vec::new() };
        if cfg.padded() {
            for p in items {
                let [t, h, w] = p.grid;
                ensure!(t == 1 && h > 0 && w > 0, "grid {t}x{h}x{w} is not one padded image");
                ensure!(h * w <= self.max_patches, "grid {h}x{w} is more patches than the encoder takes");
                ensure!(p.data.len() == h * w * self.raw_cols(), "patch tensor has {} values, grid needs {}", p.data.len(), h * w * self.raw_cols());
                l.hw.extend(position_ids(p.grid, 1).into_iter().flat_map(|(a, b)| [a as i32, b as i32]));
                for _ in 0..h * w {
                    l.seg_lo.push(l.tokens as i32);
                    l.seg_hi.push((l.tokens + h * w) as i32);
                }
                l.tokens += h * w;
                l.grids.push([h, w]);
                l.merged_rows.push(crate::vision_padded::llm_tokens_of(p, self.padded.as_ref().map_or(1, |q| q.ratio)));
            }
            l.taps = vec![0; 4];
            l.tap_weights = vec![0.0; 4];
            return Ok(l);
        }
        if cfg.tiled() {
            let per_tile = side * side + 1;
            for p in items {
                let [t, h, w] = p.grid;
                ensure!(h == side && w == side && t > 0, "grid {t}x{h}x{w} is not tiles of {side}x{side}");
                ensure!(p.data.len() == t * side * side * self.raw_cols(), "patch tensor has {} values", p.data.len());
                for _ in 0..t * per_tile {
                    l.seg_lo.push(0);
                    l.seg_hi.push(0);
                }
                let n = l.seg_lo.len();
                for tile in 0..t {
                    for i in 0..per_tile {
                        let lo = n - t * per_tile + tile * per_tile;
                        l.seg_lo[lo + i] = lo as i32;
                        l.seg_hi[lo + i] = (lo + per_tile) as i32;
                    }
                }
                l.tokens += t * per_tile;
                l.merged_rows.push(t * side * side / 4);
            }
            l.taps = vec![0; 4];
            l.tap_weights = vec![0.0; 4];
            l.hw = vec![0; 2];
            return Ok(l);
        }
        for p in items {
            let [t, h, w] = p.grid;
            ensure!(t > 0 && h > 0 && w > 0, "grid {t}x{h}x{w} is empty");
            ensure!(t * h * w <= self.max_patches, "grid {t}x{h}x{w} is {} patches, the encoder takes at most {}", t * h * w, self.max_patches);
            ensure!(h % merge == 0 && w % merge == 0, "grid {h}x{w} is not a multiple of the merge size");
            let tokens = t * h * w;
            let raw = self.raw_cols();
            ensure!(p.data.len() == tokens * raw, "patch tensor has {} values, grid needs {}", p.data.len(), tokens * raw);
            let (taps, weights) = position_taps(side, p.grid, merge);
            l.taps.extend(taps);
            l.tap_weights.extend(weights);
            l.hw.extend(position_ids(p.grid, merge).into_iter().flat_map(|(a, b)| [a as i32, b as i32]));
            let frame = h * w;
            for i in 0..tokens {
                let lo = l.tokens + i / frame * frame;
                l.seg_lo.push(lo as i32);
                l.seg_hi.push((lo + frame) as i32);
            }
            l.tokens += tokens;
            l.merged_rows.push(if cfg.pooled() { t * cfg.tokens_per_tile() } else { tokens / (merge * merge) });
        }
        ensure!(l.tokens > 0, "nothing to encode");
        Ok(l)
    }

    pub fn encode(&self, patches: &Patches) -> Result<VisionOutput> {
        let (mut embeds, deepstack) = self.encode_all(&[patches])?;
        let tokens = patches.tokens(self.cfg.spatial_merge_size);
        Ok(VisionOutput { embeds: embeds.remove(0), deepstack: deepstack.into_iter().map(|mut d| d.remove(0)).collect(), tokens })
    }

    pub fn encode_batch(&self, items: &[&Patches]) -> Result<Vec<Vec<f32>>> {
        Ok(self.encode_all(items)?.0)
    }

    pub fn encode_packed(&self, items: &[&Patches]) -> Result<Vec<Vec<f32>>> {
        let (mut merged, deepstack) = self.encode_all(items)?;
        for (i, item) in merged.iter_mut().enumerate() {
            for level in &deepstack {
                item.extend_from_slice(&level[i]);
            }
        }
        Ok(merged)
    }

    fn encode_all(&self, items: &[&Patches]) -> Result<(Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>)> {
        let l = self.layout(items)?;
        let mut shared = self.workspace.lock().unwrap();
        if l.tokens <= shared.patches {
            return self.run(items, &l, &mut shared);
        }
        drop(shared);
        let mut own = Workspace::new(&self.stream, &self.cfg, self.patch.cols, l.tokens)?;
        self.run(items, &l, &mut own)
    }

    fn run(&self, items: &[&Patches], l: &BatchLayout, ws: &mut Workspace) -> Result<(Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>)> {
        let cfg = &self.cfg;
        let tokens = l.tokens;
        let hidden = cfg.hidden_size;
        let heads = cfg.num_heads;
        let head_dim = hidden / heads;
        let hdp = head_pad(head_dim);
        let s = &self.stream;
        let mut at = 0;
        let (raw, cols) = (self.raw_cols(), self.patch.cols);
        for p in items {
            if raw == cols {
                s.memcpy_htod(&p.data, &mut ws.input.slice_mut(at..at + p.data.len()))?;
                at += p.data.len();
            } else {
                let rows = p.data.len() / raw;
                let mut padded = vec![0f32; rows * cols];
                for r in 0..rows {
                    padded[r * cols..r * cols + raw].copy_from_slice(&p.data[r * raw..(r + 1) * raw]);
                }
                s.memcpy_htod(&padded, &mut ws.input.slice_mut(at..at + padded.len()))?;
                at += padded.len();
            }
        }
        let taps = s.clone_htod(&l.taps)?;
        let tap_weights = s.clone_htod(&l.tap_weights)?;
        let hw = s.clone_htod(&l.hw)?;
        let seg_lo = s.clone_htod(&l.seg_lo)?;
        let seg_hi = s.clone_htod(&l.seg_hi)?;
        let Workspace { input, x, qkv, packed, xn, att, mid, scratch, up, align, out, .. } = ws;
        let (t32, h32, hd32) = (tokens as i32, heads as i32, head_dim as i32);
        let scale_log2 = (1.0 / (head_dim as f32).sqrt()) * std::f32::consts::LOG2_E;
        let mut deepstack = Vec::new();
        let mut merged = Vec::new();
        for op in &self.ops {
            match *op {
                VisionOp::PatchEmbed if self.padded.is_some() => {
                    let n = (tokens * self.patch.cols) as i32;
                    let mut b = s.launch_builder(&self.split);
                    b.arg(&*input).arg(&mut mid.hi).arg(&mut mid.lo).arg(&n);
                    unsafe { b.launch(LaunchConfig { grid_dim: ((n as u32 / 2).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
                    self.gemm(&self.patch, mid, Out::Store(x), tokens, Act::None)?;
                }
                VisionOp::MlpUp { block } if self.padded.is_some() => {
                    let p = self.padded.as_ref().expect("checked");
                    self.gemm(&self.blocks[block].up, xn, Out::Store(qkv), tokens, Act::None)?;
                    let inter = cfg.intermediate_size as i32;
                    let mut b = s.launch_builder(&p.glu);
                    b.arg(&*qkv).arg(&mut mid.hi).arg(&mut mid.lo).arg(&inter);
                    unsafe { b.launch(LaunchConfig { grid_dim: (tokens as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
                }
                VisionOp::FinalNorm => {
                    let p = self.padded.as_ref().context("this tower has no final rmsnorm")?;
                    self.layernorm(x, &p.final_norm, scratch, tokens, hidden)?;
                }
                VisionOp::Align => {
                    let p = self.padded.as_ref().context("this tower has no aligner")?;
                    let ratio = p.ratio as i32;
                    let (mut from, mut cells) = (0usize, 0usize);
                    for &[h, w] in &l.grids {
                        let (oh, ow) = (h.div_ceil(p.ratio), w.div_ceil(p.ratio));
                        let width = hidden * p.ratio * p.ratio;
                        let (h32, w32, c32) = (h as i32, w as i32, hidden as i32);
                        let (src_hi, src_lo) = (scratch.hi.slice(from * hidden..), scratch.lo.slice(from * hidden..));
                        let (mut dst_hi, mut dst_lo) = (align.hi.slice_mut(cells * width..), align.lo.slice_mut(cells * width..));
                        let mut b = s.launch_builder(&p.unfold);
                        b.arg(&src_hi).arg(&src_lo).arg(&mut dst_hi).arg(&mut dst_lo).arg(&h32).arg(&w32).arg(&c32).arg(&ratio);
                        unsafe { b.launch(LaunchConfig { grid_dim: ((oh * ow) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
                        from += h * w;
                        cells += oh * ow;
                    }
                    self.gemm(&p.up, align, Out::Split(up), cells, Act::GeluErf)?;
                    self.gemm(&p.down, up, Out::Store(out), cells, Act::None)?;
                    let width = cfg.out_hidden_size;
                    let mut host = vec![0f32; cells * width];
                    s.memcpy_dtoh(&out.slice(..host.len()), &mut host)?;
                    let mut rows = host.chunks(width).map(<[f32]>::to_vec).collect::<Vec<_>>().into_iter();
                    merged = Vec::new();
                    for &[h, w] in &l.grids {
                        let (lh, lw) = (h.div_ceil(p.ratio), w.div_ceil(p.ratio));
                        let mut item = Vec::new();
                        for slot in crate::vision_padded::image_span(lh, lw) {
                            match slot {
                                crate::vision_padded::SpanSlot::Start => item.extend_from_slice(&p.delimiters[0]),
                                crate::vision_padded::SpanSlot::End => item.extend_from_slice(&p.delimiters[1]),
                                crate::vision_padded::SpanSlot::Newline => item.extend_from_slice(&p.delimiters[2]),
                                crate::vision_padded::SpanSlot::Row(_) => item.extend(rows.next().context("aligner produced fewer rows than the span needs")?),
                            }
                        }
                        merged.push(item);
                    }
                }
                VisionOp::PatchEmbed if self.tiled.is_some() => {
                    let t = self.tiled.as_ref().expect("checked");
                    let per_tile = cfg.side() * cfg.side() + 1;
                    let tiles = tokens / per_tile;
                    let rows = tiles * (per_tile - 1);
                    let n = (rows * self.patch.cols) as i32;
                    let mut b = s.launch_builder(&self.split);
                    b.arg(&*input).arg(&mut mid.hi).arg(&mut mid.lo).arg(&n);
                    unsafe { b.launch(LaunchConfig { grid_dim: ((n as u32 / 2).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
                    self.gemm(&self.patch, mid, Out::Store(qkv), rows, Act::None)?;
                    let (n32, h32) = ((per_tile - 1) as i32, hidden as i32);
                    let mut b = s.launch_builder(&t.assemble);
                    b.arg(&*qkv).arg(&t.cls).arg(&self.pos_embed).arg(&mut *x).arg(&n32).arg(&h32);
                    unsafe { b.launch(LaunchConfig { grid_dim: (tokens as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
                    let eps = cfg.eps();
                    let mut b = s.launch_builder(&t.layernorm_f32);
                    b.arg(&*x).arg(&t.pre.w).arg(&t.pre.b).arg(&mut *qkv).arg(&h32).arg(&eps);
                    unsafe { b.launch(LaunchConfig { grid_dim: (tokens as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
                    s.memcpy_dtod(&qkv.slice(..tokens * hidden), &mut x.slice_mut(..tokens * hidden))?;
                }
                VisionOp::Rope if self.tiled.is_some() => {
                    let t = self.tiled.as_ref().expect("checked");
                    let (side, per_tile) = (cfg.side() as i32, (cfg.side() * cfg.side() + 1) as i32);
                    let mut b = s.launch_builder(&t.rope_pairs);
                    b.arg(&*qkv).arg(&mut *packed).arg(&t32).arg(&h32).arg(&hd32).arg(&t.theta).arg(&side).arg(&per_tile);
                    unsafe { b.launch(LaunchConfig { grid_dim: (tokens as u32, heads as u32, 1), block_dim: (hdp as u32, 1, 1), shared_mem_bytes: 0 }) }?;
                }
                VisionOp::Shuffle => {
                    let t = self.tiled.as_ref().context("this tower has no pixel shuffle")?;
                    let (side, per_tile) = (cfg.side(), cfg.side() * cfg.side() + 1);
                    let rows = tokens / per_tile * side * side / 4;
                    let (h32, s32, p32, eps) = (hidden as i32, side as i32, per_tile as i32, cfg.eps());
                    let mut b = s.launch_builder(&t.shuffle_norm);
                    b.arg(&*x).arg(&t.post.w).arg(&t.post.b).arg(&mut scratch.hi).arg(&mut scratch.lo).arg(&h32).arg(&s32).arg(&p32).arg(&eps);
                    unsafe { b.launch(LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
                }
                VisionOp::Adapter => {
                    let t = self.tiled.as_ref().context("this tower has no adapter")?;
                    let per_tile = cfg.side() * cfg.side() + 1;
                    let rows = tokens / per_tile * cfg.side() * cfg.side() / 4;
                    self.gemm(&t.adapter_up, scratch, Out::Split(up), rows, Act::GeluErf)?;
                    self.gemm(&t.adapter_down, up, Out::Split(mid), rows, Act::GeluErf)?;
                    self.gemm(&t.proj, mid, Out::Store(out), rows, Act::None)?;
                    let mut host = vec![0f32; rows * cfg.out_hidden_size];
                    s.memcpy_dtoh(&out.slice(..host.len()), &mut host)?;
                    merged = self.split_rows(host, &l.merged_rows);
                }
                VisionOp::PatchEmbed => {
                    let n = (tokens * self.patch.cols) as i32;
                    let mut b = s.launch_builder(&self.split);
                    b.arg(&*input).arg(&mut mid.hi).arg(&mut mid.lo).arg(&n);
                    unsafe { b.launch(LaunchConfig { grid_dim: ((n as u32 / 2).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
                    let h = hidden as i32;
                    let mut b = s.launch_builder(&self.pos);
                    b.arg(&self.pos_embed).arg(&taps).arg(&tap_weights).arg(&mut *x).arg(&h);
                    unsafe { b.launch(LaunchConfig { grid_dim: (tokens as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
                    self.gemm(&self.patch, mid, Out::AddInPlace(x), tokens, Act::None)?;
                }
                VisionOp::Norm { block, which } => {
                    let blk = &self.blocks[block];
                    self.layernorm(x, if which == 1 { &blk.norm1 } else { &blk.norm2 }, xn, tokens, hidden)?;
                }
                VisionOp::Qkv { block } => self.gemm(&self.blocks[block].qkv, xn, Out::Store(qkv), tokens, Act::None)?,
                VisionOp::Rope => {
                    let mut b = s.launch_builder(&self.rope_pack);
                    let theta = if cfg.pooled() { 0.0 } else { cfg.rope_theta.map_or(ROPE_THETA, |t| t as f32) };
                    b.arg(&*qkv).arg(&hw).arg(&mut *packed).arg(&t32).arg(&h32).arg(&hd32).arg(&theta);
                    unsafe { b.launch(LaunchConfig { grid_dim: (tokens as u32, heads as u32, 1), block_dim: (hdp as u32, 1, 1), shared_mem_bytes: 0 }) }?;
                }
                VisionOp::Attention => {
                    let mut b = s.launch_builder(&self.flash);
                    b.arg(&*packed).arg(&seg_lo).arg(&seg_hi).arg(&mut att.hi).arg(&mut att.lo).arg(&t32).arg(&h32).arg(&hd32).arg(&scale_log2);
                    unsafe { b.launch(LaunchConfig { grid_dim: ((tokens as u32).div_ceil(FLASH_BQ), heads as u32, 1), block_dim: (FLASH_THREADS, 1, 1), shared_mem_bytes: flash_smem(head_dim) }) }?;
                }
                VisionOp::Proj { block } => self.gemm(&self.blocks[block].proj, att, Out::AddInPlace(x), tokens, Act::None)?,
                VisionOp::MlpUp { block } => self.gemm(&self.blocks[block].up, xn, Out::Split(mid), tokens, self.act)?,
                VisionOp::MlpDown { block } => self.gemm(&self.blocks[block].down, mid, Out::AddInPlace(x), tokens, Act::None)?,
                VisionOp::DeepstackMerger { index, .. } => {
                    let flat = self.run_merger(&self.deepstack[index], x, tokens, scratch, up, out)?;
                    deepstack.push(self.split_rows(flat, &l.merged_rows));
                }
                VisionOp::Merger => {
                    let m = self.merger.as_ref().context("this tower has no patch merger")?;
                    let flat = self.run_merger(m, x, tokens, scratch, up, out)?;
                    merged = self.split_rows(flat, &l.merged_rows);
                }
                VisionOp::Pool => {
                    let pool = self.pool.as_ref().context("this tower has no pooled projector")?;
                    let tiles: usize = items.iter().map(|p| p.grid[0]).sum();
                    let out_side = cfg.tokens_per_tile().isqrt();
                    let rows = tiles * cfg.tokens_per_tile();
                    let (hidden32, side, kernel, out_side32) = (hidden as i32, pool.side as i32, pool.kernel as i32, out_side as i32);
                    let mut b = s.launch_builder(&self.pool_fn);
                    b.arg(&*x).arg(&pool.post.w).arg(&pool.post.b).arg(&pool.soft_norm).arg(&mut scratch.hi).arg(&mut scratch.lo);
                    b.arg(&hidden32).arg(&side).arg(&kernel).arg(&out_side32).arg(&LAYERNORM_EPS).arg(&pool.eps);
                    unsafe { b.launch(LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 4 * hidden as u32 }) }?;
                    self.gemm(&pool.proj, scratch, Out::Store(out), rows, Act::None)?;
                    let mut host = vec![0f32; rows * cfg.out_hidden_size];
                    s.memcpy_dtoh(&out.slice(..host.len()), &mut host)?;
                    merged = self.split_rows(host, &l.merged_rows);
                }
            }
        }
        Ok((merged, deepstack))
    }

    fn split_rows(&self, flat: Vec<f32>, rows: &[usize]) -> Vec<Vec<f32>> {
        let width = self.cfg.out_hidden_size;
        let mut out = Vec::with_capacity(rows.len());
        let mut at = 0;
        for &r in rows {
            out.push(flat[at..at + r * width].to_vec());
            at += r * width;
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TowerPart {
    pub name: String,
    pub count: usize,
    pub params: u64,
}

pub fn tower_parts(cfg: &VisionConfig) -> Vec<TowerPart> {
    let h = cfg.hidden_size as u64;
    let i = cfg.intermediate_size as u64;
    if cfg.padded() {
        let out = cfg.out_hidden_size as u64;
        let ratio = cfg.downsample_ratio.unwrap_or(1) as u64;
        let patch = (cfg.in_channels.unwrap_or(3) * cfg.patch_size * cfg.patch_size) as u64;
        return vec![
            TowerPart { name: "patch embed".into(), count: 1, params: h * patch + h },
            TowerPart { name: "attention (qkv, wo)".into(), count: cfg.depth, params: 4 * h * h + 4 * h },
            TowerPart { name: "gated mlp (w1, w2)".into(), count: cfg.depth, params: 3 * h * i },
            TowerPart { name: "rmsnorms".into(), count: cfg.depth, params: 2 * h },
            TowerPart { name: "final rmsnorm".into(), count: 1, params: h },
            TowerPart { name: "aligner and span embeddings".into(), count: 1, params: ratio * ratio * h * out + out + out * out + out + 3 * out },
        ];
    }
    if cfg.tiled() {
        let (pin, pout) = (cfg.projector_input_dim.unwrap_or(0) as u64, cfg.projector_output_dim.unwrap_or(0) as u64);
        let patch = (cfg.in_channels.unwrap_or(3) * cfg.patch_size * cfg.patch_size) as u64;
        return vec![
            TowerPart { name: "patch embed".into(), count: 1, params: h * patch + h },
            TowerPart { name: "position embeddings".into(), count: 1, params: cfg.num_position_embeddings as u64 * h },
            TowerPart { name: "attention (qkv, proj)".into(), count: cfg.depth, params: 4 * h * h + 4 * h },
            TowerPart { name: "mlp (up, down)".into(), count: cfg.depth, params: 2 * h * i + i + h },
            TowerPart { name: "layernorms".into(), count: cfg.depth, params: 4 * h },
            TowerPart { name: "adapter and projector".into(), count: 1, params: i * pin + pout * pout + pout * cfg.out_hidden_size as u64 },
        ];
    }
    let merged = h * (cfg.spatial_merge_size * cfg.spatial_merge_size) as u64;
    let channels = cfg.in_channels.unwrap_or(3) as u64;
    let patch = channels * (cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size) as u64;
    let merger = merged * merged + merged + merged * cfg.out_hidden_size as u64 + cfg.out_hidden_size as u64 + 2 * h;
    let mut parts = vec![
        TowerPart { name: "patch embed".into(), count: 1, params: h * patch + h },
        TowerPart { name: "position embeddings".into(), count: 1, params: cfg.num_position_embeddings as u64 * h },
        TowerPart { name: "attention (qkv, proj)".into(), count: cfg.depth, params: 3 * h * h + 3 * h + h * h + h },
        TowerPart { name: "mlp (up, down)".into(), count: cfg.depth, params: 2 * h * i + i + h },
        TowerPart { name: "layernorms".into(), count: cfg.depth, params: 4 * h },
        TowerPart { name: "patch merger".into(), count: 1, params: merger },
    ];
    if !cfg.deepstack_visual_indexes.is_empty() {
        parts.push(TowerPart { name: "deepstack mergers".into(), count: cfg.deepstack_visual_indexes.len(), params: merger - 2 * h + 2 * merged });
    }
    parts
}

pub fn tower_params(cfg: &VisionConfig) -> u64 {
    tower_parts(cfg).iter().map(|p| p.params * p.count as u64).sum()
}
