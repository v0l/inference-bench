use crate::{Access, Kernel, Language, Param, Role, Scalar, Target};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeStyle {
    Halves,
    Pairs,
}

#[derive(Clone, Debug, PartialEq)]
pub enum RowBody {
    SpanRope {
        row: u32,
        head: u32,
        offset: u32,
        rot: u32,
        style: RopeStyle,
        invert: bool,
        theta: Option<f32>,
        angles: Option<u32>,
    },
    HeadRms {
        row: u32,
        head: u32,
        offset: u32,
        width: u32,
        eps: f32,
    },
    BlockPool {
        dim: u32,
        rot: u32,
        layers: u32,
        raw_width: u32,
        gate_offset: u32,
        eps: f32,
    },
    GroupPool {
        dim: u32,
        rot: u32,
        layers: u32,
        ratio: u32,
        eps: f32,
        unit: bool,
    },
    GroupTopk {
        heads: u32,
        dim: u32,
        rot: u32,
        topk: u32,
        ratio: u32,
        max_groups: u32,
        q_row: u32,
        q_offset: u32,
        layers: u32,
        eps: f32,
        unit: bool,
    },
    StateWrite {
        src_row: u32,
        src_offset: u32,
        layers: u32,
        rows: u32,
        width: u32,
        stride: u32,
        fp8_from: Option<u32>,
    },
    IndexTopk {
        heads: u32,
        dim: u32,
        topk: u32,
        max_keys: u32,
        q_row: u32,
        q_offset: u32,
        w_row: u32,
        w_offset: u32,
        out_row: u32,
        layers: u32,
        expand: u32,
        candidates: u32,
        block: u32,
    },
    LayerNorm {
        width: u32,
        row: u32,
        head: u32,
        offset: u32,
        eps: f32,
    },
    RingWrite {
        src_row: u32,
        src_offset: u32,
        layers: u32,
        rows: u32,
        width: u32,
        sink: u32,
        ring: u32,
    },
    HeadMatvec {
        w_share: u32,
        x_row: u32,
        x_head: u32,
        x_offset: u32,
        inner: u32,
        w_head: u32,
        w_inner: u32,
        w_out: u32,
        w_offset: u32,
        out: u32,
        y_row: u32,
        y_head: u32,
        y_offset: u32,
        accumulate: bool,
    },
    HyperPre {
        streams: u32,
        hidden: u32,
        iters: u32,
        norm_eps: f32,
        eps: f32,
    },
    HyperHead {
        streams: u32,
        hidden: u32,
        norm_eps: f32,
        eps: f32,
    },
    HyperPost {
        streams: u32,
        hidden: u32,
    },
    HyperExpand {
        streams: u32,
        hidden: u32,
    },
    HyperMean {
        streams: u32,
        hidden: u32,
    },
    HyperTap {
        streams: u32,
        hidden: u32,
        window: u32,
        taps: u32,
    },
    MarkovBias {
        vocab: u32,
        rank: u32,
    },
    BlockGather {
        hidden: u32,
        ring: u32,
        taps: u32,
    },
    ConfidenceHead {
        hidden: u32,
        rank: u32,
    },
    PoolTopk {
        heads: u32,
        dim: u32,
        pool: u32,
        pick: u32,
        max_pools: u32,
        q_row: u32,
        q_offset: u32,
        w_row: u32,
        w_offset: u32,
        out_row: u32,
        layers: u32,
        tail: bool,
    },
    BlockRes {
        hidden: u32,
        blocks: u32,
        eps: f32,
        mode: ResMode,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResMode {
    Mix,
    Push,
    Add,
    Set,
    Out,
}

impl ResMode {
    pub fn parse(word: &str) -> Option<ResMode> {
        Some(match word {
            "mix" => ResMode::Mix,
            "push" => ResMode::Push,
            "add" => ResMode::Add,
            "set" => ResMode::Set,
            "out" => ResMode::Out,
            _ => return None,
        })
    }
}

const MAX_STREAMS: u32 = 8;

const HYPER_CHUNK: u32 = 128;
const HYPER_LOADS_AHEAD: u32 = 16;

pub const MATVEC_ROWS: u32 = 8;

pub fn hyper_splits(t: &Target, width: u32) -> u32 {
    width.div_ceil(HYPER_CHUNK).clamp(1, t.sm_count.max(1))
}

pub fn hyper_part_len(t: &Target, streams: u32, hidden: u32) -> usize {
    hyper_splits(t, streams * hidden) as usize * ((2 + streams) * streams + 1) as usize
}

fn hyper_split_dot(streams: u32, hidden: u32, outputs: &str, norm_eps: f32) -> String {
    format!(
        "    constexpr int N = {streams};
    constexpr int H = {hidden};
    constexpr int W = N * H;
    constexpr int M = {outputs};
    const int SPLIT = gridDim.x;
    const int CHUNK = (W + SPLIT - 1) / SPLIT;
    __shared__ float red[32];
    __shared__ float raw[M + 1];
    __shared__ bool last;
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    const float* s = streams + (size_t)row * W;
    const int lo = blockIdx.x * CHUNK;
    const int hi = min(W, lo + CHUNK);
    float* mine = part + ((size_t)row * SPLIT + blockIdx.x) * (M + 1);
    float ss = 0.0f;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) ss += s[i] * s[i];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    for (int m = warp; m < M; m += warps) {{
        const float* f = proj + (size_t)m * W;
        float acc = 0.0f;
        for (int i = lo + lane; i < hi; i += 32) acc += f[i] * s[i];
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) mine[m] = acc;
    }}
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {{
        float total = 0.0f;
        for (int i = 0; i < warps; i++) total += red[i];
        mine[M] = total;
        __threadfence();
        last = atomicAdd(count + row, 1) == SPLIT - 1;
    }}
    __syncthreads();
    if (!last) return;
    __threadfence();
    const float* all = part + (size_t)row * SPLIT * (M + 1);
    for (int m = threadIdx.x; m <= M; m += blockDim.x) {{
        float acc = 0.0f;
        for (int b = 0; b < SPLIT; b += {ahead}) {{
            float v[{ahead}];
#pragma unroll
            for (int a = 0; a < {ahead}; a++) v[a] = b + a < SPLIT ? __ldcg(all + (size_t)(b + a) * (M + 1) + m) : 0.0f;
#pragma unroll
            for (int a = 0; a < {ahead}; a++)
                if (b + a < SPLIT) acc += v[a];
        }}
        raw[m] = acc;
    }}
    if (threadIdx.x == 0) count[row] = 0;
    __syncthreads();
    const float inv = rsqrtf(raw[M] / W + {norm_eps}f);
",
        norm_eps = crate::lit(norm_eps),
        ahead = HYPER_LOADS_AHEAD,
    )
}

fn hyper_collapse() -> String {
    format!(
        "    for (int d0 = threadIdx.x; d0 < H; d0 += {ahead} * blockDim.x) {{
        float in[{ahead}][N];
#pragma unroll
        for (int a = 0; a < {ahead}; a++)
#pragma unroll
            for (int k = 0; k < N; k++) in[a][k] = d0 + a * (int)blockDim.x < H ? s[k * H + d0 + a * blockDim.x] : 0.0f;
#pragma unroll
        for (int a = 0; a < {ahead}; a++) {{
            const int d = d0 + a * blockDim.x;
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < N; k++) acc += coef[k] * in[a][k];
            if (d < H) x[(size_t)row * H + d] = acc;
        }}
    }}
",
        ahead = HYPER_LOADS_AHEAD
    )
}

const SCORE_BYTES: u32 = 4;
const INDEX_BYTES: u32 = 4;
const ENTRY_BYTES: u32 = SCORE_BYTES + INDEX_BYTES;

pub fn warp_slots(t: &Target) -> u32 {
    t.max_threads.div_ceil(t.warp_size.max(1))
}

fn best_bytes(t: &Target) -> u32 {
    warp_slots(t) * ENTRY_BYTES
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamTiles {
    pub key_cap: u32,
    pub block_cap: u32,
    pub bytes: u32,
}

const STREAM_COUNTERS: u32 = 4;

pub fn index_topk_shared_bytes(t: &Target, max_keys: u32, candidates: u32, block: u32) -> u32 {
    let cand = if candidates > 0 { max_keys.div_ceil(block.max(1)) * (SCORE_BYTES + 1) } else { 0 };
    max_keys * SCORE_BYTES + cand.next_multiple_of(INDEX_BYTES) + best_bytes(t)
}

pub fn index_topk_streams(t: &Target, max_keys: u32, candidates: u32, block: u32) -> bool {
    index_topk_shared_bytes(t, max_keys, candidates, block) > t.smem_static
}

pub fn index_topk_split(t: &Target, max_keys: u32, threads: u32, candidates: u32, block: u32, streamed: bool) -> u32 {
    if !streamed || candidates == 0 {
        return 1;
    }
    index_topk_stream(t, threads, 0, candidates, block).map_or(1, |_| {
        let per_split = index_topk_stream_chunk(threads, candidates, block).max(1);
        let splits = max_keys.div_ceil(per_split);
        splits.clamp(1, t.sm_count.max(1))
    })
}

pub fn index_topk_scratch_bytes(t: &Target, threads: u32, topk: u32, candidates: u32, block: u32, splits: u32) -> usize {
    match index_topk_stream(t, threads, topk, candidates, block) {
        Some(tiles) => splits as usize * ((tiles.key_cap + tiles.block_cap) as usize * 2 + 2 + tiles.block_cap as usize),
        None => 0,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitLaunch {
    pub splits: u32,
    pub row_floats: usize,
    pub merge: String,
}

impl RowBody {
    pub const SPLIT_SCRATCH: &'static str = "scores";

    pub fn takes_split_scratch(&self, params: &[Param]) -> bool {
        matches!(self, RowBody::IndexTopk { .. }) && Self::has(params, Self::SPLIT_SCRATCH)
    }

    pub fn split_launch(&self, k: &Kernel) -> Option<SplitLaunch> {
        let RowBody::IndexTopk { max_keys, topk, candidates, block, .. } = self else { return None };
        let streamed = index_topk_streams(&k.target, *max_keys, *candidates, *block);
        let splits = index_topk_split(&k.target, *max_keys, k.threads, *candidates, *block, streamed);
        (splits > 1 && self.takes_split_scratch(&k.params)).then(|| SplitLaunch {
            splits,
            row_floats: index_topk_scratch_bytes(&k.target, k.threads, *topk, *candidates, *block, splits),
            merge: format!("{}_split_merge", k.name),
        })
    }
}

pub fn index_topk_stream_chunk(threads: u32, candidates: u32, block: u32) -> u32 {
    if candidates > 0 && block > 0 { block * (threads / block).max(1) } else { threads.max(1) }
}

const MMA_M: u32 = 16;
const MMA_K: u32 = 16;
const MMA_KEYS_PER_WARP: u32 = 32;

pub fn index_topk_tile_bytes(threads: u32) -> u32 {
    threads * SCORE_BYTES
}

pub fn index_topk_tile(t: &Target, heads: u32, dim: u32, threads: u32, topk: u32, candidates: u32, block: u32) -> bool {
    t.language == crate::target::Language::Cuda
        && t.has(crate::target::Feature::Mma16816)
        && heads.is_multiple_of(MMA_M)
        && dim.is_multiple_of(MMA_K)
        && heads * 2 <= t.max_regs
        && threads.is_multiple_of(MMA_KEYS_PER_WARP)
        && t.warp_size == MMA_KEYS_PER_WARP
        && index_topk_stream_chunk(threads, candidates, block) == threads
        && index_topk_stream(t, threads, topk, candidates, block).is_some_and(|s| s.bytes + index_topk_tile_bytes(threads) <= t.smem_static)
}

pub fn index_topk_stream(t: &Target, threads: u32, topk: u32, candidates: u32, block: u32) -> Option<StreamTiles> {
    if candidates > 0 && block > threads {
        return None;
    }
    let chunk = index_topk_stream_chunk(threads, candidates, block);
    let key_cap = (topk + chunk).next_power_of_two();
    let (block_cap, tile) = if candidates > 0 { ((candidates + chunk / block.max(1)).next_power_of_two(), chunk * SCORE_BYTES) } else { (0, 0) };
    let bytes = (key_cap + block_cap) * ENTRY_BYTES + tile + STREAM_COUNTERS * INDEX_BYTES;
    (bytes <= t.smem_static).then_some(StreamTiles { key_cap, block_cap, bytes })
}

fn shared_fact(t: &Target, need: u32, what: &str) -> String {
    format!("{what} needs {need} bytes of shared memory per block; the target has {}", t.smem_fact())
}

const POSITION: [(&str, Scalar, Role, Access); 4] = [
    ("pos", Scalar::I32, Role::Activation, Access::Read),
    ("layer", Scalar::I32, Role::Value, Access::Read),
    ("pos_step", Scalar::I32, Role::Value, Access::Read),
    ("row_step", Scalar::I32, Role::Value, Access::Read),
];

const PAGED: [(&str, Scalar, Role, Access); 3] =
    [("block_table", Scalar::I32, Role::Activation, Access::Read), ("slots", Scalar::I32, Role::Activation, Access::Read), ("pages", Scalar::I32, Role::Value, Access::Read)];

impl RowBody {
    pub fn family(&self) -> &'static str {
        match self {
            RowBody::SpanRope { .. } => "span_rope",
            RowBody::StateWrite { .. } => "state_write",
            RowBody::RingWrite { .. } => "ring_write",
            RowBody::HeadMatvec { .. } => "head_matvec",
            RowBody::IndexTopk { .. } => "index_topk",
            RowBody::LayerNorm { .. } => "layernorm_segment",
            RowBody::HeadRms { .. } => "head_rms",
            RowBody::BlockPool { .. } => "block_pool",
            RowBody::HyperPre { .. } => "hyper_pre",
            RowBody::HyperHead { .. } => "hyper_head",
            RowBody::HyperPost { .. } => "hyper_post",
            RowBody::HyperExpand { .. } => "hyper_expand",
            RowBody::HyperMean { .. } => "hyper_mean",
            RowBody::HyperTap { .. } => "hyper_tap",
            RowBody::MarkovBias { .. } => "markov_bias",
            RowBody::BlockGather { .. } => "block_gather",
            RowBody::ConfidenceHead { .. } => "confidence_head",
            RowBody::PoolTopk { .. } => "pool_topk",
            RowBody::GroupPool { .. } => "group_pool",
            RowBody::GroupTopk { .. } => "group_topk",
            RowBody::BlockRes { .. } => "block_res",
        }
    }

    pub fn describe(&self) -> String {
        format!("{self:?}")
    }

    fn group_bytes(t: &Target, heads: u32, dim: u32, max_groups: u32) -> u32 {
        (heads * dim + max_groups) * SCORE_BYTES + best_bytes(t)
    }

    fn shared_scores(t: &Target, heads: u32, dim: u32, max_groups: u32) -> bool {
        Self::group_bytes(t, heads, dim, max_groups) <= t.smem_static
    }

    fn blocks(params: &[Param]) -> bool {
        params.iter().any(|p| p.name == "w" && p.ty == Scalar::U8)
    }

    pub fn reads_blocks(&self, params: &[Param]) -> bool {
        matches!(self, RowBody::HeadMatvec { .. }) && Self::blocks(params)
    }

    fn planes(params: &[Param]) -> bool {
        params.iter().any(|p| p.name == "out_hi")
    }

    fn has(params: &[Param], name: &str) -> bool {
        params.iter().any(|p| p.name == name)
    }

    fn slot(params: &[Param], out: &mut Vec<(&'static str, Scalar, Role, Access)>) {
        if Self::has(params, "slot") {
            out.push(("slot", Scalar::I32, Role::Value, Access::Read));
        }
    }

    fn required(&self, params: &[Param]) -> Vec<(&'static str, Scalar, Role, Access)> {
        let mut out = Vec::new();
        match self {
            RowBody::SpanRope { .. } => {
                out.push(("x", Scalar::F32, Role::Activation, Access::Write));
                out.extend(POSITION);
                if Self::has(params, "ratio") {
                    out.push(("ratio", Scalar::I32, Role::Value, Access::Read));
                }
            }
            RowBody::RingWrite { .. } => {
                out.push(("src", Scalar::F32, Role::Activation, Access::Read));
                out.push(("dst", Scalar::Bf16, Role::Activation, Access::Write));
                out.extend(POSITION);
                out.push(("slots", Scalar::I32, Role::Activation, Access::Read));
                out.push(("slot", Scalar::I32, Role::Value, Access::Read));
                out.push((crate::scan::SLOT_BASE, Scalar::I32, Role::Value, Access::Read));
            }
            RowBody::StateWrite { .. } => {
                out.push(("src", Scalar::F32, Role::Activation, Access::Read));
                out.push(("dst", Scalar::Bf16, Role::Activation, Access::Write));
                out.extend(POSITION);
                out.extend(PAGED);
                Self::slot(params, &mut out);
                if Self::has(params, "ratio") {
                    out.push(("ratio", Scalar::I32, Role::Value, Access::Read));
                }
            }
            RowBody::IndexTopk { .. } => {
                out.push(("q", Scalar::F32, Role::Activation, Access::Read));
                out.push(("w", Scalar::F32, Role::Activation, Access::Read));
                out.push(("keys", Scalar::Bf16, Role::Activation, Access::Read));
                out.push(("idx", Scalar::I32, Role::Activation, Access::Write));
                out.extend(POSITION);
                out.extend(PAGED);
                out.push(("scale", Scalar::F32, Role::Value, Access::Read));
                out.push(("w_scale", Scalar::F32, Role::Value, Access::Read));
                if params.iter().any(|p| p.name == "ratio") {
                    out.push(("ratio", Scalar::I32, Role::Value, Access::Read));
                }
                Self::slot(params, &mut out);
                if Self::has(params, "cand") {
                    out.push(("cand", Scalar::I32, Role::Activation, Access::Write));
                    out.push(("cand_mode", Scalar::I32, Role::Value, Access::Read));
                }
                if params.iter().any(|p| p.name == "scores") {
                    out.push(("scores", Scalar::F32, Role::Activation, Access::Write));
                }
            }
            RowBody::HeadRms { .. } => {
                out.push(("x", Scalar::F32, Role::Activation, Access::Write));
                if params.iter().any(|p| p.name == "w") {
                    out.push(("w", Scalar::F32, Role::Weight, Access::Read));
                }
            }
            RowBody::BlockPool { .. } => {
                out.push(("raw", Scalar::Bf16, Role::Activation, Access::Read));
                if Self::has(params, "bias") {
                    out.push(("bias", Scalar::F32, Role::Weight, Access::Read));
                }
                out.push(("norm", Scalar::F32, Role::Weight, Access::Read));
                out.push(("dst", Scalar::Bf16, Role::Activation, Access::Write));
                out.extend(POSITION);
                out.extend(PAGED);
                out.push(("ratio", Scalar::I32, Role::Value, Access::Read));
                out.push(("overlap", Scalar::I32, Role::Value, Access::Read));
                Self::slot(params, &mut out);
                if Self::has(params, "latent") {
                    out.push(("latent", Scalar::F32, Role::Activation, Access::Write));
                }
            }
            RowBody::GroupPool { .. } => {
                out.push(("raw", Scalar::Bf16, Role::Activation, Access::Read));
                out.push(("norm", Scalar::F32, Role::Weight, Access::Read));
                out.push(("dst", Scalar::Bf16, Role::Activation, Access::Write));
                out.extend(POSITION);
                out.extend(PAGED);
            }
            RowBody::GroupTopk { .. } => {
                out.push(("q", Scalar::F32, Role::Activation, Access::Read));
                out.push(("norm", Scalar::F32, Role::Weight, Access::Read));
                out.push(("keys", Scalar::Bf16, Role::Activation, Access::Read));
                out.push(("idx", Scalar::I32, Role::Activation, Access::Write));
                out.extend(POSITION);
                out.extend(PAGED);
                out.push(("scale", Scalar::F32, Role::Value, Access::Read));
                if params.iter().any(|p| p.name == "scores") {
                    out.push(("scores", Scalar::F32, Role::Activation, Access::Write));
                }
            }
            RowBody::LayerNorm { .. } => {
                out.push(("x", Scalar::F32, Role::Activation, Access::Write));
                out.push(("w", Scalar::F32, Role::Weight, Access::Read));
                out.push(("b", Scalar::F32, Role::Weight, Access::Read));
            }
            RowBody::HyperPre { .. } => {
                out.push(("streams", Scalar::F32, Role::Activation, Access::Read));
                out.push(("proj", Scalar::F32, Role::Weight, Access::Read));
                out.push(("base", Scalar::F32, Role::Weight, Access::Read));
                out.push(("scale", Scalar::F32, Role::Weight, Access::Read));
                out.push(("x", Scalar::F32, Role::Activation, Access::Write));
                out.push(("mix", Scalar::F32, Role::Activation, Access::Write));
                if Self::has(params, "carry") {
                    out.push(("carry", Scalar::F32, Role::Activation, Access::Write));
                }
                out.push(("part", Scalar::F32, Role::Activation, Access::Write));
                out.push(("count", Scalar::I32, Role::Activation, Access::Write));
            }
            RowBody::HyperHead { .. } => {
                out.push(("streams", Scalar::F32, Role::Activation, Access::Read));
                out.push(("proj", Scalar::F32, Role::Weight, Access::Read));
                out.push(("base", Scalar::F32, Role::Weight, Access::Read));
                out.push(("scale", Scalar::F32, Role::Weight, Access::Read));
                out.push(("x", Scalar::F32, Role::Activation, Access::Write));
                out.push(("part", Scalar::F32, Role::Activation, Access::Write));
                out.push(("count", Scalar::I32, Role::Activation, Access::Write));
            }
            RowBody::HyperPost { .. } => {
                out.push(("x", Scalar::F32, Role::Activation, Access::Read));
                out.push(("mix", Scalar::F32, Role::Activation, Access::Read));
                out.push(("streams", Scalar::F32, Role::Activation, Access::Write));
            }
            RowBody::HyperExpand { .. } => {
                out.push(("x", Scalar::F32, Role::Activation, Access::Read));
                out.push(("streams", Scalar::F32, Role::Activation, Access::Write));
                if Self::has(params, "carry") {
                    out.push(("carry", Scalar::F32, Role::Activation, Access::Write));
                }
            }
            RowBody::HyperMean { .. } => {
                out.push(("streams", Scalar::F32, Role::Activation, Access::Read));
                out.push(("x", Scalar::F32, Role::Activation, Access::Write));
                if Self::has(params, "carry") {
                    out.push(("carry", Scalar::F32, Role::Activation, Access::Read));
                }
            }
            RowBody::BlockGather { .. } => {
                out.push(("tap", Scalar::F32, Role::Activation, Access::Read));
                out.push(("joined", Scalar::F32, Role::Activation, Access::Write));
                out.push(("pos", Scalar::I32, Role::Activation, Access::Read));
                out.push(("slots", Scalar::I32, Role::Activation, Access::Read));
            }
            RowBody::MarkovBias { .. } => {
                out.push(("logits", Scalar::F32, Role::Activation, Access::Read));
                out.push(("biased", Scalar::F32, Role::Activation, Access::Write));
                out.push(("prev", Scalar::I32, Role::Activation, Access::Read));
                out.push(("embed", Scalar::F32, Role::Weight, Access::Read));
                out.push(("head", Scalar::F32, Role::Weight, Access::Read));
                out.push(("rows", Scalar::I32, Role::Value, Access::Read));
                out.push(("stride", Scalar::I32, Role::Value, Access::Read));
            }
            RowBody::ConfidenceHead { .. } => {
                out.push(("x", Scalar::F32, Role::Activation, Access::Read));
                out.push(("prev", Scalar::I32, Role::Activation, Access::Read));
                out.push(("embed", Scalar::F32, Role::Weight, Access::Read));
                out.push(("proj", Scalar::F32, Role::Weight, Access::Read));
                out.push(("conf", Scalar::F32, Role::Activation, Access::Write));
                out.push(("stride", Scalar::I32, Role::Value, Access::Read));
            }
            RowBody::HyperTap { .. } => {
                out.push(("streams", Scalar::F32, Role::Activation, Access::Read));
                out.push(("tap", Scalar::F32, Role::Activation, Access::Write));
                out.extend(POSITION);
                out.push(("slots", Scalar::I32, Role::Activation, Access::Read));
                out.push(("slot_base", Scalar::I32, Role::Value, Access::Read));
            }
            RowBody::PoolTopk { .. } => {
                out.push(("q", Scalar::F32, Role::Activation, Access::Read));
                out.push(("w", Scalar::F32, Role::Activation, Access::Read));
                out.push(("keys", Scalar::Bf16, Role::Activation, Access::Read));
                out.push(("ape", Scalar::F32, Role::Weight, Access::Read));
                out.push(("idx", Scalar::I32, Role::Activation, Access::Write));
                out.extend(POSITION);
                out.extend(PAGED);
                out.push(("scale", Scalar::F32, Role::Value, Access::Read));
                out.push(("w_scale", Scalar::F32, Role::Value, Access::Read));
            }
            RowBody::HeadMatvec { .. } => {
                out.push(("x", Scalar::F32, Role::Activation, Access::Read));
                out.push(("w", if Self::blocks(params) { Scalar::U8 } else { Scalar::F32 }, Role::Weight, Access::Read));
                if Self::planes(params) {
                    out.push(("out_hi", Scalar::Bf16, Role::Activation, Access::Write));
                    out.push(("out_lo", Scalar::Bf16, Role::Activation, Access::Write));
                } else {
                    out.push(("y", Scalar::F32, Role::Activation, Access::Write));
                }
            }
            RowBody::BlockRes { mode: ResMode::Push, .. } => {
                out.push(("stack", Scalar::F32, Role::Activation, Access::Write));
                out.push(("prefix", Scalar::F32, Role::Activation, Access::Read));
                out.push(("slot", Scalar::I32, Role::Value, Access::Read));
            }
            RowBody::BlockRes { mode: ResMode::Mix, .. } => {
                out.push(("stack", Scalar::F32, Role::Activation, Access::Read));
                out.push(("prefix", Scalar::F32, Role::Activation, Access::Read));
                out.push(("w", Scalar::F32, Role::Weight, Access::Read));
                out.push(("y", Scalar::F32, Role::Activation, Access::Write));
                out.push(("count", Scalar::I32, Role::Value, Access::Read));
            }
            RowBody::BlockRes { mode: ResMode::Add | ResMode::Set, .. } => {
                out.push(("x", Scalar::F32, Role::Activation, Access::Read));
                out.push(("prefix", Scalar::F32, Role::Activation, Access::Write));
            }
            RowBody::BlockRes { mode: ResMode::Out, .. } => {
                out.push(("x", Scalar::F32, Role::Activation, Access::Write));
                out.push(("prefix", Scalar::F32, Role::Activation, Access::Write));
            }
        }
        out
    }

    pub fn check(&self, t: &Target, threads: u32, params: &[Param]) -> Result<(), String> {
        if t.language != Language::Cuda {
            return Err(format!("a {} body has only a CUDA lowering", self.family()));
        }
        let want = self.required(params);
        for (name, ty, role, access) in &want {
            match params.iter().find(|p| p.name == *name) {
                Some(p) if p.ty == *ty && p.role == *role && p.access == *access => {}
                Some(p) => return Err(format!("{} param {name:?} must be {ty:?} {role:?} {access:?}, not {:?} {:?} {:?}", self.family(), p.ty, p.role, p.access)),
                None => return Err(format!("{} needs a param named {name:?}", self.family())),
            }
        }
        if params.len() != want.len() {
            return Err(format!("{} takes exactly the params {:?}", self.family(), want.iter().map(|w| w.0).collect::<Vec<_>>()));
        }
        match self {
            RowBody::SpanRope { rot, head, .. } if *rot == 0 || !rot.is_multiple_of(2) || rot > head => Err("span_rope needs an even rot no wider than the head".into()),
            RowBody::SpanRope { rot, angles: Some(a), .. } if *a == 0 || *a > rot / 2 => Err("span_rope angles must be between 1 and rot / 2".into()),
            RowBody::SpanRope { theta: Some(t), .. } if !t.is_finite() || *t <= 0.0 => Err("span_rope theta must be positive".into()),
            RowBody::SpanRope { theta: None, angles: Some(_), .. } => Err("span_rope angles needs an explicit theta".into()),
            RowBody::StateWrite { width, rows, layers, stride, .. } if *width == 0 || *rows == 0 || *layers == 0 || stride < width => {
                Err("state_write needs a positive width, rows and layers and a stride of at least the width".into())
            }
            RowBody::StateWrite { width, stride, layers, fp8_from: Some(raw), .. } if stride != width || raw > layers || !threads.is_multiple_of(32) => {
                Err("an fp8 state_write needs a stride of its width, no more f16 layers than layers and whole warps".into())
            }
            RowBody::HeadRms { width, eps, .. } if *width == 0 || !eps.is_finite() || *eps < 0.0 => Err("head_rms needs a positive width and a finite eps".into()),
            RowBody::BlockPool { dim, rot, layers, eps, .. } if *dim == 0 || *layers == 0 || *rot == 0 || !rot.is_multiple_of(2) || rot > dim || !eps.is_finite() || *eps < 0.0 => {
                Err("block_pool needs a positive dim and layers, an even rot no wider than dim and a finite eps".into())
            }
            RowBody::BlockPool { dim, .. } if dim * SCORE_BYTES + best_bytes(t) > t.smem_static => {
                Err(shared_fact(t, dim * SCORE_BYTES + best_bytes(t), &format!("block_pool keeps a {dim} wide row in shared memory and")))
            }
            RowBody::GroupPool { dim, rot, layers, ratio, eps, .. } | RowBody::GroupTopk { dim, rot, layers, ratio, eps, .. }
                if *dim == 0 || *layers == 0 || *ratio == 0 || *rot == 0 || !rot.is_multiple_of(2) || rot > dim || !eps.is_finite() || *eps < 0.0 =>
            {
                Err(format!("{} needs a positive dim, layers and ratio, an even rot no wider than dim and a finite eps", self.family()))
            }
            RowBody::GroupPool { dim, .. } if dim * SCORE_BYTES + best_bytes(t) > t.smem_static => {
                Err(shared_fact(t, dim * SCORE_BYTES + best_bytes(t), &format!("group_pool keeps a {dim} wide row in shared memory and")))
            }
            RowBody::GroupTopk { heads, topk, max_groups, .. } if *heads == 0 || *topk == 0 || *max_groups == 0 => Err("group_topk needs positive heads, topk and max_groups".into()),
            RowBody::GroupTopk { topk, max_groups, .. } if topk > max_groups => Err("group_topk cannot select more groups than it scores".into()),
            RowBody::GroupTopk { heads, dim, .. } if Self::group_bytes(t, *heads, *dim, 0) > t.smem_static => {
                Err(shared_fact(t, Self::group_bytes(t, *heads, *dim, 0), &format!("group_topk keeps the {heads} x {dim} query in shared memory and")))
            }
            RowBody::GroupTopk { heads, dim, max_groups, .. } if !Self::shared_scores(t, *heads, *dim, *max_groups) && !params.iter().any(|p| p.name == "scores") => Err(format!(
                "{}; bind a scores scratch of max_groups floats per row for more",
                shared_fact(t, Self::group_bytes(t, *heads, *dim, *max_groups), &format!("group_topk with the query and {max_groups} group scores in shared memory"))
            )),
            RowBody::IndexTopk { expand, out_row, topk, .. } if *expand > 0 && *out_row < (topk + 1) * expand => {
                Err("index_topk expand writes topk + 1 groups of expand tokens; out_row is too small".into())
            }
            RowBody::IndexTopk { expand, .. } if *expand > 0 && !params.iter().any(|p| p.name == "ratio") => Err("index_topk expand needs the ratio param".into()),
            RowBody::IndexTopk { heads, dim, topk, max_keys, .. } if *heads == 0 || *dim == 0 || *topk == 0 || *max_keys == 0 => Err("index_topk needs positive heads, dim, topk and max_keys".into()),
            RowBody::IndexTopk { topk, max_keys, .. } if topk > max_keys => Err("index_topk cannot select more keys than it scores".into()),
            RowBody::IndexTopk { candidates, block, topk, .. } if *candidates > 0 && candidates * block < *topk => Err("index_topk candidate blocks must hold at least topk keys".into()),
            RowBody::IndexTopk { candidates, .. } if *candidates > 0 && !params.iter().any(|p| p.name == "cand") => Err("index_topk candidates need the cand and cand_mode params".into()),
            RowBody::IndexTopk { candidates, block, expand, .. } if *candidates > 0 && (*block == 0 || *expand > 0) => Err("index_topk candidates need a positive block and no expand".into()),
            RowBody::IndexTopk { max_keys, topk, candidates, block, .. }
                if index_topk_streams(t, *max_keys, *candidates, *block) && index_topk_stream(t, threads, *topk, *candidates, *block).is_none() =>
            {
                Err(format!(
                    "{}, and the streamed path for top {topk} with {candidates} candidate blocks on {threads} threads needs more",
                    shared_fact(t, index_topk_shared_bytes(t, *max_keys, *candidates, *block), &format!("index_topk with {max_keys} key scores in shared memory"))
                ))
            }
            RowBody::IndexTopk { max_keys, .. } if *max_keys > i32::MAX as u32 => Err(format!("index_topk addresses keys with 32 bit ints, so {max_keys} keys is too many")),
            RowBody::LayerNorm { width, eps, .. } if *width == 0 || !eps.is_finite() || *eps < 0.0 => Err("layernorm_segment needs a positive width and a finite eps".into()),
            RowBody::RingWrite { width, rows, layers, ring, .. } if *width == 0 || *rows == 0 || *layers == 0 || *ring == 0 => Err("ring_write needs a positive width, rows, layers and ring".into()),
            RowBody::HeadMatvec { inner, out, w_share, .. } if *inner == 0 || *out == 0 || *w_share == 0 => Err("head_matvec needs positive inner, out and w_share sizes".into()),
            RowBody::HeadMatvec { inner, w_head, w_inner, w_out, w_offset, .. }
                if Self::blocks(params) && (*w_inner != 1 || [inner, w_head, w_out, w_offset].iter().any(|v| !v.is_multiple_of(crate::gemm::MXFP8_BLOCK as u32))) =>
            {
                Err(format!("head_matvec reads mxfp8 blocks only along rows whose size and strides are multiples of {}", crate::gemm::MXFP8_BLOCK))
            }
            RowBody::HyperPre { streams, hidden, .. }
            | RowBody::HyperHead { streams, hidden, .. }
            | RowBody::HyperPost { streams, hidden }
            | RowBody::HyperExpand { streams, hidden }
            | RowBody::HyperMean { streams, hidden }
            | RowBody::HyperTap { streams, hidden, .. }
                if !(2..=MAX_STREAMS).contains(streams) || *hidden == 0 =>
            {
                Err(format!("{} needs 2 to {MAX_STREAMS} streams and a positive hidden size", self.family()))
            }
            RowBody::HyperPre { iters, norm_eps, eps, .. } if *iters == 0 || !norm_eps.is_finite() || *norm_eps < 0.0 || !eps.is_finite() || *eps < 0.0 => {
                Err("hyper_pre needs at least one Sinkhorn iteration and finite eps values".into())
            }
            RowBody::BlockGather { hidden, ring, taps } if *hidden == 0 || *ring == 0 || *taps == 0 => Err("block_gather needs a positive hidden size, ring and tap count".into()),
            RowBody::MarkovBias { vocab, rank } if *vocab == 0 || *rank == 0 => Err("markov_bias needs a positive vocab and rank".into()),
            RowBody::ConfidenceHead { hidden, rank } if *hidden == 0 || *rank == 0 => Err("confidence_head needs a positive hidden size and rank".into()),
            RowBody::HyperTap { window, taps, .. } if *window == 0 || *taps == 0 => Err("hyper_tap needs a positive window and tap count".into()),
            RowBody::PoolTopk { heads, dim, pool, pick, max_pools, .. } if *heads == 0 || *heads > 64 || *dim == 0 || *pool == 0 || *pick == 0 || *max_pools == 0 => {
                Err("pool_topk needs 1 to 64 heads and positive dim, pool, pick and max_pools".into())
            }
            RowBody::PoolTopk { max_pools, .. } if max_pools * SCORE_BYTES + best_bytes(t) > t.smem_static => {
                Err(shared_fact(t, max_pools * SCORE_BYTES + best_bytes(t), &format!("pool_topk with {max_pools} pool scores in shared memory")))
            }
            RowBody::PoolTopk { pick, pool, out_row, .. } if *out_row < pick * pool + pool - 1 => Err("pool_topk out_row must hold the picked pools and the open tail".into()),
            RowBody::BlockRes { hidden, blocks, eps, .. } if *hidden == 0 || *blocks == 0 || *blocks > 64 || !eps.is_finite() || *eps < 0.0 => {
                Err("block_res needs a positive hidden size, 1 to 64 blocks and a finite eps".into())
            }
            _ => Ok(()),
        }
    }

    fn index_topk_streamed(&self, k: &Kernel, tiles: StreamTiles, count: &str, entry: &str, key_layer: &str, emit: &str) -> Result<String, String> {
        let RowBody::IndexTopk { heads, dim, topk, max_keys, q_row, q_offset, w_row, w_offset, layers, candidates, block, .. } = self else { return Ok(String::new()) };
        let chunk = index_topk_stream_chunk(k.threads, *candidates, *block);
        let key_cap = tiles.key_cap;
        let splits = self.split_launch(k).map_or(1, |s| s.splits);
        let split = splits > 1;
        let merge = |v: &str, i: &str, size: &str, worse: &str| {
            format!(
                "        const int {v}_top = max(2, 1 << (32 - __clz({size} - 1)));
        for (int j = {size} + threadIdx.x; j < {v}_top; j += blockDim.x) {{ {v}[j] = -3.4e38f; {i}[j] = {worse}; }}
        __syncthreads();
        for (int span = 2; span <= {v}_top; span <<= 1) {{
            for (int gap = span >> 1; gap > 0; gap >>= 1) {{
                for (int a = threadIdx.x; a < {v}_top; a += blockDim.x) {{
                    const int b = a ^ gap;
                    if (b > a) {{
                        const bool down = (a & span) == 0;
                        const bool after = {v}[a] < {v}[b] || ({v}[a] == {v}[b] && {i}[a] > {i}[b]);
                        if (after == down) {{ float tv = {v}[a]; {v}[a] = {v}[b]; {v}[b] = tv; int ti = {i}[a]; {i}[a] = {i}[b]; {i}[b] = ti; }}
                    }}
                }}
                __syncthreads();
            }}
        }}
"
            )
        };
        let key_merge = merge("kv", "ki", "ksize", "0x7fffffff");
        let score = format!(
            "            const int tp = {entry};
            size_t at = (((size_t)table[tp / PAGE] * {layers} + {key_layer})) * PAGE + tp % PAGE;
            const bf16_t* kr = keys + at * DIM * KV_PLANES;
            s = 0.0f;
            for (int h = 0; h < HEADS; h++) {{
                float d = 0.0f;
                for (int j = 0; j < DIM; j++) d += qr[h * DIM + j] * (attn_float(kr[j]) + (KV_PLANES == 2 ? attn_float(kr[DIM + j]) : 0.0f));
                s += wr[h] * w_scale * fmaxf(d * scale, 0.0f);
            }}
"
        );
        let tiled = index_topk_tile(&k.target, *heads, *dim, k.threads, *topk, *candidates, *block);
        let scored = if tiled {
            format!(
                "            size_t at = 0;
            if (live) {{
                const int tp = {entry};
                at = ((size_t)table[tp / PAGE] * {layers} + {key_layer}) * PAGE + tp % PAGE;
            }}
            float s;
            {{
                const int lane = threadIdx.x & 31;
                const int g = lane >> 2;
                const int q4 = lane & 3;
                float acc[HEADS / 16][4][4];
#pragma unroll
                for (int mt = 0; mt < HEADS / 16; mt++)
#pragma unroll
                    for (int nt = 0; nt < 4; nt++)
#pragma unroll
                        for (int e = 0; e < 4; e++) acc[mt][nt][e] = 0.0f;
                size_t kat[4];
                bool klive[4];
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {{
                    kat[nt] = __shfl_sync(0xffffffffu, (unsigned long long)at, nt * 8 + g);
                    klive[nt] = __shfl_sync(0xffffffffu, (int)live, nt * 8 + g) != 0;
                }}
#pragma unroll 2
                for (int k0 = 0; k0 < DIM; k0 += 16) {{
                    unsigned bh[4][2], bl[4][2];
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {{
                        const unsigned* kw = (const unsigned*)(keys + kat[nt] * DIM * KV_PLANES + k0 + 2 * q4);
                        bh[nt][0] = klive[nt] ? kw[0] : 0u;
                        bh[nt][1] = klive[nt] ? kw[4] : 0u;
                        bl[nt][0] = KV_PLANES == 2 && klive[nt] ? kw[DIM / 2] : 0u;
                        bl[nt][1] = KV_PLANES == 2 && klive[nt] ? kw[DIM / 2 + 4] : 0u;
                    }}
#pragma unroll
                    for (int mt = 0; mt < HEADS / 16; mt++) {{
                        const float* qa = qr + (mt * 16 + g) * DIM + k0 + 2 * q4;
                        const float* qb = qa + 8 * DIM;
                        const unsigned ah[4] = {{pack_hi(qa[0], qa[1]), pack_hi(qb[0], qb[1]), pack_hi(qa[8], qa[9]), pack_hi(qb[8], qb[9])}};
                        const unsigned al[4] = {{pack_lo(qa[0], qa[1]), pack_lo(qb[0], qb[1]), pack_lo(qa[8], qa[9]), pack_lo(qb[8], qb[9])}};
#pragma unroll
                        for (int nt = 0; nt < 4; nt++) {{
                            if (KV_PLANES == 2) {{
                                mma_hi_lo(acc[mt][nt], ah, al, bh[nt][0], bh[nt][1], bl[nt][0], bl[nt][1]);
                            }} else {{
                                mma_f16(acc[mt][nt], al[0], al[1], al[2], al[3], bh[nt][0], bh[nt][1]);
                                mma_f16(acc[mt][nt], ah[0], ah[1], ah[2], ah[3], bh[nt][0], bh[nt][1]);
                            }}
                        }}
                    }}
                }}
                float p[4][2];
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {{ p[nt][0] = 0.0f; p[nt][1] = 0.0f; }}
#pragma unroll
                for (int mt = 0; mt < HEADS / 16; mt++) {{
                    const float w0 = wr[mt * 16 + g] * w_scale;
                    const float w1 = wr[mt * 16 + g + 8] * w_scale;
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {{
                        p[nt][0] += w0 * fmaxf(acc[mt][nt][0] * scale, 0.0f) + w1 * fmaxf(acc[mt][nt][2] * scale, 0.0f);
                        p[nt][1] += w0 * fmaxf(acc[mt][nt][1] * scale, 0.0f) + w1 * fmaxf(acc[mt][nt][3] * scale, 0.0f);
                    }}
                }}
#pragma unroll
                for (int nt = 0; nt < 4; nt++)
#pragma unroll
                    for (int e = 0; e < 2; e++)
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) p[nt][e] += __shfl_xor_sync(0xffffffffu, p[nt][e], o);
                if (g == 0) {{
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {{
                        ksc[(threadIdx.x & ~31) + nt * 8 + 2 * q4] = p[nt][0];
                        ksc[(threadIdx.x & ~31) + nt * 8 + 2 * q4 + 1] = p[nt][1];
                    }}
                }}
                __syncwarp();
                s = live ? ksc[threadIdx.x] : -3.0e30f;
                __syncwarp();
            }}
"
            )
        } else {
            format!("            float s = -3.0e30f;\n            if (live) {{\n{score}            }}\n")
        };
        let push_key = "            if (live && (s > kcut || (s == kcut && t < kcut_i))) {
                const int slot = atomicAdd(&kfill, 1);
                kv[ksize + slot] = s;
                ki[ksize + slot] = t;
            }
";
        let key_step = format!(
            "        __syncthreads();
        const int kgot = kfill;
        __syncthreads();
        if (kgot > 0) {{
            const int before = ksize + kgot;
            __syncthreads();
            if (threadIdx.x == 0) ksize = before;
            __syncthreads();
{key_merge}            if (threadIdx.x == 0) {{
                ksize = min(ksize, TOPK);
                kfill = 0;
                if (ksize == TOPK) {{ kcut = kv[TOPK - 1]; kcut_i = ki[TOPK - 1]; }}
            }}
            __syncthreads();
        }}
"
        );
        let (walk, writer) = if *candidates > 0 {
            let block_merge = merge("bv", "bi", "bsize", "0x7fffffff");
            let base_of =
                if split { "const int per = ((n + (int)gridDim.x - 1) / (int)gridDim.x + CHUNK - 1) / CHUNK * CHUNK;\n        const int base = blockIdx.x * per;" } else { "const int base = 0;" };
            let hi_of = if split { "const int hi = min(n, base + per);" } else { "const int hi = n;" };
            (
                format!(
                    "    if (cand_mode == 2) {{
        const int filled = min(CK, blocks);
        for (int c0 = 0; c0 < filled; c0 += CHUNK / CB) {{
            const int c = c0 + (int)threadIdx.x / CB;
            const int b = threadIdx.x < CHUNK && c < CK ? cr[c] : -1;
            const int t = b * CB + (int)threadIdx.x % CB;
            const bool live = b >= 0 && b < blocks && t < n;
{scored}{push_key}{key_step}        }}
    }} else {{
        {base_of}
        {hi_of}
        for (int t0 = base; t0 < hi; t0 += CHUNK) {{
            const int t = t0 + (int)threadIdx.x;
            const bool live = t < hi;
{scored}            if ((int)threadIdx.x < CHUNK) tile[threadIdx.x] = s;
{push_key}{key_step}            if (cand_mode == 1) {{
                for (int lb = threadIdx.x; lb < CHUNK / CB; lb += blockDim.x) {{
                    const int b = t0 / CB + lb;
                    if (b >= blocks) continue;
                    float m = -3.0e30f;
                    for (int j = 0; j < CB && b * CB + j < n; j++) m = fmaxf(m, tile[b * CB + j - t0]);
                    if (b == blocks - 1) m = 3.0e38f;
                    if (m > bcut || (m == bcut && b < bcut_i)) {{
                        const int slot = atomicAdd(&bfill, 1);
                        bv[bsize + slot] = m;
                        bi[bsize + slot] = b;
                    }}
                }}
                __syncthreads();
                const int bgot = bfill;
                __syncthreads();
                if (bgot > 0) {{
                    const int before = bsize + bgot;
                    __syncthreads();
                    if (threadIdx.x == 0) bsize = before;
                    __syncthreads();
{block_merge}                    if (threadIdx.x == 0) {{
                        bsize = min(bsize, CK);
                        bfill = 0;
                        if (bsize == CK) {{ bcut = bv[CK - 1]; bcut_i = bi[CK - 1]; }}
                    }}
                }}
            }}
            __syncthreads();
        }}
    }}
"
                ),
                if split {
                    "    if (cand_mode == 1 && gridDim.x == 1) for (int c = threadIdx.x; c < CK; c += blockDim.x) cr[c] = blocks > CK ? bi[c] : (c < blocks ? c : -1);\n".to_string()
                } else {
                    "    if (cand_mode == 1) for (int c = threadIdx.x; c < CK; c += blockDim.x) cr[c] = blocks > CK ? bi[c] : (c < blocks ? c : -1);\n".to_string()
                },
            )
        } else {
            let base_of = if split { "const int base = blockIdx.x * CHUNK;" } else { "const int base = 0;" };
            let hi_of = if split { "const int hi = min(n, base + CHUNK);" } else { "const int hi = n;" };
            (
                format!(
                    "    {base_of}
    {hi_of}
    for (int t0 = base; t0 < hi; t0 += CHUNK) {{
        const int t = t0 + (int)threadIdx.x;
        const bool live = t < hi;
{scored}{push_key}{key_step}    }}
"
                ),
                String::new(),
            )
        };
        let block_decls = if *candidates > 0 {
            format!(
                "    constexpr int CB = {block};
    constexpr int CK = {candidates};
    __shared__ float bv[{cap}];
    __shared__ int bi[{cap}];
    __shared__ float tile[CHUNK];
    __shared__ int bsize, bfill;
    __shared__ float bcut;
    __shared__ int bcut_i;
    int* cr = cand + (size_t)row * CK;
    const int blocks = (n + CB - 1) / CB;
    if (threadIdx.x == 0) {{ bsize = 0; bfill = 0; bcut = -3.4e38f; bcut_i = 0x7fffffff; }}
",
                cap = tiles.block_cap
            )
        } else {
            String::new()
        };
        let split_decl = if split {
            format!(
                "    constexpr int SPLITS = {splits};
    constexpr int PART = {part};
    constexpr int CB = {block};
    constexpr int CK = {candidates};
    __shared__ float bv[{cap}];
    __shared__ int bi[{cap}];
    __shared__ float tile[CHUNK];
    __shared__ int bsize, bfill;
    __shared__ float bcut;
    __shared__ int bcut_i;
    float* sk = scores + ((size_t)row * SPLITS + blockIdx.x) * PART;
    int* si = (int*)(sk + {key_cap});
    int* sc = si + {key_cap};
    int* kcount = sc + {block_cap};
    float* bmax = (float*)kcount + 2;
    int* cr = cand + (size_t)row * CK;
    const int blocks = (n + CB - 1) / CB;
    if (threadIdx.x == 0) {{ bsize = 0; bfill = 0; bcut = -3.4e38f; bcut_i = 0x7fffffff; }}
",
                cap = tiles.block_cap,
                part = (key_cap + tiles.block_cap) as usize * 2 + 2 + tiles.block_cap as usize,
                block_cap = tiles.block_cap
            )
        } else {
            block_decls.clone()
        };
        let split_store = if split {
            "    if (cand_mode != 2 && gridDim.x > 1) {
        __syncthreads();
        for (int r = threadIdx.x; r < ksize; r += blockDim.x) { sk[r] = kv[r]; si[r] = ki[r]; }
        for (int c = threadIdx.x; c < CK; c += blockDim.x) { sc[c] = c < bsize ? bi[c] : -1; bmax[c] = c < bsize ? bv[c] : -3.4e38f; }
        if (threadIdx.x == 0) { kcount[0] = ksize; kcount[1] = bsize; }
        return;
    }\n"
            .to_string()
        } else {
            String::new()
        };
        let split_guard = if split { "    if (cand_mode == 2 && blockIdx.x > 0) return;\n".to_string() } else { String::new() };
        let tile_decl = if tiled { format!("    __shared__ float ksc[{}];\n", k.threads) } else { String::new() };
        Ok(format!(
            "    constexpr int HEADS = {heads};
    constexpr int DIM = {dim};
    constexpr int TOPK = {topk};
    constexpr int CHUNK = {chunk};
    __shared__ float kv[{key_cap}];
    __shared__ int ki[{key_cap}];
    __shared__ int ksize, kfill;
    __shared__ float kcut;
    __shared__ int kcut_i;
{tile_decl}    const int row = blockIdx.y;
    const int n = min({count}, {max_keys});
    const float* qr = q + (size_t)row * {q_row} + {q_offset};
    const float* wr = w + (size_t)row * {w_row} + {w_offset};
    const int* table = seq_table(block_table, slots, row, pages);
    if (threadIdx.x == 0) {{ ksize = 0; kfill = 0; kcut = -3.4e38f; kcut_i = 0x7fffffff; }}
{split_guard}{split_decl}    __syncthreads();
{walk}    __syncthreads();
{split_store}{writer}    for (int r = threadIdx.x; r < TOPK; r += blockDim.x) {{
        const int at = ki[r];
        const bool live = r < ksize && kv[r] > -1.0e30f;
        {emit}
    }}
"
        ))
    }

    fn index_topk_split_merge(&self, k: &Kernel, tiles: StreamTiles, emit: &str, count: &str) -> Result<String, String> {
        let RowBody::IndexTopk { heads, dim, topk, max_keys, q_row, q_offset, w_row, w_offset, candidates, block, .. } = self else { return Ok(String::new()) };
        let splits = self.split_launch(k).map_or(1, |s| s.splits);
        if splits <= 1 {
            return Ok(String::new());
        }
        let key_cap = tiles.key_cap;
        let block_cap = tiles.block_cap;
        let part = (key_cap + block_cap) as usize * 2 + 2 + block_cap as usize;
        Ok(format!(
            "    constexpr int HEADS = {heads};
    constexpr int DIM = {dim};
    constexpr int TOPK = {topk};
    constexpr int SPLITS = {splits};
    constexpr int PART = {part};
    constexpr int CK = {candidates};
    __shared__ float wv[32];
    __shared__ int wi[32];
    __shared__ int ws[32];
    __shared__ int head[SPLITS];
    __shared__ int left[SPLITS];
    __shared__ int chead[SPLITS];
    __shared__ int cleft[SPLITS];
    __shared__ int parts, total, last;
    const int row = blockIdx.y;
    const int n = min({count}, {max_keys});
    const float* qr = q + (size_t)row * {q_row} + {q_offset};
    const float* wr = w + (size_t)row * {w_row} + {w_offset};
    const int* table = seq_table(block_table, slots, row, pages);
    int* cr = cand + (size_t)row * CK;
    if (cand_mode == 2) return;
    if (threadIdx.x == 0) {{ parts = 0; total = 0; last = 0; }}
    __syncthreads();
    for (int s = threadIdx.x; s < SPLITS; s += blockDim.x) {{
        const int* kcount = (const int*)(scores + ((size_t)row * SPLITS + s) * PART + {key_cap} + {key_cap} + {block_cap});
        left[s] = kcount[0];
        head[s] = 0;
        cleft[s] = kcount[1];
        chead[s] = 0;
        if (left[s] > 0) {{
            atomicAdd(&parts, 1);
            atomicAdd(&total, left[s]);
            atomicMax(&last, s);
        }}
    }}
    __syncthreads();
    const int rounds = parts > 1 ? min(TOPK, total) : 0;
    for (int r = threadIdx.x; r < TOPK; r += blockDim.x) {{
        const float* sk = scores + ((size_t)row * SPLITS + last) * PART;
        const bool held = parts == 1 && r < total && sk[r] > -3.0e30f;
        const int at = held ? ((const int*)(sk + {key_cap}))[r] : -1;
        const bool live = held && at < n;
        {emit}
    }}
    __syncthreads();
    for (int r = 0; r < rounds; r++) {{
        float bv_ = -3.4e38f; int bi_ = 0x7fffffff; int bs_ = -1;
        for (int s = threadIdx.x; s < SPLITS; s += blockDim.x) {{
            if (head[s] < left[s]) {{
                const float* sk = scores + ((size_t)row * SPLITS + s) * PART;
                const float v = sk[head[s]];
                const int i = ((const int*)(sk + {key_cap}))[head[s]];
                if (v > bv_ || (v == bv_ && i < bi_)) {{ bv_ = v; bi_ = i; bs_ = s; }}
            }}
        }}
        for (int o = 16; o > 0; o >>= 1) {{
            const float ov = __shfl_down_sync(0xffffffffu, bv_, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi_, o);
            const int os = __shfl_down_sync(0xffffffffu, bs_, o);
            if (ov > bv_ || (ov == bv_ && oi < bi_)) {{ bv_ = ov; bi_ = oi; bs_ = os; }}
        }}
        if ((threadIdx.x & 31) == 0) {{ wv[threadIdx.x >> 5] = bv_; wi[threadIdx.x >> 5] = bi_; ws[threadIdx.x >> 5] = bs_; }}
        __syncthreads();
        if (threadIdx.x == 0) {{
            float v = -3.4e38f;
            int at = 0x7fffffff;
            int from = -1;
            for (int w8 = 0; w8 < (int)(blockDim.x >> 5); w8++) {{
                if (wv[w8] > v || (wv[w8] == v && wi[w8] < at)) {{ v = wv[w8]; at = wi[w8]; from = ws[w8]; }}
            }}
            if (v > -3.0e30f) {{
                head[from]++;
                bool live = at < n;
                {emit}
            }} else {{
                const int at = -1;
                const bool live = false;
                {emit}
            }}
        }}
        __syncthreads();
    }}
    for (int r = 0; r < CK && cand_mode == 1 && n > CK * {block}; r++) {{
        float bv_ = -3.4e38f; int bi_ = 0x7fffffff; int bs_ = -1;
        for (int s = threadIdx.x; s < SPLITS; s += blockDim.x) {{
            if (chead[s] < cleft[s]) {{
                const float* sk = scores + ((size_t)row * SPLITS + s) * PART;
                const float v = sk[{key_cap} + {key_cap} + {block_cap} + 2 + chead[s]];
                const int i = ((const int*)(sk + {key_cap} + {key_cap}))[chead[s]];
                if (v > bv_ || (v == bv_ && i < bi_)) {{ bv_ = v; bi_ = i; bs_ = s; }}
            }}
        }}
        for (int o = 16; o > 0; o >>= 1) {{
            const float ov = __shfl_down_sync(0xffffffffu, bv_, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi_, o);
            const int os = __shfl_down_sync(0xffffffffu, bs_, o);
            if (ov > bv_ || (ov == bv_ && oi < bi_)) {{ bv_ = ov; bi_ = oi; bs_ = os; }}
        }}
        if ((threadIdx.x & 31) == 0) {{ wv[threadIdx.x >> 5] = bv_; wi[threadIdx.x >> 5] = bi_; ws[threadIdx.x >> 5] = bs_; }}
        __syncthreads();
        if (threadIdx.x == 0) {{
            float v = -3.4e38f;
            int at = 0x7fffffff;
            int from = -1;
            for (int w8 = 0; w8 < (int)(blockDim.x >> 5); w8++) {{
                if (wv[w8] > v || (wv[w8] == v && wi[w8] < at)) {{ v = wv[w8]; at = wi[w8]; from = ws[w8]; }}
            }}
            if (v > -3.0e30f) {{
                chead[from]++;
                cr[r] = at;
            }} else {{
                cr[r] = -1;
            }}
        }}
        __syncthreads();
    }}
    __syncthreads();
    if (cand_mode == 1 && n <= CK * {block}) {{
        const int blocks = (n + {block} - 1) / {block};
        for (int c = threadIdx.x; c < CK; c += blockDim.x) cr[c] = c < blocks ? c : -1;
    }}
"
        ))
    }

    pub fn emit_cuda(&self, k: &Kernel) -> Result<String, String> {
        let sig: Vec<String> = k
            .params
            .iter()
            .map(|p| {
                let ty = match p.ty {
                    Scalar::F32 => "float",
                    Scalar::U32 => "unsigned",
                    Scalar::Bf16 => "bf16_t",
                    Scalar::I32 => "int",
                    Scalar::U8 => "unsigned char",
                    Scalar::F16 => "f16_t",
                };
                match (p.role, p.access) {
                    (Role::Value, _) => format!("{ty} {}", p.name),
                    (_, Access::Read) => format!("const {ty}* {}", p.name),
                    (_, Access::Write) => format!("{ty}* {}", p.name),
                }
            })
            .collect();
        let head = format!("extern \"C\" __global__ void __launch_bounds__({}) {}({}) {{\n", k.threads, k.name, sig.join(", "));
        let body = match self {
            RowBody::SpanRope { row, head: stride, offset, rot, style, invert, theta, angles } => {
                let (a, b) = match style {
                    RopeStyle::Halves => ("i", "i + ROT_SPAN / 2"),
                    RopeStyle::Pairs => ("2 * i", "2 * i + 1"),
                };
                let (freq, mscale) = match theta {
                    Some(t) => (format!("powf({}f, -(float)(2 * i) / (float)ROT_SPAN)", crate::lit(*t)), "1.0f"),
                    None => ("rope_inv_freq(i, layer)".to_string(), "ROPE_MSCALE"),
                };
                let count = angles.unwrap_or(rot / 2);
                let at = if Self::has(&k.params, "ratio") { "(ratio > 1 ? p / ratio * ratio : p)" } else { "p" };
                format!(
                    "    constexpr int ROT_SPAN = {rot};
    const int row = blockIdx.y;
    const int p = pos[row * pos_step] + row * row_step;
    float* v = x + (size_t)row * {row} + (size_t)blockIdx.x * {stride} + {offset};
    for (int i = threadIdx.x; i < {count}; i += blockDim.x) {{
        float angle = (float){at} * {freq};
        float c = cosf(angle) * {mscale};
        float s = {sign}sinf(angle) * {mscale};
        float a = v[{a}];
        float b = v[{b}];
        v[{a}] = a * c - b * s;
        v[{b}] = b * c + a * s;
    }}
",
                    sign = if *invert { "-" } else { "" }
                )
            }
            RowBody::StateWrite { src_row, src_offset, layers, rows, width, fp8_from: Some(raw), .. } => {
                let prefix = format!("{}_dst", k.name);
                let rows = crate::cuda::paged::PagedRows { prefix: &prefix, layers: *layers, rows: *rows, width: *width, raw: *raw };
                return Ok(format!(
                    "{helpers}{head}    __shared__ float scratch[32];
    const int row = blockIdx.y;
    const int r = blockIdx.x;
    const int p = pos[row * pos_step] + row * row_step;
{closes}    const int* table = seq_table(block_table, slots, row, pages);
    const float* in = src + (size_t)row * {src_row} + {src_offset} + (size_t)r * {width};
    bf16_t* out = {prefix}_row(dst, table, {layer}, r, p);
    if ({prefix}_q({layer})) {{
        float amax = 0.0f;
        for (int d = threadIdx.x; d < {width}; d += blockDim.x) amax = fmaxf(amax, fabsf(in[d]));
        amax = block_reduce<true>(amax, scratch);
        const float sc = amax > 0.0f ? amax / 448.0f : 1.0f;
        for (int d = threadIdx.x; d < {width}; d += blockDim.x) ((unsigned char*)out)[d] = (unsigned char)(f32x2_to_e4m3x2(in[d] / sc, 0.0f) & 0xffu);
        if (threadIdx.x == 0) *{prefix}_scale_ptr(dst, table, {layer}, r, p) = sc;
    }} else {{
        for (int d = threadIdx.x; d < {width}; d += blockDim.x) out[d] = (bf16_t)attn_bits(in[d]);
    }}
}}

",
                    helpers = rows.helpers(),
                    layer = if Self::has(&k.params, "slot") { "slot" } else { "layer" },
                    closes = if Self::has(&k.params, "ratio") { "    if (ratio > 1 && (p + 1) % ratio != 0) return;\n" } else { "" },
                ));
            }
            RowBody::StateWrite { src_row, src_offset, layers, rows, width, stride, .. } => format!(
                "    const int row = blockIdx.y;
    const int r = blockIdx.x;
    const int p = pos[row * pos_step] + row * row_step;
{closes}    const int* table = seq_table(block_table, slots, row, pages);
    size_t {cell} = (((size_t)table[p / PAGE] * {layers} + {layer}) * {rows} + r) * PAGE + p % PAGE;
    bf16_t* out = dst + {cell} * {stride} * KV_PLANES;
    const float* in = src + (size_t)row * {src_row} + {src_offset} + (size_t)r * {width};
    for (int d = threadIdx.x; d < {width}; d += blockDim.x) {{
        unsigned hi, lo;
        attn_split(in[d], hi, lo);
        out[d] = (bf16_t)hi;
        if (KV_PLANES == 2) out[{stride} + d] = (bf16_t)lo;
    }}
",
                layer = if Self::has(&k.params, "slot") { "slot" } else { "layer" },
                cell = if Self::has(&k.params, "slot") { "cell" } else { "slot" },
                closes = if Self::has(&k.params, "ratio") { "    if (ratio > 1 && (p + 1) % ratio != 0) return;\n" } else { "" },
            ),
            RowBody::RingWrite { src_row, src_offset, layers, rows, width, sink, ring } => format!(
                "    const int row = blockIdx.y;
    const int r = blockIdx.x;
    const int p = pos[row * pos_step] + row * row_step;
    const int at = p < {sink} ? p : {sink} + (p - {sink}) % {ring};
    bf16_t* out = dst + ((((size_t)({base} + slots[row]) * {layers} + slot) * {rows} + r) * ({sink} + {ring}) + at) * {width};
    const float* in = src + (size_t)row * {src_row} + {src_offset} + (size_t)r * {width};
    for (int d = threadIdx.x; d < {width}; d += blockDim.x) out[d] = (bf16_t)attn_bits(in[d]);
",
                base = crate::scan::SLOT_BASE,
            ),
            RowBody::LayerNorm { width, row, head, offset, eps } => format!(
                "    constexpr int WIDTH = {width};
    __shared__ float scratch[32];
    float* v = x + (size_t)blockIdx.y * {row} + (size_t)blockIdx.x * {head} + {offset};
    float sum = 0.0f;
    for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) sum += v[i];
    float mean = kir_block_sum(sum, scratch) / WIDTH;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) sq += (v[i] - mean) * (v[i] - mean);
    float inv = rsqrtf(kir_block_sum(sq, scratch) / WIDTH + {eps}f);
    for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) v[i] = w[i] * ((v[i] - mean) * inv) + b[i];
",
                eps = crate::lit(*eps),
            ),
            RowBody::IndexTopk { heads, dim, topk, max_keys, q_row, q_offset, w_row, w_offset, out_row, layers, expand, candidates, block } => {
                let compressed = k.params.iter().any(|p| p.name == "ratio");
                let key_layer = if Self::has(&k.params, "slot") { "slot" } else { "layer" };
                let (count, entry) = match (compressed, *expand > 0) {
                    (true, true) => ("(pos[row * pos_step] + row * row_step) / ratio", "t * ratio + ratio - 1"),
                    (true, false) => ("(pos[row * pos_step] + row * row_step + 1) / ratio", "t * ratio + ratio - 1"),
                    _ => ("pos[row * pos_step] + row * row_step + 1", "t"),
                };
                let (emit, tail) = if *expand > 0 {
                    (
                        format!("for (int k = 0; k < {expand}; k++) idx[(size_t)row * {out_row} + r * {expand} + k] = live ? at * {expand} + k : -1;"),
                        format!(
                            "    {{
        const int qp = pos[row * pos_step] + row * row_step;
        const int own = qp / ratio;
        for (int k = threadIdx.x; k < {out_row} - TOPK * {expand}; k += blockDim.x) {{
            const int tok = own * {expand} + k;
            idx[(size_t)row * {out_row} + TOPK * {expand} + k] = k < {expand} && tok <= qp ? tok : -1;
        }}
    }}
"
                        ),
                    )
                } else {
                    (format!("idx[(size_t)row * {out_row} + r] = live ? at : -1;"), String::new())
                };
                let streamed = index_topk_streams(&k.target, *max_keys, *candidates, *block);
                if streamed {
                    let tiles =
                        index_topk_stream(&k.target, k.threads, *topk, *candidates, *block).ok_or_else(|| format!("{}: the streamed index_topk does not fit {}", k.name, k.target.smem_fact()))?;
                    let splits = self.split_launch(k).map_or(1, |s| s.splits);
                    let merge_name = format!("{}_split_merge", k.name);
                    let main = self.index_topk_streamed(k, tiles, count, entry, key_layer, &emit)?;
                    let mut out = format!("{head}{main}{tail}}}\n\n");
                    if splits > 1 {
                        let merge_sig = k
                            .params
                            .iter()
                            .map(|p| {
                                let ty = match p.ty {
                                    Scalar::F32 => "float",
                                    Scalar::U32 => "unsigned",
                                    Scalar::Bf16 => "bf16_t",
                                    Scalar::I32 => "int",
                                    Scalar::U8 => "unsigned char",
                                    Scalar::F16 => "f16_t",
                                };
                                match (p.role, p.access) {
                                    (Role::Value, _) => format!("{ty} {}", p.name),
                                    (_, Access::Read) => format!("const {ty}* {}", p.name),
                                    (_, Access::Write) => format!("{ty}* {}", p.name),
                                }
                            })
                            .collect::<Vec<_>>()
                            .join(", ");
                        let merge_head = format!("extern \"C\" __global__ void __launch_bounds__({}) {merge_name}({merge_sig}) {{\n", k.threads);
                        out.push_str(&merge_head);
                        out.push_str(&self.index_topk_split_merge(k, tiles, &emit, count)?);
                        out.push_str("}\n\n");
                    }
                    return Ok(out);
                }
                let filter = if *candidates > 0 {
                    format!(
                        "    if (cand_mode != 0) {{
        constexpr int CB = {block};
        constexpr int CK = {candidates};
        int* cr = cand + (size_t)row * CK;
        const int blocks = (n + CB - 1) / CB;
        if (cand_mode == 1) {{
            if (blocks > CK) {{
                __shared__ float bscore[(MAX_KEYS + CB - 1) / CB];
                for (int b = threadIdx.x; b < blocks; b += blockDim.x) {{
                    float m = -3.0e30f;
                    for (int j = b * CB; j < min(n, b * CB + CB); j++) m = fmaxf(m, score[j]);
                    bscore[b] = b == blocks - 1 ? 3.0e38f : m;
                }}
                __syncthreads();
                for (int b = threadIdx.x; b < blocks; b += blockDim.x) {{
                    int above = 0;
                    for (int o = 0; o < blocks; o++) above += bscore[o] > bscore[b] || (bscore[o] == bscore[b] && o < b);
                    if (above < CK) cr[above] = b;
                }}
            }} else {{
                for (int c = threadIdx.x; c < CK; c += blockDim.x) cr[c] = c < blocks ? c : -1;
            }}
            __syncthreads();
        }} else {{
            __shared__ unsigned char keep[(MAX_KEYS + CB - 1) / CB];
            for (int b = threadIdx.x; b < (MAX_KEYS + CB - 1) / CB; b += blockDim.x) keep[b] = 0;
            __syncthreads();
            for (int c = threadIdx.x; c < CK; c += blockDim.x) {{
                const int b = cr[c];
                if (b >= 0 && b < blocks) keep[b] = 1;
            }}
            __syncthreads();
            for (int t = threadIdx.x; t < n; t += blockDim.x) if (!keep[t / CB]) score[t] = -3.0e30f;
            __syncthreads();
        }}
    }}
"
                    )
                } else {
                    String::new()
                };
                format!(
                    "    constexpr int HEADS = {heads};
    constexpr int DIM = {dim};
    constexpr int TOPK = {topk};
    constexpr int MAX_KEYS = {max_keys};
    __shared__ float score[MAX_KEYS];
    __shared__ float best_v[32];
    __shared__ int best_i[32];
    const int row = blockIdx.y;
    const int n = min({count}, MAX_KEYS);
    const float* qr = q + (size_t)row * {q_row} + {q_offset};
    const float* wr = w + (size_t)row * {w_row} + {w_offset};
    const int* table = seq_table(block_table, slots, row, pages);
    for (int t = threadIdx.x; t < MAX_KEYS; t += blockDim.x) {{
        float s = -3.0e30f;
        if (t < n) {{
            const int tp = {entry};
            size_t at = (((size_t)table[tp / PAGE] * {layers} + {key_layer})) * PAGE + tp % PAGE;
            const bf16_t* kr = keys + at * DIM * KV_PLANES;
            s = 0.0f;
            for (int h = 0; h < HEADS; h++) {{
                float d = 0.0f;
                for (int j = 0; j < DIM; j++) d += qr[h * DIM + j] * (attn_float(kr[j]) + (KV_PLANES == 2 ? attn_float(kr[DIM + j]) : 0.0f));
                s += wr[h] * w_scale * fmaxf(d * scale, 0.0f);
            }}
        }}
        score[t] = s;
    }}
    __syncthreads();
{filter}    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    for (int r = 0; r < TOPK; r++) {{
        float bv = -3.0e30f;
        int bi = MAX_KEYS;
        for (int t = threadIdx.x; t < MAX_KEYS; t += blockDim.x) {{
            if (score[t] > bv) {{ bv = score[t]; bi = t; }}
        }}
        for (int o = 16; o > 0; o >>= 1) {{
            float ov = __shfl_xor_sync(0xffffffff, bv, o);
            int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
        }}
        if (lane == 0) {{ best_v[warp] = bv; best_i[warp] = bi; }}
        __syncthreads();
        if (threadIdx.x == 0) {{
            float v = best_v[0];
            int at = best_i[0];
            for (int i = 1; i < warps; i++) {{
                if (best_v[i] > v || (best_v[i] == v && best_i[i] < at)) {{ v = best_v[i]; at = best_i[i]; }}
            }}
            bool live = r < n && at < MAX_KEYS{masked};
            {emit}
            if (live) score[at] = -3.0e30f;
        }}
        __syncthreads();
    }}
{tail}",
                    masked = if *candidates > 0 { " && v > -1.0e30f" } else { "" },
                )
            }
            RowBody::HeadRms { row, head, offset, width, eps } => format!(
                "    __shared__ float part[32];
    const int r = blockIdx.y;
    float* v = x + (size_t)r * {row} + (size_t)blockIdx.x * {head} + {offset};
    float ss = 0.0f;
    for (int i = threadIdx.x; i < {width}; i += blockDim.x) ss += v[i] * v[i];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < ((int)blockDim.x + 31) / 32; w++) total += part[w];
    const float inv = rsqrtf(total / {width}.0f + {eps}f);
    for (int i = threadIdx.x; i < {width}; i += blockDim.x) v[i] *= inv{weight};
",
                eps = crate::lit(*eps),
                weight = if k.params.iter().any(|p| p.name == "w") { " * w[i]" } else { "" },
            ),
            RowBody::BlockPool { dim, rot, layers, raw_width, gate_offset, eps } => {
                let state = if Self::has(&k.params, "slot") { "slot" } else { "layer" };
                let bias = if Self::has(&k.params, "bias") { " + bias[(size_t)j * stride + col]" } else { "" };
                let latent = if Self::has(&k.params, "latent") { "    for (int d = threadIdx.x; d < DIM; d += blockDim.x) latent[(size_t)row * DIM + d] = pooled[d];\n" } else { "" };
                format!(
                    "    constexpr int DIM = {dim};
    constexpr int ROT = {rot};
    constexpr int RAW = {raw_width};
    __shared__ float pooled[DIM];
    __shared__ float part[32];
    const int row = blockIdx.y;
    const int p = pos[row * pos_step] + row * row_step;
    if (ratio <= 0 || (p + 1) % ratio != 0) return;
    const int e = p / ratio;
    const int* table = seq_table(block_table, slots, row, pages);
    const int coff = overlap ? 2 : 1;
    const int stride = coff * DIM;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < DIM; d += blockDim.x) {{
        float top = -3.0e30f;
        for (int k = 0; k < coff * ratio; k++) {{
            const bool previous = overlap && k < ratio;
            if (previous && e == 0) continue;
            const int s = previous ? (e - 1) * ratio + k : e * ratio + (k - (overlap ? ratio : 0));
            const int col = (overlap && !previous ? DIM : 0) + d;
            const int j = previous ? k : k - (overlap ? ratio : 0);
            const bf16_t* rr = raw + (((size_t)table[s / PAGE] * {layers} + {state}) * PAGE + s % PAGE) * RAW * KV_PLANES;
            float g = attn_float(rr[{gate_offset} + col]) + (KV_PLANES == 2 ? attn_float(rr[RAW + {gate_offset} + col]) : 0.0f){bias};
            top = fmaxf(top, g);
        }}
        float denom = 0.0f;
        float acc = 0.0f;
        for (int k = 0; k < coff * ratio; k++) {{
            const bool previous = overlap && k < ratio;
            if (previous && e == 0) continue;
            const int s = previous ? (e - 1) * ratio + k : e * ratio + (k - (overlap ? ratio : 0));
            const int col = (overlap && !previous ? DIM : 0) + d;
            const int j = previous ? k : k - (overlap ? ratio : 0);
            const bf16_t* rr = raw + (((size_t)table[s / PAGE] * {layers} + {state}) * PAGE + s % PAGE) * RAW * KV_PLANES;
            float g = attn_float(rr[{gate_offset} + col]) + (KV_PLANES == 2 ? attn_float(rr[RAW + {gate_offset} + col]) : 0.0f){bias};
            float w = expf(g - top);
            float v = attn_float(rr[col]) + (KV_PLANES == 2 ? attn_float(rr[RAW + col]) : 0.0f);
            denom += w;
            acc += w * v;
        }}
        float v = acc / denom;
        pooled[d] = v;
        ss += v * v;
    }}
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < ((int)blockDim.x + 31) / 32; w++) total += part[w];
    const float inv = rsqrtf(total / (float)DIM + {eps}f);
    for (int d = threadIdx.x; d < DIM; d += blockDim.x) pooled[d] = norm[d] * (pooled[d] * inv);
    __syncthreads();
{latent}    bf16_t* out = dst + (((size_t)table[p / PAGE] * {layers} + {state}) * PAGE + p % PAGE) * DIM * KV_PLANES;
    for (int d = threadIdx.x; d < DIM - ROT; d += blockDim.x) {{
        unsigned hi, lo;
        attn_split(pooled[d], hi, lo);
        out[d] = (bf16_t)hi;
        if (KV_PLANES == 2) out[DIM + d] = (bf16_t)lo;
    }}
    for (int i = threadIdx.x; i < ROT / 2; i += blockDim.x) {{
        float angle = (float)(e * ratio) * rope_inv_freq(i, layer);
        float c = cosf(angle) * ROPE_MSCALE;
        float s = sinf(angle) * ROPE_MSCALE;
        float a = pooled[DIM - ROT + 2 * i];
        float b = pooled[DIM - ROT + 2 * i + 1];
        float ra = a * c - b * s;
        float rb = b * c + a * s;
        unsigned hi, lo;
        attn_split(ra, hi, lo);
        out[DIM - ROT + 2 * i] = (bf16_t)hi;
        if (KV_PLANES == 2) out[DIM + DIM - ROT + 2 * i] = (bf16_t)lo;
        attn_split(rb, hi, lo);
        out[DIM - ROT + 2 * i + 1] = (bf16_t)hi;
        if (KV_PLANES == 2) out[DIM + DIM - ROT + 2 * i + 1] = (bf16_t)lo;
    }}
",
                    eps = crate::lit(*eps),
                )
            }
            RowBody::HyperPre { streams, hidden, iters, norm_eps, eps } => {
                format!(
                    "{dot}    for (int m = threadIdx.x; m < M; m += blockDim.x) raw[m] *= inv;
    __shared__ float coef[M];
    __syncthreads();
    if (warp == 0) {{",
                    dot = hyper_split_dot(*streams, *hidden, "(2 + N) * N", *norm_eps),
                ) + &format!(
                    "
        if (lane < N) {{
            const int k = lane;
            coef[k] = 1.0f / (1.0f + expf(-(raw[k] * scale[0] + base[k]))) + {eps}f;
            coef[N + k] = 2.0f / (1.0f + expf(-(raw[N + k] * scale[1] + base[N + k])));
        }}
        float* c = coef + 2 * N;
        if (lane < N) {{
            const int i = lane;
            float top = -3.0e30f;
            for (int j = 0; j < N; j++) {{
                c[i * N + j] = raw[2 * N + i * N + j] * scale[2] + base[2 * N + i * N + j];
                top = fmaxf(top, c[i * N + j]);
            }}
            float sum = 0.0f;
            for (int j = 0; j < N; j++) {{
                c[i * N + j] = expf(c[i * N + j] - top);
                sum += c[i * N + j];
            }}
            for (int j = 0; j < N; j++) c[i * N + j] = c[i * N + j] / sum + {eps}f;
        }}
        __syncwarp();
        for (int it = 0; it < {iters}; it++) {{
            if (it > 0) {{
                if (lane < N) {{
                    const int i = lane;
                    float sum = {eps}f;
                    for (int j = 0; j < N; j++) sum += c[i * N + j];
                    for (int j = 0; j < N; j++) c[i * N + j] /= sum;
                }}
                __syncwarp();
            }}
            if (lane < N) {{
                const int j = lane;
                float sum = {eps}f;
                for (int i = 0; i < N; i++) sum += c[i * N + j];
                for (int i = 0; i < N; i++) c[i * N + j] /= sum;
            }}
            __syncwarp();
        }}
    }}
    __syncthreads();
{swap}    for (int k = threadIdx.x; k < M; k += blockDim.x) mix[(size_t)row * M + k] = coef[k];
{collapse}",
                    collapse = hyper_collapse(),
                    eps = crate::lit(*eps),
                    swap = if Self::has(&k.params, "carry") {
                        "    if (threadIdx.x < N) {\n        const float held = carry[(size_t)row * N + threadIdx.x];\n        carry[(size_t)row * N + threadIdx.x] = coef[threadIdx.x];\n        coef[threadIdx.x] = held;\n    }\n    __syncthreads();\n"
                    } else {
                        ""
                    },
                )
            }
            RowBody::HyperHead { streams, hidden, norm_eps, eps } => format!(
                "{dot}    if (threadIdx.x < N) coef[threadIdx.x] = 1.0f / (1.0f + expf(-(raw[threadIdx.x] * inv * scale[0] + base[threadIdx.x]))) + {eps}f;
    __syncthreads();
{collapse}",
                collapse = hyper_collapse(),
                dot = hyper_split_dot(*streams, *hidden, "N", *norm_eps) + "    __shared__ float coef[N];\n",
                eps = crate::lit(*eps),
            ),
            RowBody::HyperPost { streams, hidden } => format!(
                "    constexpr int N = {streams};
    constexpr int H = {hidden};
    constexpr int M = (2 + N) * N;
    const int row = blockIdx.y;
    const float* c = mix + (size_t)row * M;
    const float* xv = x + (size_t)row * H;
    float* s = streams + (size_t)row * N * H;
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < H; d += gridDim.x * blockDim.x) {{
        float in[N];
        float collapsed = 0.0f;
        for (int k = 0; k < N; k++) {{
            in[k] = s[k * H + d];
            collapsed += c[k] * in[k];
        }}
        const float y = xv[d] - collapsed;
        for (int o = 0; o < N; o++) {{
            float acc = c[N + o] * y;
            for (int i = 0; i < N; i++) acc += c[2 * N + i * N + o] * in[i];
            s[o * H + d] = acc;
        }}
    }}
"
            ),
            RowBody::HyperExpand { streams, hidden } => format!(
                "    constexpr int N = {streams};
    constexpr int H = {hidden};
    const int row = blockIdx.y;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {{
        const float v = x[(size_t)row * H + d];
        for (int k = 0; k < N; k++) streams[((size_t)row * N + k) * H + d] = v;
    }}
{reset}",
                reset = if Self::has(&k.params, "carry") { "    for (int k = threadIdx.x; k < N; k += blockDim.x) carry[(size_t)row * N + k] = k == 0 ? 1.0f : 0.0f;\n" } else { "" },
            ),
            RowBody::HyperMean { streams, hidden } => format!(
                "    constexpr int N = {streams};
    constexpr int H = {hidden};
    const int row = blockIdx.y;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {{
        float acc = 0.0f;
        for (int k = 0; k < N; k++) acc += {term};
        x[(size_t)row * H + d] = {total};
    }}
",
                term = if Self::has(&k.params, "carry") { "carry[(size_t)row * N + k] * streams[((size_t)row * N + k) * H + d]" } else { "streams[((size_t)row * N + k) * H + d]" },
                total = if Self::has(&k.params, "carry") { "acc" } else { "acc / N" },
            ),
            RowBody::HyperTap { streams, hidden, window, taps } => format!(
                "    constexpr int N = {streams};
    constexpr int H = {hidden};
    constexpr int WINDOW = {window};
    constexpr int TAPS = {taps};
    const int row = blockIdx.y;
    if (layer < 0) return;
    if (row_step != 0 && row + WINDOW < (int)gridDim.y) return;
    const int p = pos[row * pos_step] + row * row_step;
    const int slot = slots[row] + slot_base;
    float* out = tap + (((size_t)slot * WINDOW + p % WINDOW) * TAPS + layer) * H;
    const float* in = streams + (size_t)row * N * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {{
        float acc = 0.0f;
        for (int k = 0; k < N; k++) acc += in[k * H + d];
        out[d] = acc / N;
    }}
"
            ),
            RowBody::BlockGather { hidden, ring, taps } => format!(
                "    constexpr int H = {hidden};
    constexpr int RING = {ring};
    constexpr int TAPS = {taps};
    const int row = blockIdx.y;
    const int p = pos[row];
    const int pc = p < 0 ? 0 : p;
    for (int t = 0; t < TAPS; t++) {{
        const float* in = tap + (((size_t)slots[row] * RING + pc % RING) * TAPS + t) * H;
        for (int d = threadIdx.x; d < H; d += blockDim.x) joined[((size_t)row * TAPS + t) * H + d] = in[d];
    }}
"
            ),
            RowBody::MarkovBias { vocab, rank } => format!(
                "    constexpr int VOCAB = {vocab};
    constexpr int RANK = {rank};
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < VOCAB; v += gridDim.x * blockDim.x) {{
        const float* hv = head + (size_t)v * RANK;
        for (int row = 0; row < rows; row++) {{
            const float* e = embed + (size_t)prev[row] * RANK;
            float acc = 0.0f;
            for (int r = 0; r < RANK; r++) acc += hv[r] * e[r];
            biased[(size_t)row * VOCAB + v] = logits[(size_t)row * stride * VOCAB + v] + acc;
        }}
    }}
"
            ),
            RowBody::ConfidenceHead { hidden, rank } => format!(
                "    constexpr int H = {hidden};
    constexpr int RANK = {rank};
    __shared__ float scratch[32];
    const int row = blockIdx.y;
    const float* e = embed + (size_t)prev[row] * RANK;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) acc += x[(size_t)row * stride * H + i] * proj[i];
    for (int i = threadIdx.x; i < RANK; i += blockDim.x) acc += e[i] * proj[H + i];
    const float total = kir_block_sum(acc, scratch);
    if (threadIdx.x == 0) conf[row] = total;
"
            ),
            RowBody::PoolTopk { heads, dim, pool, pick, max_pools, q_row, q_offset, w_row, w_offset, out_row, layers, tail } => format!(
                "    constexpr int HEADS = {heads};
    constexpr int DIM = {dim};
    constexpr int POOL = {pool};
    constexpr int PICK = {pick};
    constexpr int MAX_POOLS = {max_pools};
    constexpr bool TAIL = {tail};
    __shared__ float score[MAX_POOLS];
    __shared__ float best_v[32];
    __shared__ int best_i[32];
    const int row = blockIdx.y;
    const int seen = pos[row * pos_step] + row * row_step + 1;
    const int pools = min(seen / POOL, MAX_POOLS);
    const float* qr = q + (size_t)row * {q_row} + {q_offset};
    const float* wr = w + (size_t)row * {w_row} + {w_offset};
    const int* table = seq_table(block_table, slots, row, pages);
    for (int t = threadIdx.x; t < MAX_POOLS; t += blockDim.x) {{
        float s = -3.0e30f;
        if (t < pools) {{
            float acc[HEADS];
            for (int h = 0; h < HEADS; h++) acc[h] = 0.0f;
            for (int j = 0; j < DIM; j++) {{
                float g[POOL];
                float v[POOL];
                float top = -3.0e30f;
                for (int k = 0; k < POOL; k++) {{
                    const int tp = t * POOL + k;
                    const bf16_t* kr = keys + (((size_t)table[tp / PAGE] * {layers} + layer) * PAGE + tp % PAGE) * 2 * DIM * KV_PLANES;
                    v[k] = attn_float(kr[j]) + (KV_PLANES == 2 ? attn_float(kr[2 * DIM + j]) : 0.0f);
                    g[k] = attn_float(kr[DIM + j]) + (KV_PLANES == 2 ? attn_float(kr[3 * DIM + j]) : 0.0f) + ape[k * DIM + j];
                    top = fmaxf(top, g[k]);
                }}
                float den = 0.0f;
                float pk = 0.0f;
                for (int k = 0; k < POOL; k++) {{
                    const float e = expf(g[k] - top);
                    den += e;
                    pk += e * v[k];
                }}
                pk /= den;
                for (int h = 0; h < HEADS; h++) acc[h] += qr[h * DIM + j] * pk;
            }}
            s = 0.0f;
            for (int h = 0; h < HEADS; h++) s += wr[h] * w_scale * fmaxf(acc[h] * scale, 0.0f);
        }}
        score[t] = s;
    }}
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    int* out = idx + (size_t)row * {out_row};
    const int live_picks = min(PICK, pools);
    for (int r = 0; r < live_picks; r++) {{
        float bv = -3.0e30f;
        int bi = MAX_POOLS;
        for (int t = threadIdx.x; t < pools; t += blockDim.x) {{
            if (score[t] > bv) {{ bv = score[t]; bi = t; }}
        }}
        for (int o = 16; o > 0; o >>= 1) {{
            float ov = __shfl_xor_sync(0xffffffff, bv, o);
            int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
        }}
        if (lane == 0) {{ best_v[warp] = bv; best_i[warp] = bi; }}
        __syncthreads();
        if (threadIdx.x == 0) {{
            float v = best_v[0];
            int at = best_i[0];
            for (int i = 1; i < warps; i++) {{
                if (best_v[i] > v || (best_v[i] == v && best_i[i] < at)) {{ v = best_v[i]; at = best_i[i]; }}
            }}
            const bool live = at < MAX_POOLS;
            for (int k = 0; k < POOL; k++) out[r * POOL + k] = live ? at * POOL + k : -1;
            if (live) score[at] = -3.0e30f;
        }}
        __syncthreads();
    }}
    for (int k = live_picks * POOL + threadIdx.x; k < PICK * POOL; k += blockDim.x) out[k] = -1;
    for (int k = threadIdx.x; k < {out_row} - PICK * POOL; k += blockDim.x) {{
        const int tok = pools * POOL + k;
        out[PICK * POOL + k] = TAIL && k < POOL - 1 && tok < seen ? tok : -1;
    }}
"
            ),
            RowBody::GroupPool { dim, rot, layers, ratio, eps, unit } => format!(
                "    constexpr int DIM = {dim};
    constexpr int ROT = {rot};
    constexpr int RATIO = {ratio};
    __shared__ float pooled[DIM];
    __shared__ float part[32];
    const int row = blockIdx.y;
    const int p = pos[row * pos_step] + row * row_step;
    if ((p + 1) % RATIO != 0) return;
    const int start = p + 1 - RATIO;
    const int* table = seq_table(block_table, slots, row, pages);
    float ss = 0.0f;
    for (int d = threadIdx.x; d < DIM; d += blockDim.x) {{
        float acc = 0.0f;
        for (int k = 0; k < RATIO; k++) {{
            const int s = start + k;
            const bf16_t* rr = raw + (((size_t)table[s / PAGE] * {layers} + layer) * PAGE + s % PAGE) * DIM * KV_PLANES;
            acc += attn_float(rr[d]) + (KV_PLANES == 2 ? attn_float(rr[DIM + d]) : 0.0f);
        }}
        float v = acc / (float)RATIO;
        pooled[d] = v;
        ss += v * v;
    }}
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < ((int)blockDim.x + 31) / 32; w++) total += part[w];
    const float inv = rsqrtf(total / (float)DIM + {eps}f);
    for (int d = threadIdx.x; d < DIM; d += blockDim.x) pooled[d] = {weight} * (pooled[d] * inv);
    __syncthreads();
    bf16_t* out = dst + (((size_t)table[p / PAGE] * {layers} + layer) * PAGE + p % PAGE) * DIM * KV_PLANES;
    for (int d = ROT + threadIdx.x; d < DIM; d += blockDim.x) {{
        unsigned hi, lo;
        attn_split(pooled[d], hi, lo);
        out[d] = (bf16_t)hi;
        if (KV_PLANES == 2) out[DIM + d] = (bf16_t)lo;
    }}
    for (int i = threadIdx.x; i < ROT / 2; i += blockDim.x) {{
        float angle = (float)start * rope_inv_freq(i, layer);
        float c = cosf(angle) * ROPE_MSCALE;
        float s = sinf(angle) * ROPE_MSCALE;
        float a = pooled[i];
        float b = pooled[i + ROT / 2];
        unsigned hi, lo;
        attn_split(a * c - b * s, hi, lo);
        out[i] = (bf16_t)hi;
        if (KV_PLANES == 2) out[DIM + i] = (bf16_t)lo;
        attn_split(b * c + a * s, hi, lo);
        out[i + ROT / 2] = (bf16_t)hi;
        if (KV_PLANES == 2) out[DIM + i + ROT / 2] = (bf16_t)lo;
    }}
",
                eps = crate::lit(*eps),
                weight = if *unit { "(1.0f + norm[d])" } else { "norm[d]" },
            ),
            RowBody::GroupTopk { heads, dim, rot, topk, ratio, max_groups, q_row, q_offset, layers, eps, unit } => format!(
                "    constexpr int HEADS = {heads};
    constexpr int DIM = {dim};
    constexpr int ROT = {rot};
    constexpr int TOPK = {topk};
    constexpr int RATIO = {ratio};
    constexpr int MAX_GROUPS = {max_groups};
    constexpr int OUT = TOPK * RATIO + RATIO - 1;
    __shared__ float qs[HEADS * DIM];
{score_decl}    __shared__ float best_v[32];
    __shared__ int best_i[32];
    const int row = blockIdx.y;
{score_row}
    const int p = pos[row * pos_step] + row * row_step;
    const int n = min((p + 1) / RATIO, MAX_GROUPS);
    const int cnt = min(TOPK, n);
    const float* qr = q + (size_t)row * {q_row} + {q_offset};
    const int* table = seq_table(block_table, slots, row, pages);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    for (int h = warp; h < HEADS; h += warps) {{
        float ss = 0.0f;
        for (int d = lane; d < DIM; d += 32) ss += qr[h * DIM + d] * qr[h * DIM + d];
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        const float inv = rsqrtf(ss / (float)DIM + {eps}f);
        for (int d = lane; d < DIM; d += 32) qs[h * DIM + d] = {weight} * (qr[h * DIM + d] * inv);
        __syncwarp();
        for (int j = lane; j < ROT / 2; j += 32) {{
            float angle = (float)p * rope_inv_freq(j, layer);
            float c = cosf(angle) * ROPE_MSCALE;
            float s = sinf(angle) * ROPE_MSCALE;
            float a = qs[h * DIM + j];
            float b = qs[h * DIM + j + ROT / 2];
            qs[h * DIM + j] = a * c - b * s;
            qs[h * DIM + j + ROT / 2] = b * c + a * s;
        }}
    }}
    __syncthreads();
    for (int g = threadIdx.x; g < n; g += blockDim.x) {{
        const int tp = g * RATIO + RATIO - 1;
        const bf16_t* kr = keys + (((size_t)table[tp / PAGE] * {layers} + layer) * PAGE + tp % PAGE) * DIM * KV_PLANES;
        float s = 0.0f;
        for (int h = 0; h < HEADS; h++) {{
            float d = 0.0f;
            for (int j = 0; j < DIM; j++) d += qs[h * DIM + j] * (attn_float(kr[j]) + (KV_PLANES == 2 ? attn_float(kr[DIM + j]) : 0.0f));
            s += fmaxf(d, 0.0f);
        }}
        score[g] = s * scale;
    }}
    __syncthreads();
    for (int r = 0; r < cnt; r++) {{
        float bv = -3.0e30f;
        int bi = MAX_GROUPS;
        for (int g = threadIdx.x; g < n; g += blockDim.x) {{
            if (score[g] > bv) {{ bv = score[g]; bi = g; }}
        }}
        for (int o = 16; o > 0; o >>= 1) {{
            float ov = __shfl_xor_sync(0xffffffff, bv, o);
            int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
        }}
        if (lane == 0) {{ best_v[warp] = bv; best_i[warp] = bi; }}
        __syncthreads();
        if (threadIdx.x == 0) {{
            float v = best_v[0];
            int at = best_i[0];
            for (int i = 1; i < warps; i++) {{
                if (best_v[i] > v || (best_v[i] == v && best_i[i] < at)) {{ v = best_v[i]; at = best_i[i]; }}
            }}
            for (int k = 0; k < RATIO; k++) idx[(size_t)row * OUT + r * RATIO + k] = at * RATIO + k;
            score[at] = -3.0e30f;
        }}
        __syncthreads();
    }}
    for (int j = cnt * RATIO + threadIdx.x; j < OUT; j += blockDim.x) {{
        const int t = n * RATIO + (j - cnt * RATIO);
        idx[(size_t)row * OUT + j] = t <= p ? t : -1;
    }}
",
                eps = crate::lit(*eps),
                weight = if *unit { "(1.0f + norm[d])" } else { "norm[d]" },
                score_decl = if Self::shared_scores(&k.target, *heads, *dim, *max_groups) { "    __shared__ float score[MAX_GROUPS];\n" } else { "" },
                score_row = if Self::shared_scores(&k.target, *heads, *dim, *max_groups) { "" } else { "    float* score = scores + (size_t)row * MAX_GROUPS;\n" },
            ),
            RowBody::HeadMatvec { w_share, x_row, x_head, x_offset, inner, w_head, w_inner, w_out, w_offset, out, y_row, y_head, y_offset, accumulate } => {
                let group_at = if *w_share == 1 { "h".to_string() } else { format!("(h / {w_share})") };
                let store = if Self::planes(&k.params) {
                    format!(
                        "        unsigned hi, lo;
        split_hi_lo(acc, hi, lo);
        size_t at = (size_t)row * {y_row} + (size_t)h * {y_head} + {y_offset} + o;
        out_hi[at] = (bf16_t)hi;
        out_lo[at] = (bf16_t)lo;
"
                    )
                } else {
                    format!("        y[(size_t)row * {y_row} + (size_t)h * {y_head} + {y_offset} + o] {} acc;\n", if *accumulate { "+=" } else { "=" })
                };
                if *w_inner == 1 {
                    let body = store.replace('\n', "\n    ");
                    let (group, block) = (crate::gemm::MXFP8_GROUP as u32, crate::gemm::MXFP8_BLOCK as u32);
                    let scales = block / group;
                    let bytes = block + scales;
                    let (ty, base, step, value) = if Self::blocks(&k.params) {
                        (
                            "unsigned char",
                            format!("(size_t){group_at} * {} + {}", w_head / block * bytes, w_offset / block * bytes),
                            w_out / block * bytes,
                            format!("(kir_e4m3(wo[i / {block} * {bytes} + {scales} + i % {block}]) * kir_e8m0(wo[i / {block} * {bytes} + i % {block} / {group}]))"),
                        )
                    } else {
                        ("float", format!("(size_t){group_at} * {w_head} + {w_offset}"), *w_out, "wo[i]".to_string())
                    };
                    return Ok(format!(
                        "{head}    constexpr int ROWS = {MATVEC_ROWS};
    const int h = blockIdx.x;
    const int first = blockIdx.y;
    if (first % ROWS) return;
    const int rows = gridDim.y - first < ROWS ? gridDim.y - first : ROWS;
    const int lane = threadIdx.x & 31;
    const float* xv = x + (size_t)first * {x_row} + (size_t)h * {x_head} + {x_offset};
    const {ty}* wv = w + {base};
    for (int o = blockIdx.z * (blockDim.x >> 5) + (threadIdx.x >> 5); o < {out}; o += gridDim.z * (blockDim.x >> 5)) {{
        const {ty}* wo = wv + (size_t)o * {step};
        float sums[ROWS] = {{}};
        if (rows == 1) {{
            for (int i = lane; i < {inner}; i += 32) sums[0] += xv[i] * {value};
        }} else {{
            for (int i = lane; i < {inner}; i += 32) {{
                const float wi = {value};
#pragma unroll
                for (int r = 0; r < ROWS; r++) {{
                    if (r < rows) sums[r] += xv[(size_t)r * {x_row} + i] * wi;
                }}
            }}
        }}
#pragma unroll
        for (int r = 0; r < ROWS; r++) {{
            if (r >= rows) break;
            const int row = first + r;
            float acc = sums[r];
            for (int s = 16; s > 0; s >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, s);
            if (lane == 0) {{
    {body}}}
        }}
    }}
}}

"
                    ));
                }
                format!(
                    "    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const float* xv = x + (size_t)row * {x_row} + (size_t)h * {x_head} + {x_offset};
    const float* wv = w + (size_t){group_at} * {w_head} + {w_offset};
    for (int o = threadIdx.x; o < {out}; o += blockDim.x) {{
        float acc = 0.0f;
        for (int i = 0; i < {inner}; i++) acc += xv[i] * wv[(size_t)i * {w_inner} + (size_t)o * {w_out}];
{store}    }}
"
                )
            }
            RowBody::BlockRes { hidden, blocks, eps, mode } => match mode {
                ResMode::Mix => format!(
                    "    constexpr int H = {hidden};
    constexpr int BLOCKS = {blocks};
    __shared__ float scratch[32];
    __shared__ float score[BLOCKS + 1];
    const int row = blockIdx.y;
    const float* st = stack + (size_t)row * BLOCKS * H;
    const float* pf = prefix + (size_t)row * H;
    for (int j = 0; j <= count; j++) {{
        const float* v = j < count ? st + (size_t)j * H : pf;
        float ss = 0.0f, dot = 0.0f;
        for (int i = threadIdx.x; i < H; i += blockDim.x) {{
            ss += v[i] * v[i];
            dot += v[i] * w[i];
        }}
        const float total = kir_block_sum(ss, scratch);
        const float d = kir_block_sum(dot, scratch);
        if (threadIdx.x == 0) score[j] = d * rsqrtf(total / H + {eps}f);
    }}
    __syncthreads();
    float m = score[0];
    for (int j = 1; j <= count; j++) m = fmaxf(m, score[j]);
    float z = 0.0f;
    for (int j = 0; j <= count; j++) z += expf(score[j] - m);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {{
        float acc = 0.0f;
        for (int j = 0; j <= count; j++) acc += expf(score[j] - m) / z * (j < count ? st[(size_t)j * H + i] : pf[i]);
        y[(size_t)row * H + i] = acc;
    }}
",
                    eps = crate::lit(*eps),
                ),
                ResMode::Push => format!(
                    "    const int row = blockIdx.y;
    for (int i = threadIdx.x; i < {hidden}; i += blockDim.x) stack[((size_t)row * {blocks} + slot) * {hidden} + i] = prefix[(size_t)row * {hidden} + i];
"
                ),
                ResMode::Add => {
                    format!("    const int row = blockIdx.y;\n    for (int i = threadIdx.x; i < {hidden}; i += blockDim.x) prefix[(size_t)row * {hidden} + i] += x[(size_t)row * {hidden} + i];\n")
                }
                ResMode::Set => {
                    format!("    const int row = blockIdx.y;\n    for (int i = threadIdx.x; i < {hidden}; i += blockDim.x) prefix[(size_t)row * {hidden} + i] = x[(size_t)row * {hidden} + i];\n")
                }
                ResMode::Out => format!(
                    "    const int row = blockIdx.y;\n    for (int i = threadIdx.x; i < {hidden}; i += blockDim.x) {{\n        const size_t at = (size_t)row * {hidden} + i;\n        prefix[at] += x[at];\n        x[at] = prefix[at];\n    }}\n"
                ),
            },
        };
        Ok(format!("{head}{body}}}\n\n"))
    }
}
