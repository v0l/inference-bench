use crate::{Feature, Language, Target};
use std::fmt::{self, Write as _};

pub const Q8_GROUP: usize = 32;
pub const MXFP8_GROUP: usize = 32;
pub const MXFP8_BLOCK: usize = 128;
pub const FP8_BLOCK: usize = 128;
pub const FP4_GROUP: usize = 16;
pub const FP4_STAGES: usize = 3;
pub const F4W_BK: usize = 64;
pub const F4W_ROW: usize = 48;
pub const F4A_ROW: usize = 72;
pub const F4A_STAGES: usize = 4;
pub const F4A_SKINNY_STAGES: usize = 3;
pub const F4A_TMA_ROW: usize = 80;
pub const F4A_TMA_MAX_STAGES: usize = 8;
pub const F4A_PRODUCER_THREADS: u32 = 128;
pub const F4A_PRODUCER_REGS: u32 = 40;
pub const F4A_BK: usize = 128;
pub const F4A_TMA_ALIGN: u32 = 1024;
pub const F4A_TMA_MAX_BOX: usize = 256;
pub const F4A_TMA_SCALE_BOX: usize = 32;
const F4A_TMA_K_STEP: usize = 256;
const F4A_BIG_FILL: (usize, usize) = (4, 5);
pub const FP8_ACT_STAGES: usize = 2;
pub const BATCH_KC: usize = 128;
pub const BATCH_VARIANTS: [usize; 4] = [8, 16, 32, 64];
pub const SWAP_VARIANTS: [usize; 4] = [8, 16, 24, 32];
pub const SWAP_MAX_TOKENS: usize = 32;
const SWAP_WARPS: usize = 4;
const SWAP_DEPTH: usize = 2;
const SWAP_WIDE_TILES: usize = 4;
const SWAP_MIN_CHUNKS: usize = 4;
pub const BATCH_MAX_TOKENS: usize = 64;
pub const BATCH_REDUCE_BLOCK: usize = 256;
pub const BATCH_LINEARS: [&str; 6] = ["qkv", "o", "gate_up", "down", "lin_in", "lin_out"];
const FP4_ACT_LINEARS: [&str; 2] = ["gate_up", "down"];
pub const SKINNY_WIDE_MIN_ROWS: usize = 16384;
pub const ROWS_MAX_TOKENS: usize = 32;
pub const TUNE_BUCKETS: [usize; 11] = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96];
pub const FP8_HUGE_MIN_TOKENS: usize = 256;
pub const GGB_MIN_TOKENS: usize = 32;
pub const GGML_VARIANTS: [usize; 3] = [8, 16, 32];
pub const GGML_GEMV_THREADS: u32 = 256;
pub const GGML_GEMV_ROWS: usize = 2;

pub fn ggml_gemv_rows(_n: usize) -> usize {
    GGML_GEMV_ROWS
}
pub const GGML_GEMV_MAX_K: usize = 8192;
const GGML_SUPER_BLOCK: usize = 256;
const GGML_WARPS: usize = 4;
const GGML_MIN_CHUNKS: usize = 2;
const GGML_BLOCKS_PER_SM: usize = 2;
pub const GGB_LINEARS: [&str; 4] = ["qkv", "o", "gate_up", "down"];
pub const FP4_GEMV_THREADS: u32 = 512;
pub const FP4_CHUNK: usize = 32;
pub const FP4_DOWN_TEAM_MAX: usize = 576;
const FP4_DOWN_BLOCK: usize = 512;
const FP4_DOWN_MAX_STEPS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp4Down {
    pub team: usize,
    pub teams: usize,
    pub steps: usize,
    pub blocks_per_sm: usize,
}

impl Fp4Down {
    pub fn new(t: &Target, n: usize, k: usize) -> Fp4Down {
        let d = Fp4Down::shape(k);
        let grid = n.div_ceil(d.teams).min(t.sm_count.max(1) as usize * d.blocks_per_sm);
        Fp4Down { steps: n.div_ceil(grid * d.teams).clamp(1, FP4_DOWN_MAX_STEPS), ..d }
    }

    pub fn shape(k: usize) -> Fp4Down {
        let chunks = (k / FP4_CHUNK).max(1);
        let per_thread = chunks.div_ceil(FP4_DOWN_TEAM_MAX);
        let team = chunks.div_ceil(per_thread).next_multiple_of(32);
        let teams = (FP4_DOWN_BLOCK / team).max(1);
        let blocks_per_sm = if per_thread == 1 { 2 } else { 1 };
        Fp4Down { team, teams, steps: 1, blocks_per_sm }
    }

    pub fn threads(&self) -> u32 {
        (self.team * self.teams) as u32
    }
}
pub const DEQUANT_TILE: u32 = 16;
pub const SIMDGROUP_K_STEP: usize = 32;
pub const SIMDGROUP_SPLIT: usize = 2;
const SIMDGROUP_TILES: [(usize, usize); 2] = [(64, 64), (64, 32)];

pub fn simdgroup_smem(tile: Tile, half: bool) -> u32 {
    let elem = if half { 2 } else { 4 };
    ((tile.bm + tile.bn) * SIMDGROUP_K_STEP * elem).max(tile.bm * tile.bn * 4) as u32
}

pub fn simdgroup_tile(t: &Target) -> (Tile, bool) {
    let fits = |&tile: &Tile| simdgroup_smem(tile, true) <= t.smem_limit;
    let tile = SIMDGROUP_TILES.iter().map(|&(bm, bn)| Tile { bm, bn, wm: SIMDGROUP_SPLIT, wn: SIMDGROUP_SPLIT }).find(fits);
    (tile.unwrap_or(Tile { bm: 32, bn: 32, wm: SIMDGROUP_SPLIT, wn: SIMDGROUP_SPLIT }), true)
}
const MAX_BLOCKS_PER_SM: usize = 4;
const BIG_DEFAULT: Tile = Tile { bm: 128, bn: 128, wm: 2, wn: 4 };
const BF16_BIG: Tile = Tile { bm: 256, bn: 128, wm: 4, wn: 2 };
const BF16_BIG_MIN_N: usize = 8192;
const TINY_WN: usize = 2;
pub const BF16_FOLD_K: usize = 32;
pub const WIDE_BK: usize = 64;
pub const WIDE_STAGES: usize = 3;
const NARROW_WIDE_MIN_N: usize = 65536;
const BATCH_HEAD_AHEAD: usize = 2;
const BATCH_HEAD_AHEAD_TOKENS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WeightFormat {
    Bf16,
    Q8,
    Fp8,
    Mxfp8,
    Ggml,
    Fp4,
    Affine(crate::dequant::Affine),
}

impl WeightFormat {
    pub fn decoder(self) -> &'static str {
        match self {
            WeightFormat::Bf16 => "DecBf16",
            WeightFormat::Q8 => "DecQ8",
            WeightFormat::Fp8 => "DecFp8",
            WeightFormat::Mxfp8 => "DecMxfp8",
            WeightFormat::Ggml => "DecGgml",
            WeightFormat::Fp4 => "DecFp4",
            WeightFormat::Affine(_) => "DecAffine",
        }
    }

    pub fn decoder_text(self) -> String {
        match self {
            WeightFormat::Affine(a) => a.name(),
            other => other.decoder().to_string(),
        }
    }

    pub fn from_decoder(decoder: &str) -> Option<WeightFormat> {
        if let Some(a) = crate::dequant::Affine::from_name(decoder) {
            return Some(WeightFormat::Affine(a));
        }
        [WeightFormat::Bf16, WeightFormat::Q8, WeightFormat::Fp8, WeightFormat::Mxfp8, WeightFormat::Ggml, WeightFormat::Fp4].into_iter().find(|w| w.decoder() == decoder)
    }

    pub fn gemv_rows(self) -> usize {
        match self {
            WeightFormat::Ggml => 2,
            _ => 1,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            WeightFormat::Bf16 => "bf16",
            WeightFormat::Q8 => "q8",
            WeightFormat::Fp8 => "fp8",
            WeightFormat::Mxfp8 => "mxfp8",
            WeightFormat::Ggml => "ggml",
            WeightFormat::Fp4 => "nvfp4",
            WeightFormat::Affine(_) => "affine",
        }
    }

    pub fn bytes(self) -> bool {
        matches!(self, WeightFormat::Q8 | WeightFormat::Fp8 | WeightFormat::Mxfp8)
    }

    pub fn bytes_per_weight(self) -> f64 {
        match self {
            WeightFormat::Bf16 => 2.0,
            WeightFormat::Q8 => 1.0 + 4.0 / Q8_GROUP as f64,
            WeightFormat::Fp8 => 1.0 + 4.0 / FP8_BLOCK as f64,
            WeightFormat::Mxfp8 => 1.0 + 1.0 / MXFP8_GROUP as f64,
            WeightFormat::Fp4 => 0.5 + 1.0 / FP4_GROUP as f64,
            WeightFormat::Ggml => 0.5625,
            WeightFormat::Affine(a) => a.bytes_per_weight(),
        }
    }

    pub fn wrow(self, bk: usize) -> usize {
        match self {
            WeightFormat::Q8 | WeightFormat::Fp8 | WeightFormat::Mxfp8 => bk + 16,
            WeightFormat::Fp4 => F4W_ROW,
            WeightFormat::Bf16 | WeightFormat::Ggml | WeightFormat::Affine(_) => bk * 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Epilogue {
    Store,
    Residual,
    Act,
    Map,
}

impl Epilogue {
    pub fn cuda(self) -> &'static str {
        match self {
            Epilogue::Store => "EPI_STORE",
            Epilogue::Residual => "EPI_RESIDUAL",
            Epilogue::Act => "EPI_ACT",
            Epilogue::Map => "EPI_MAP",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GemmShape {
    pub n: usize,
    pub k: usize,
    pub epi: Epilogue,
    pub bias: bool,
    pub act: crate::Activation,
}

impl GemmShape {
    pub fn new(n: usize, k: usize, epi: Epilogue, bias: bool) -> GemmShape {
        GemmShape { n, k, epi, bias, act: crate::Activation::Silu }
    }

    pub fn with_act(self, act: crate::Activation) -> GemmShape {
        GemmShape { act, ..self }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tile {
    pub bm: usize,
    pub bn: usize,
    pub wm: usize,
    pub wn: usize,
}

impl Tile {
    pub const SMALL: Tile = Tile { bm: 64, bn: 64, wm: 2, wn: 2 };
    pub const FP4_BIG: Tile = Tile { bm: 128, bn: 256, wm: 4, wn: 4 };
    pub const FP4_TMA_BIG: Tile = Tile { bm: 256, bn: 128, wm: 4, wn: 2 };
    pub const FP4_TMA_SMALL: Tile = Tile { bm: 128, bn: 128, wm: 2, wn: 4 };
    pub const FP8_HUGE: Tile = Tile { bm: 128, bn: 128, wm: 2, wn: 4 };
    pub const NARROW: Tile = Tile { bm: 64, bn: 32, wm: 2, wn: 2 };
    pub const SKINNY: Tile = Tile { bm: 32, bn: 32, wm: 2, wn: 2 };
    pub const SKINNY_WIDE: Tile = Tile { bm: 32, bn: 64, wm: 2, wn: 2 };
    pub const TINY: Tile = Tile { bm: 16, bn: 16 * TINY_WN, wm: 1, wn: TINY_WN };
    pub const NARROW_WIDE: Tile = Tile { bm: 64, bn: 128, wm: 2, wn: 4 };

    pub fn from_array([bm, bn, wm, wn]: [usize; 4]) -> Tile {
        Tile { bm, bn, wm, wn }
    }

    pub fn threads(&self) -> u32 {
        (self.wm * self.wn * 32) as u32
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TileChoice {
    #[default]
    Auto,
    Small,
    Big,
    Narrow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Variant {
    Small,
    Big,
    Narrow,
    Tiny,
    Huge,
    Skinny,
    SkinnyWide,
    TmaBig,
    TmaMid,
}

impl Variant {
    pub const MMA: [Variant; 4] = [Variant::Small, Variant::Big, Variant::Narrow, Variant::Tiny];
    pub const FP4_ACT: [Variant; 5] = [Variant::Small, Variant::Big, Variant::Narrow, Variant::Skinny, Variant::SkinnyWide];
    pub const FP4_TMA: [Variant; 2] = [Variant::TmaBig, Variant::TmaMid];
    pub const FP8_ACT: [Variant; 4] = [Variant::Small, Variant::Big, Variant::Narrow, Variant::Huge];

    pub fn suffix(self) -> &'static str {
        match self {
            Variant::Small => "",
            Variant::Big => "_big",
            Variant::Narrow => "_narrow",
            Variant::Tiny => "_tiny",
            Variant::Huge => "_huge",
            Variant::Skinny => "_skinny",
            Variant::SkinnyWide => "_skinnywide",
            Variant::TmaBig => "_tma",
            Variant::TmaMid => "_tma_mid",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tuning {
    pub tile: TileChoice,
    pub big: Option<Tile>,
    pub fp4_big: Option<Tile>,
    pub fp8_huge: Option<Tile>,
    pub fp4_stages: Option<usize>,
    pub fp4_pipe: Option<Fp4Pipe>,
    pub wide_heads: bool,
}

impl Default for Tuning {
    fn default() -> Tuning {
        Tuning { tile: TileChoice::Auto, big: None, fp4_big: None, fp8_huge: None, fp4_stages: None, fp4_pipe: None, wide_heads: true }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fp4Pipe {
    CpAsync,
    Tma,
}

impl Fp4Pipe {
    pub fn fits(t: &Target, shape: &GemmShape, tile: Tile) -> bool {
        t.has(Feature::Tma)
            && tile.wm * tile.wn * 32 == 2 * F4A_PRODUCER_THREADS as usize
            && tile.bm <= F4A_TMA_MAX_BOX
            && tile.bn <= F4A_TMA_MAX_BOX
            && (tile.bm + tile.bn).is_multiple_of(64)
            && shape.k.is_multiple_of(F4A_TMA_K_STEP)
            && f4a_tma_stages(t, tile, None) >= 2
    }
}

pub fn f4a_tma_scale_slots(stages: usize) -> usize {
    crate::ir::pass::scale_slots(stages as u32, F4A_BK as i64, (F4A_TMA_SCALE_BOX * FP4_GROUP) as i64) as usize
}

pub fn f4a_tma_smem(tile: Tile, stages: usize) -> u32 {
    let data = (tile.bm + tile.bn) * F4A_BK / 2;
    let scales = (tile.bm + tile.bn) * F4A_TMA_SCALE_BOX;
    let bars = 2 * (stages + f4a_tma_scale_slots(stages)) * 8;
    (stages * data + f4a_tma_scale_slots(stages) * scales + bars) as u32 + F4A_TMA_ALIGN
}

pub fn f4a_tma_stages(t: &Target, tile: Tile, cap: Option<usize>) -> usize {
    use crate::ir::gemm as rule;
    let r = rule::fp4_act_rule("mainloop", tile.bn as u64, F4A_TMA_K_STEP as u64, tile, Fp4Pipe::Tma, cap, &rule::bare(tile.bn));
    let t = t.with_feature(Feature::Tma);
    rule::geometry(&r, &t).map(|g| if g.depth > 1 { g.depth as usize } else { (f4a_tma_smem(tile, 1) <= t.smem_limit) as usize }).unwrap_or(0)
}

pub fn f4a_mma_regs(t: &Target, threads: u32) -> u32 {
    let cap = t.max_regs / SETMAXNREG_STEP * SETMAXNREG_STEP;
    let launch = (t.regs_per_sm / threads / SETMAXNREG_STEP * SETMAXNREG_STEP).min(cap);
    let mma = threads - F4A_PRODUCER_THREADS;
    ((launch * threads - F4A_PRODUCER_REGS * F4A_PRODUCER_THREADS) / mma / SETMAXNREG_STEP * SETMAXNREG_STEP).min(cap)
}

const SETMAXNREG_STEP: u32 = 8;

impl Tuning {
    pub fn tile(&self, v: Variant) -> Tile {
        match v {
            Variant::Small => Tile::SMALL,
            Variant::Big => self.big.unwrap_or(BIG_DEFAULT),
            Variant::Narrow => Tile::NARROW,
            Variant::Tiny => Tile::TINY,
            Variant::Huge => self.fp8_huge.unwrap_or(Tile::FP8_HUGE),
            Variant::Skinny => Tile::SKINNY,
            Variant::SkinnyWide => Tile::SKINNY_WIDE,
            Variant::TmaBig => Tile::FP4_TMA_BIG,
            Variant::TmaMid => Tile::FP4_TMA_SMALL,
        }
    }

    pub fn mma_tile(&self, t: &Target, v: Variant, wf: WeightFormat, n: usize) -> Tile {
        match (v, wf) {
            (Variant::Big, WeightFormat::Bf16) if n >= BF16_BIG_MIN_N => self.big.unwrap_or(BF16_BIG),
            (Variant::Narrow, WeightFormat::Bf16) if self.wide_heads && t.language == Language::Cuda && n >= NARROW_WIDE_MIN_N => Tile::NARROW_WIDE,
            _ => self.tile(v),
        }
    }

    pub fn batch_ahead(&self, t: &Target, wf: WeightFormat, n: usize, tokens: usize) -> usize {
        let head = self.wide_heads && t.language == Language::Cuda && n >= NARROW_WIDE_MIN_N;
        if head && wf == WeightFormat::Fp4 && tokens <= BATCH_HEAD_AHEAD_TOKENS { BATCH_HEAD_AHEAD } else { 0 }
    }

    pub fn fp4_tile(&self, v: Variant) -> Tile {
        match v {
            Variant::Big => self.fp4_big.unwrap_or(Tile::FP4_BIG),
            _ => self.tile(v),
        }
    }

    pub fn fp4_tma(&self, t: &Target, shape: &GemmShape) -> bool {
        self.fp4_pipe != Some(Fp4Pipe::CpAsync) && Variant::FP4_TMA.iter().all(|&v| Fp4Pipe::fits(t, shape, self.tile(v)))
    }

    pub fn f4a_stages(&self, t: &Target, tile: Tile) -> usize {
        let shape = GemmShape::new(tile.bn, F4A_BK, Epilogue::Store, false);
        fp4_act_depth(t, shape, tile, Fp4Pipe::CpAsync, self.fp4_stages).expect("the fp4 act rule lowers every tile")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MmaShape {
    pub tile: Tile,
    pub bk: usize,
    pub stages: usize,
    pub split: bool,
    pub wf: WeightFormat,
}

impl MmaShape {
    pub fn new(t: &Target, tile: Tile, k: usize, wf: WeightFormat, split: bool) -> MmaShape {
        use crate::ir::gemm as rule;
        let r = rule::tile_rule("mainloop", t, 1, k as u64, wf, tile, split, false, &rule::bare(1)).expect("the tile rule lowers every tile");
        let g = rule::geometry(&r, t).expect("the tile passes run on every tile");
        MmaShape { tile, bk: g.bk as usize, stages: g.depth as usize, split, wf }
    }

    pub fn fold_k(&self) -> usize {
        if self.wf == WeightFormat::Bf16 && self.bk == WIDE_BK && self.tile.bm > Tile::TINY.bm && self.tile.bn > self.tile.bm { BF16_FOLD_K } else { self.bk }
    }

    pub fn smem_bytes(&self) -> u32 {
        use crate::ir::gemm as rule;
        let r = rule::tile_rule("mainloop", &Target::sm_80(), 1, self.bk as u64, self.wf, self.tile, self.split, false, &rule::bare(1)).expect("the tile rule lowers every tile");
        let r = rule::Rule { geo: rule::Geo::Tile { tile: self.tile, bk: self.bk as u64, token_major: false }, ..r };
        rule::stage_bytes(&r, &Target::sm_80()).expect("the tile passes run on every tile") as u32 * self.stages as u32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BatchShape {
    pub tokens: usize,
    pub warps: usize,
    pub stages: usize,
    pub mj: usize,
}

impl BatchShape {
    pub fn for_tokens(tokens: usize) -> BatchShape {
        let tokens = BATCH_VARIANTS.iter().copied().find(|&v| v >= tokens).unwrap_or(BATCH_MAX_TOKENS);
        match tokens {
            0..=16 => BatchShape { tokens, warps: 4, stages: 3, mj: 2 },
            17..=32 => BatchShape { tokens, warps: 8, stages: 3, mj: 1 },
            _ => BatchShape { tokens, warps: 8, stages: 2, mj: 1 },
        }
    }

    pub fn for_ggml(tokens: usize) -> BatchShape {
        let tokens = BATCH_VARIANTS.iter().copied().find(|&v| v >= tokens).unwrap_or(GGB_MIN_TOKENS).min(GGB_MIN_TOKENS);
        BatchShape { tokens, warps: GGML_WARPS, stages: 3, mj: 1 }
    }

    pub fn ggml_splits(&self, t: &Target, n: usize, k: usize) -> usize {
        let blocks = n.div_ceil(self.rows());
        let most = (k / BATCH_KC / GGML_MIN_CHUNKS).max(1);
        let want = t.sm_count as usize * GGML_BLOCKS_PER_SM;
        (1..=most).find(|&s| blocks * s >= want).unwrap_or(most)
    }

    pub fn rows(&self) -> usize {
        self.warps * self.mj * 16
    }

    pub fn threads(&self) -> u32 {
        (self.warps * 32) as u32
    }

    pub fn smem(&self) -> u32 {
        use crate::ir::gemm as rule;
        let r = rule::batch_rule("batch", 16, BATCH_KC as u64, WeightFormat::Fp8, *self, true, &rule::bare(16));
        rule::stage_bytes(&r, &Target::sm_80()).expect("the batch rule stages on every target") as u32 * self.stages as u32
    }

    pub fn blocks_per_sm(&self, t: &Target) -> usize {
        (t.smem_per_sm() as usize / (self.smem() as usize + t.smem_reserved_per_block() as usize)).clamp(1, MAX_BLOCKS_PER_SM)
    }

    pub fn splits(&self, t: &Target, n: usize, k: usize) -> usize {
        let blocks = n.div_ceil(self.rows());
        let most = (k / BATCH_KC / 4).max(1);
        let wave = self.blocks_per_sm(t) * t.sm_count as usize;
        let fill = |s: usize| (blocks * s) as f64 / ((blocks * s).div_ceil(wave) * wave) as f64;
        (1..=most).find(|&s| blocks * s >= wave && fill(s) >= 0.85).unwrap_or(most)
    }
}

pub fn batch_part_len(t: &Target, n: usize, k: usize) -> usize {
    let batch = BATCH_VARIANTS.iter().map(|&v| BatchShape::for_tokens(v)).map(|s| s.splits(t, n, k) * n * s.tokens);
    let swap = SWAP_VARIANTS.iter().map(|&v| SwapShape::for_tokens(v)).map(|s| s.splits(t, n, k) * n * s.tokens);
    batch.chain(swap).max().unwrap_or(0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SwapShape {
    pub tokens: usize,
    pub warps: usize,
    pub mj: usize,
    pub depth: usize,
}

impl SwapShape {
    pub fn for_tokens(tokens: usize) -> SwapShape {
        let tokens = SWAP_VARIANTS.iter().copied().find(|&v| v >= tokens).unwrap_or(SWAP_MAX_TOKENS);
        let mj = if tokens / 8 > SWAP_WIDE_TILES { 1 } else { 2 };
        SwapShape { tokens, warps: SWAP_WARPS, mj, depth: SWAP_DEPTH }
    }

    pub fn nt(&self) -> usize {
        self.tokens / 8
    }

    pub fn rows(&self) -> usize {
        self.warps * self.mj * 16
    }

    pub fn threads(&self) -> u32 {
        (self.warps * 32) as u32
    }

    pub fn splits(&self, t: &Target, n: usize, k: usize) -> usize {
        let blocks = n.div_ceil(self.rows());
        let most = (k / BATCH_KC / SWAP_MIN_CHUNKS).max(1);
        (1..=most).find(|&s| blocks * s >= t.sm_count as usize).unwrap_or(most)
    }
}

pub fn ggml_part_len(t: &Target, n: usize, k: usize) -> usize {
    GGML_VARIANTS.iter().map(|&v| BatchShape::for_ggml(v)).map(|s| s.ggml_splits(t, n, k) * n * s.tokens).max().unwrap_or(0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fp8Scale {
    Block,
    Channel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mainloop {
    Mma(MmaShape),
    DequantF16 { tile: u32 },
    Simdgroup { tile: Tile, half: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fp4Gemv {
    GateUpAct,
    Down,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Tile { shape: GemmShape, wf: WeightFormat, main: Mainloop, token_major: bool },
    Fp8Act { shape: GemmShape, tile: Tile, stages: usize, scale: Fp8Scale },
    Fp4Act { shape: GemmShape, tile: Tile, stages: usize, pipe: Fp4Pipe },
    Batch { shape: GemmShape, wf: WeightFormat, batch: BatchShape, blocks_per_sm: usize, split: bool, ahead: usize },
    Swap { shape: GemmShape, wf: WeightFormat, scale: Option<Fp8Scale>, swap: SwapShape },
    GgmlBatch { shape: GemmShape, batch: BatchShape, blocks_per_sm: usize, split: bool },
    GgmlGemv { shape: GemmShape, split: bool },
    BatchReduce { shape: GemmShape, wf: WeightFormat },
    QuantFp8 { scale: Fp8Scale },
    QuantFp4,
    Gemv { op: Fp4Gemv, n: usize, k: usize },
    HeadNormFp4 { n: usize, k: usize, rows: usize },
}

impl Kind {
    pub fn block(&self) -> &'static str {
        match self {
            Kind::Tile { main: Mainloop::Mma(_), .. } => "TileMma",
            Kind::Tile { main: Mainloop::DequantF16 { .. }, .. } => "DequantF16",
            Kind::Tile { main: Mainloop::Simdgroup { .. }, .. } => "SimdgroupTile",
            Kind::Fp8Act { .. } => "Fp8ActMma",
            Kind::Fp4Act { .. } => "BlockScaledFp4Mma",
            Kind::Batch { .. } => "BatchRowsMma",
            Kind::Swap { .. } => "SwapRowsMma",
            Kind::GgmlBatch { .. } => "GgmlBatchRowsMma",
            Kind::GgmlGemv { .. } => "GgmlGemv",
            Kind::BatchReduce { .. } => "BatchReduce",
            Kind::QuantFp8 { .. } => "QuantRowsFp8",
            Kind::QuantFp4 => "QuantRowsFp4",
            Kind::Gemv { .. } => "Fp4Gemv",
            Kind::HeadNormFp4 { .. } => "Fp4HeadGemv",
        }
    }

    pub fn needs(&self) -> &'static [Feature] {
        match self {
            Kind::Tile { main: Mainloop::Mma(_), .. } | Kind::Batch { .. } | Kind::GgmlBatch { .. } => &[Feature::Mma16816, Feature::CpAsync],
            Kind::Tile { main: Mainloop::DequantF16 { .. }, .. } => &[Feature::ShaderF16],
            Kind::Tile { main: Mainloop::Simdgroup { .. }, .. } => &[Feature::SimdgroupMatrix],
            Kind::Fp8Act { .. } => &[Feature::Fp8Mma, Feature::CpAsync],
            Kind::Fp4Act { pipe: Fp4Pipe::Tma, .. } => &[Feature::BlockScaledFp4, Feature::Tma],
            Kind::Fp4Act { .. } => &[Feature::BlockScaledFp4, Feature::CpAsync],
            Kind::Swap { wf: WeightFormat::Fp4, .. } => &[Feature::BlockScaledFp4, Feature::WarpShuffle],
            Kind::Swap { .. } => &[Feature::Fp8Mma],
            Kind::QuantFp8 { .. } => &[Feature::Fp8Mma],
            Kind::QuantFp4 => &[Feature::BlockScaledFp4],
            Kind::BatchReduce { .. } => &[],
            Kind::Gemv { .. } | Kind::HeadNormFp4 { .. } | Kind::GgmlGemv { .. } => &[Feature::WarpShuffle, Feature::CpAsync],
        }
    }

    pub fn languages(&self) -> &'static [Language] {
        match self {
            Kind::Tile { main: Mainloop::DequantF16 { .. }, .. } => &[Language::Wgsl],
            Kind::Tile { main: Mainloop::Simdgroup { .. }, .. } => &[Language::Msl],
            Kind::GgmlGemv { .. } => &[Language::Cuda, Language::Msl],
            _ => &[Language::Cuda],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GemmError {
    Unsupported { kernel: String, block: &'static str, reason: String },
    Invalid(String),
}

impl GemmError {
    pub fn is_unsupported(&self) -> bool {
        matches!(self, GemmError::Unsupported { .. })
    }
}

impl fmt::Display for GemmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GemmError::Unsupported { kernel, block, reason } => write!(f, "{kernel}: block {block} {reason}"),
            GemmError::Invalid(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for GemmError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelInstance {
    pub name: String,
    pub target: Target,
    pub kind: Kind,
    pub threads: u32,
    pub smem_bytes: u32,
}

fn unsupported(name: &str, kind: &Kind, reason: String) -> GemmError {
    GemmError::Unsupported { kernel: name.to_string(), block: kind.block(), reason }
}

pub fn rule_of(t: &Target, name: &str, kind: &Kind) -> Result<crate::ir::gemm::Rule, String> {
    use crate::ir::gemm as rule;
    let bare = |n: usize| rule::bare(n);
    match *kind {
        Kind::Tile { shape, wf, main, token_major } => {
            let (tile, split) = match main {
                Mainloop::Mma(m) => (m.tile, m.split),
                Mainloop::DequantF16 { tile } => (Tile { bm: tile as usize, bn: tile as usize, wm: 1, wn: 1 }, false),
                Mainloop::Simdgroup { .. } => return Err(format!("{name}: block {} has no gemm lowering rule", kind.block())),
            };
            rule::tile_rule(name, t, shape.n as u64, shape.k as u64, wf, tile, split, token_major, &bare(shape.n))
        }
        Kind::Fp8Act { shape, tile, scale, .. } => Ok(rule::fp8_act_rule(name, shape.n as u64, shape.k as u64, tile, scale, &bare(shape.n))),
        Kind::Fp4Act { shape, tile, stages, pipe } => Ok(rule::fp4_act_rule(name, shape.n as u64, shape.k as u64, tile, pipe, Some(stages), &bare(shape.n))),
        Kind::Batch { shape, wf, batch, split, .. } => Ok(rule::batch_rule(name, shape.n as u64, shape.k as u64, wf, batch, split, &bare(shape.n))),
        Kind::GgmlBatch { shape, batch, split, .. } => Ok(rule::batch_rule(name, shape.n as u64, shape.k as u64, WeightFormat::Ggml, batch, split, &bare(shape.n))),
        Kind::Swap { shape, wf, scale, swap } => Ok(rule::swap_rule(name, shape.n as u64, shape.k as u64, wf, scale, swap, &bare(shape.n))),
        Kind::BatchReduce { shape, wf } => rule::for_family(name, crate::heavy::Family::BatchReduce { wf }, t, shape.n, shape.k.max(BATCH_KC), None, &bare(shape.n)),
        _ => Err(format!("{name}: block {} has no gemm lowering rule", kind.block())),
    }
}

fn ir_geometry(t: &Target, name: &str, kind: &Kind) -> Result<(u32, u32), String> {
    use crate::ir::gemm as rule;
    let r = rule_of(t, name, kind)?;
    let g = match kind {
        Kind::BatchReduce { .. } => rule::reduce_geometry(&r, t)?,
        _ => rule::geometry(&r, t)?,
    };
    Ok((g.threads, g.smem))
}

fn fp4_act_depth(t: &Target, shape: GemmShape, tile: Tile, pipe: Fp4Pipe, cap: Option<usize>) -> Result<usize, String> {
    use crate::ir::gemm as rule;
    let r = rule::fp4_act_rule("mainloop", shape.n as u64, shape.k as u64, tile, pipe, cap, &rule::bare(shape.n));
    Ok(rule::geometry(&r, t)?.depth as usize)
}

impl KernelInstance {
    fn build(t: &Target, name: String, kind: Kind, threads: u32, smem_bytes: u32) -> Result<KernelInstance, GemmError> {
        let k = KernelInstance { name, target: *t, kind, threads, smem_bytes };
        k.validate()?;
        Ok(k)
    }

    pub fn gemm(t: &Target, name: &str, shape: GemmShape, wf: WeightFormat, tile: Tile, split: bool, token_major: bool) -> Result<KernelInstance, GemmError> {
        match t.language {
            Language::Cuda => {
                let m = MmaShape::new(t, tile, shape.k, wf, split);
                let kind = Kind::Tile { shape, wf, main: Mainloop::Mma(m), token_major };
                let (threads, smem) = ir_geometry(t, name, &kind).map_err(GemmError::Invalid)?;
                KernelInstance::build(t, name.to_string(), kind, threads, smem)
            }
            Language::Wgsl => {
                let kind = Kind::Tile { shape, wf, main: Mainloop::DequantF16 { tile: DEQUANT_TILE }, token_major };
                if matches!(wf, WeightFormat::Q8 | WeightFormat::Mxfp8 | WeightFormat::Ggml) {
                    return Err(unsupported(name, &kind, format!("has no {} decoder", wf.label())));
                }
                let (threads, smem) = ir_geometry(t, name, &kind).map_err(GemmError::Invalid)?;
                KernelInstance::build(t, name.to_string(), kind, threads, smem)
            }
            Language::Hip => {
                let kind = Kind::Tile { shape, wf, main: Mainloop::DequantF16 { tile: DEQUANT_TILE }, token_major };
                Err(unsupported(name, &kind, "has no HIP lowering yet".to_string()))
            }
            Language::Msl => {
                let (formula, half) = simdgroup_tile(t);
                let tile = if tile.wm == SIMDGROUP_SPLIT && tile.wn == SIMDGROUP_SPLIT { tile } else { formula };
                let kind = Kind::Tile { shape, wf, main: Mainloop::Simdgroup { tile, half }, token_major };
                KernelInstance::build(t, name.to_string(), kind, tile.threads(), simdgroup_smem(tile, half))
            }
        }
    }

    pub fn fp8_act(t: &Target, name: &str, shape: GemmShape, tile: Tile, scale: Fp8Scale) -> Result<KernelInstance, GemmError> {
        let kind = Kind::Fp8Act { shape, tile, stages: FP8_ACT_STAGES, scale };
        let (threads, smem) = ir_geometry(t, name, &kind).map_err(GemmError::Invalid)?;
        KernelInstance::build(t, name.to_string(), kind, threads, smem)
    }

    pub fn fp4_act(t: &Target, name: &str, shape: GemmShape, tile: Tile, tuning: &Tuning) -> Result<KernelInstance, GemmError> {
        let stages = fp4_act_depth(t, shape, tile, Fp4Pipe::CpAsync, tuning.fp4_stages).map_err(GemmError::Invalid)?;
        let kind = Kind::Fp4Act { shape, tile, stages, pipe: Fp4Pipe::CpAsync };
        let (threads, smem) = ir_geometry(t, name, &kind).map_err(GemmError::Invalid)?;
        KernelInstance::build(t, name.to_string(), kind, threads, smem)
    }

    pub fn fp4_act_tma(t: &Target, name: &str, shape: GemmShape, tile: Tile, tuning: &Tuning) -> Result<KernelInstance, GemmError> {
        let stages = fp4_act_depth(t, shape, tile, Fp4Pipe::Tma, tuning.fp4_stages).map_err(GemmError::Invalid)?;
        let kind = Kind::Fp4Act { shape, tile, stages, pipe: Fp4Pipe::Tma };
        let (threads, smem) = ir_geometry(t, name, &kind).map_err(GemmError::Invalid)?;
        KernelInstance::build(t, name.to_string(), kind, threads, smem)
    }

    pub fn fp4_pipe(&self) -> Option<Fp4Pipe> {
        match self.kind {
            Kind::Fp4Act { pipe, .. } => Some(pipe),
            _ => None,
        }
    }

    pub fn grid(&self, n: usize, tokens: usize) -> (u32, u32, u32) {
        let tile = self.tile().unwrap_or(Tile::SMALL);
        let (cols, rows) = (n.div_ceil(tile.bn), tokens.max(1).div_ceil(tile.bm));
        match self.kind {
            Kind::Fp4Act { pipe: Fp4Pipe::Tma, .. } => ((cols * rows).min(self.target.sm_count.max(1) as usize) as u32, 1, 1),
            _ => (cols as u32, rows as u32, 1),
        }
    }

    pub fn batch(t: &Target, name: &str, shape: GemmShape, wf: WeightFormat, tokens: usize, split: bool, tuning: &Tuning) -> Result<KernelInstance, GemmError> {
        let batch = BatchShape::for_tokens(tokens);
        KernelInstance::batch_shaped(t, name, shape, wf, batch, split, tuning.batch_ahead(t, wf, shape.n, batch.tokens))
    }

    pub fn batch_shaped(t: &Target, name: &str, shape: GemmShape, wf: WeightFormat, batch: BatchShape, split: bool, ahead: usize) -> Result<KernelInstance, GemmError> {
        let kind = Kind::Batch { shape, wf, batch, blocks_per_sm: batch.blocks_per_sm(t), split, ahead };
        let (threads, smem) = ir_geometry(t, name, &kind).map_err(GemmError::Invalid)?;
        KernelInstance::build(t, name.to_string(), kind, threads, smem)
    }

    pub fn swap(t: &Target, name: &str, shape: GemmShape, wf: WeightFormat, scale: Option<Fp8Scale>, tokens: usize) -> Result<KernelInstance, GemmError> {
        let swap = SwapShape::for_tokens(tokens);
        let scale = if wf == WeightFormat::Fp8 { Some(scale.unwrap_or(Fp8Scale::Block)) } else { None };
        let kind = Kind::Swap { shape, wf, scale, swap };
        let (threads, smem) = ir_geometry(t, name, &kind).map_err(GemmError::Invalid)?;
        KernelInstance::build(t, name.to_string(), kind, threads, smem)
    }

    pub fn gemm_shape(&self) -> Option<GemmShape> {
        match self.kind {
            Kind::Tile { shape, .. } | Kind::Fp8Act { shape, .. } | Kind::Fp4Act { shape, .. } | Kind::Batch { shape, .. } | Kind::Swap { shape, .. } => Some(shape),
            Kind::GgmlBatch { shape, .. } | Kind::GgmlGemv { shape, .. } | Kind::BatchReduce { shape, .. } => Some(shape),
            _ => None,
        }
    }

    pub fn swap_shape(&self) -> Option<SwapShape> {
        match self.kind {
            Kind::Swap { swap, .. } => Some(swap),
            _ => None,
        }
    }

    pub fn ggml_batch(t: &Target, name: &str, shape: GemmShape, tokens: usize, split: bool) -> Result<KernelInstance, GemmError> {
        let batch = BatchShape::for_ggml(tokens);
        let kind = Kind::GgmlBatch { shape, batch, blocks_per_sm: batch.blocks_per_sm(t), split };
        let (threads, smem) = ir_geometry(t, name, &kind).map_err(GemmError::Invalid)?;
        KernelInstance::build(t, name.to_string(), kind, threads, smem)
    }

    pub fn batch_reduce(t: &Target, name: &str, shape: GemmShape, wf: WeightFormat) -> Result<KernelInstance, GemmError> {
        let kind = Kind::BatchReduce { shape, wf };
        let (threads, smem) = ir_geometry(t, name, &kind).map_err(GemmError::Invalid)?;
        KernelInstance::build(t, name.to_string(), kind, threads, smem)
    }

    pub fn quant_fp8(t: &Target, scale: Fp8Scale) -> Result<KernelInstance, GemmError> {
        let name = match scale {
            Fp8Scale::Block => "quant_rows_fp8",
            Fp8Scale::Channel => "quant_rows_fp8_token",
        };
        let threads = match scale {
            Fp8Scale::Block => (FP8_BLOCK / 2) as u32,
            Fp8Scale::Channel => 256,
        };
        KernelInstance::build(t, name.to_string(), Kind::QuantFp8 { scale }, threads, 0)
    }

    pub fn quant_fp4(t: &Target) -> Result<KernelInstance, GemmError> {
        KernelInstance::build(t, "quant_rows_fp4".to_string(), Kind::QuantFp4, 128, 0)
    }

    pub fn ggml_gemv(t: &Target, name: &str, shape: GemmShape, split: bool) -> Result<KernelInstance, GemmError> {
        KernelInstance::build(t, name.to_string(), Kind::GgmlGemv { shape, split }, GGML_GEMV_THREADS, 0)
    }

    pub fn fp4_gemv(t: &Target, name: &str, op: Fp4Gemv, n: usize, k: usize) -> Result<KernelInstance, GemmError> {
        let threads = match op {
            Fp4Gemv::Down => Fp4Down::new(t, n, k).threads(),
            Fp4Gemv::GateUpAct => FP4_GEMV_THREADS,
        };
        KernelInstance::build(t, name.to_string(), Kind::Gemv { op, n, k }, threads, 0)
    }

    pub fn fp4_head_norm(t: &Target, name: &str, n: usize, k: usize) -> Result<KernelInstance, GemmError> {
        let rows = if n.is_multiple_of(2) { 2 } else { 1 };
        KernelInstance::build(t, name.to_string(), Kind::HeadNormFp4 { n, k, rows }, FP4_GEMV_THREADS, 0)
    }

    pub fn gemv_params(&self) -> Option<&'static [&'static str]> {
        match self.kind {
            Kind::Gemv { op: Fp4Gemv::GateUpAct, .. } => Some(&["w", "s", "x", "nw", "out"]),
            Kind::Gemv { op: Fp4Gemv::Down, .. } => Some(&["w", "s", "b", "xt", "out"]),
            Kind::HeadNormFp4 { .. } => Some(&["w", "s", "b", "x", "nw", "out"]),
            _ => None,
        }
    }

    pub fn tile(&self) -> Option<Tile> {
        match self.kind {
            Kind::Tile { main: Mainloop::Mma(m), .. } => Some(m.tile),
            Kind::Tile { main: Mainloop::DequantF16 { tile }, .. } => {
                let t = tile as usize;
                Some(Tile { bm: t, bn: t, wm: 1, wn: 1 })
            }
            Kind::Tile { main: Mainloop::Simdgroup { tile, .. }, .. } => Some(tile),
            Kind::Fp8Act { tile, .. } | Kind::Fp4Act { tile, .. } => Some(tile),
            _ => None,
        }
    }

    pub fn batch_shape(&self) -> Option<BatchShape> {
        match self.kind {
            Kind::Batch { batch, .. } | Kind::GgmlBatch { batch, .. } => Some(batch),
            _ => None,
        }
    }

    pub fn needs(&self) -> &'static [Feature] {
        if matches!(self.kind, Kind::GgmlGemv { .. }) && self.target.language == Language::Msl {
            return &[Feature::Subgroups];
        }
        if matches!(self.kind, Kind::Tile { main: Mainloop::Simdgroup { .. }, .. }) && self.target.has(Feature::NeuralAccel) {
            return &[Feature::SimdgroupMatrix, Feature::NeuralAccel];
        }
        self.kind.needs()
    }

    pub fn validate(&self) -> Result<(), GemmError> {
        let t = &self.target;
        let bad = |s: String| Err(GemmError::Invalid(format!("{}: {s}", self.name)));
        if self.name.is_empty() || !self.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return bad("kernel name is not an identifier".into());
        }
        t.check_msl(&self.name, self.threads, self.smem_bytes, self.needs()).map_err(GemmError::Invalid)?;
        if !self.kind.languages().contains(&t.language) {
            return Err(unsupported(&self.name, &self.kind, format!("has no {:?} lowering", t.language)));
        }
        for &f in self.needs() {
            if !t.has(f) {
                return Err(unsupported(&self.name, &self.kind, format!("needs {f:?}, which the target lacks")));
            }
        }
        if self.threads == 0 || self.threads > t.max_threads || !self.threads.is_multiple_of(t.warp_size.max(1)) {
            return bad(format!("{} threads do not fit the target ({} max, warp {})", self.threads, t.max_threads, t.warp_size));
        }
        if self.smem_bytes > t.smem_limit {
            return bad(format!("{} bytes of shared memory exceeds the target limit {}", self.smem_bytes, t.smem_limit));
        }
        let check_tile = |tile: Tile| -> Result<(), GemmError> {
            if tile.wm == 0 || tile.wn == 0 || !tile.bm.is_multiple_of(16 * tile.wm) || !tile.bn.is_multiple_of(16 * tile.wn) {
                return bad(format!("tile {tile:?} needs bm a multiple of 16 * wm and bn a multiple of 16 * wn"));
            }
            Ok(())
        };
        let check_shape = |s: &GemmShape, step: usize| -> Result<(), GemmError> {
            if s.n == 0 || s.k == 0 || !s.k.is_multiple_of(step) {
                return bad(format!("shape {}x{} needs k a multiple of {step}", s.n, s.k));
            }
            if s.epi == Epilogue::Act && !s.n.is_multiple_of(4) {
                return bad("gate/up epilogue needs n a multiple of 4".into());
            }
            if s.epi == Epilogue::Map && !s.n.is_multiple_of(2) {
                return bad("the mapped epilogue needs n a multiple of 2".into());
            }
            Ok(())
        };
        match &self.kind {
            Kind::Tile { shape, main: Mainloop::Mma(m), .. } => {
                check_tile(m.tile)?;
                check_shape(shape, m.bk)?;
                if m.stages < 2 {
                    return bad("the pipeline needs at least 2 stages".into());
                }
            }
            Kind::Tile { shape, main: Mainloop::DequantF16 { tile }, wf, .. } => {
                let step = if *wf == WeightFormat::Fp8 { FP8_BLOCK } else { *tile as usize };
                check_shape(shape, step)?;
            }
            Kind::Tile { shape, main: Mainloop::Simdgroup { tile, half }, wf, .. } => {
                check_tile(*tile)?;
                if tile.wm != SIMDGROUP_SPLIT || tile.wn != SIMDGROUP_SPLIT {
                    return bad(format!("tile {tile:?} needs a {SIMDGROUP_SPLIT}x{SIMDGROUP_SPLIT} simdgroup split"));
                }
                if !matches!(wf, WeightFormat::Bf16 | WeightFormat::Ggml) {
                    return bad(format!("the simdgroup mainloop has no {} decoder", wf.label()));
                }
                if shape.epi == Epilogue::Map {
                    return bad("the simdgroup mainloop has no mapped epilogue".into());
                }
                let need = simdgroup_smem(*tile, *half);
                if need > t.smem_limit {
                    return bad(format!("tile {tile:?} needs {need} bytes of threadgroup memory, the target has {}", t.smem_limit));
                }
                check_shape(shape, if *wf == WeightFormat::Ggml { GGML_SUPER_BLOCK } else { SIMDGROUP_K_STEP })?;
            }
            Kind::Fp8Act { shape, tile, .. } => {
                check_tile(*tile)?;
                check_shape(shape, FP8_BLOCK)?;
            }
            Kind::Fp4Act { shape, tile, stages, pipe } => {
                check_tile(*tile)?;
                check_shape(shape, 128)?;
                if *stages < 2 {
                    return bad("the pipeline needs at least 2 stages".into());
                }
                if *pipe == Fp4Pipe::Tma && !Fp4Pipe::fits(t, shape, *tile) {
                    return bad(format!("tile {tile:?} does not fit the TMA mainloop (two mma warpgroups, boxes up to {F4A_TMA_MAX_BOX} rows, k a multiple of {F4A_TMA_K_STEP})"));
                }
            }
            Kind::Batch { shape, wf, .. } => {
                if !matches!(wf, WeightFormat::Fp4 | WeightFormat::Fp8 | WeightFormat::Mxfp8) {
                    return bad(format!("batch rows have no {} decoder", wf.label()));
                }
                check_shape(shape, BATCH_KC)?;
                if *wf == WeightFormat::Fp4 && !shape.n.is_multiple_of(16) {
                    return bad("nvfp4 batch rows need n a multiple of 16".into());
                }
            }
            Kind::GgmlBatch { shape, .. } => check_shape(shape, BATCH_KC)?,
            Kind::Swap { shape, wf, .. } => {
                if !matches!(wf, WeightFormat::Fp4 | WeightFormat::Fp8) {
                    return bad(format!("swapped rows have no {} decoder", wf.label()));
                }
                check_shape(shape, BATCH_KC)?;
                if !shape.n.is_multiple_of(16) {
                    return bad("swapped rows need n a multiple of 16".into());
                }
            }
            Kind::GgmlGemv { shape, .. } => {
                check_shape(shape, GGML_SUPER_BLOCK)?;
                if shape.k > GGML_GEMV_MAX_K || !shape.n.is_multiple_of(ggml_gemv_rows(shape.n)) {
                    return bad(format!("shape {}x{} does not fit the ggml gemv", shape.n, shape.k));
                }
            }
            Kind::BatchReduce { wf, .. } => {
                if !matches!(wf, WeightFormat::Fp4 | WeightFormat::Fp8 | WeightFormat::Mxfp8 | WeightFormat::Ggml) {
                    return bad(format!("batch rows have no {} decoder", wf.label()));
                }
            }
            Kind::Gemv { n, k, .. } | Kind::HeadNormFp4 { n, k, .. } => {
                if *n == 0 || !k.is_multiple_of(FP4_GROUP) {
                    return bad(format!("{n}x{k} needs k a multiple of the nvfp4 group"));
                }
                if matches!(self.kind, Kind::Gemv { op: Fp4Gemv::Down, .. }) && !k.is_multiple_of(FP4_CHUNK) {
                    return bad(format!("{n}x{k} needs k a multiple of {FP4_CHUNK} for 16 byte weight loads"));
                }
            }
            Kind::QuantFp8 { .. } | Kind::QuantFp4 => {}
        }
        Ok(())
    }

    pub fn describe(&self) -> String {
        let mut s = String::new();
        let _ = write!(s, "{}\ngemm {} block={} threads={} smem={}", self.target.describe(), self.name, self.kind.block(), self.threads, self.smem_bytes);
        let _ = write!(s, "\n  {:?}", self.kind);
        s
    }

    pub fn hash(&self) -> String {
        crate::fnv(self.describe().bytes())
    }
}

impl fmt::Display for KernelInstance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.describe())
    }
}

pub fn instances_hash(kernels: &[KernelInstance]) -> String {
    crate::fnv(kernels.iter().flat_map(|k| k.hash().into_bytes().into_iter().chain(std::iter::once(0))))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GemmPath {
    Mma,
    Ggb,
    Affb,
    F4w,
    F4a,
    F8a,
    F8b,
    F4b,
    F8s,
    F4s,
    Ggr,
    Ggv,
    Rows,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Select {
    #[default]
    Fixed,
    Formula,
    Measured,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Policy {
    pub tuning: Tuning,
    pub fp8_weights: Option<Fp8Scale>,
    pub fp8_act: bool,
    pub fp4_act: bool,
    pub select: Select,
    pub launch_bytes: u64,
    pub swap: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request<'a> {
    pub linear: &'a str,
    pub shape: GemmShape,
    pub tokens: usize,
    pub weight: WeightFormat,
    pub split: bool,
    pub residency: crate::residency::Residency,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub name: String,
    pub quant: Option<&'static str>,
    pub reduce: Option<String>,
    pub tile: Tile,
    pub path: GemmPath,
    pub decoder: &'static str,
    pub kernel: Option<KernelInstance>,
}

fn decoder_for(path: GemmPath, weight: WeightFormat) -> &'static str {
    match path {
        GemmPath::F8a => "fp8 x fp8 act",
        GemmPath::F4a => "nvfp4 x nvfp4 act",
        GemmPath::F8b => "fp8 batch rows",
        GemmPath::F4b => "nvfp4 batch rows",
        GemmPath::F8s => "fp8 x fp8 act swapped rows",
        GemmPath::F4s => "nvfp4 x nvfp4 act swapped rows",
        GemmPath::Ggr => "ggml batch rows",
        GemmPath::Ggv => "ggml gemv",
        GemmPath::Rows => "bf16 one block per row",
        GemmPath::Ggb => "ggml to bf16 scratch",
        GemmPath::Affb => "affine to bf16 scratch",
        GemmPath::Mma | GemmPath::F4w => weight.decoder(),
    }
}

pub fn ggr_suffix(tokens: usize) -> usize {
    BatchShape::for_ggml(tokens).tokens
}

pub fn batch_suffix(tokens: usize) -> usize {
    BatchShape::for_tokens(tokens).tokens
}

pub fn variant_for(t: &Target, tuning: &Tuning, linear: &str, rows: usize, tokens: usize) -> Variant {
    let sms = t.sm_count as usize;
    let blocks = |tile: Tile| rows.div_ceil(tile.bn) * tokens.div_ceil(tile.bm);
    match tuning.tile {
        TileChoice::Small => Variant::Small,
        TileChoice::Big => Variant::Big,
        TileChoice::Narrow => Variant::Narrow,
        _ if tokens <= 16 => Variant::Tiny,
        _ if linear == "lm_head" && tokens <= BATCH_MAX_TOKENS => Variant::Narrow,
        _ if linear == "lm_head" && tokens <= 2 * BATCH_MAX_TOKENS && tuning.mma_tile(t, Variant::Narrow, WeightFormat::Bf16, rows) == Tile::NARROW_WIDE => Variant::Narrow,
        _ if blocks(tuning.tile(Variant::Big)) >= 2 * sms => Variant::Big,
        _ if blocks(Tile::SMALL) >= 2 * sms => Variant::Small,
        _ => Variant::Narrow,
    }
}

fn skinny_variant(r: &Request, tuning: &Tuning) -> Option<Variant> {
    if tuning.tile != TileChoice::Auto || r.tokens <= BATCH_VARIANTS[1] || r.tokens > ROWS_MAX_TOKENS {
        return None;
    }
    Some(if r.shape.n >= SKINNY_WIDE_MIN_ROWS { Variant::SkinnyWide } else { Variant::Skinny })
}

pub fn fp4_variant(t: &Target, tuning: &Tuning, r: &Request, v: Variant) -> Variant {
    let tuned = TUNE_BUCKETS[TUNE_BUCKETS.len() - 1];
    if tuning.tile != TileChoice::Auto || r.tokens <= tuned || !tuning.fp4_tma(t, &r.shape) {
        return v;
    }
    let big = tuning.tile(Variant::TmaBig);
    let blocks = r.shape.n.div_ceil(big.bn) * r.tokens.div_ceil(big.bm);
    let (num, den) = F4A_BIG_FILL;
    if r.tokens >= 2 * big.bm && blocks * den >= t.sm_count as usize * num { Variant::TmaBig } else { Variant::TmaMid }
}

fn plain(r: &Request, name: String, path: GemmPath, tile: Tile, kernel: Option<KernelInstance>) -> Choice {
    Choice { name, quant: None, reduce: None, tile, path, decoder: decoder_for(path, r.weight), kernel }
}

fn fp8_act_choice(t: &Target, policy: &Policy, r: &Request, variant: Variant) -> Result<Choice, GemmError> {
    let scale = policy.fp8_weights.unwrap_or(Fp8Scale::Block);
    let tile = policy.tuning.tile(variant);
    let name = format!("{}_f8{}", r.linear, variant.suffix());
    let k = KernelInstance::fp8_act(t, &name, r.shape, tile, scale)?;
    let quant = match scale {
        Fp8Scale::Block => "quant_rows_fp8",
        Fp8Scale::Channel => "quant_rows_fp8_token",
    };
    Ok(Choice { quant: Some(quant), ..plain(r, name, GemmPath::F8a, tile, Some(k)) })
}

fn fp4_act_choice(t: &Target, policy: &Policy, r: &Request, variant: Variant) -> Result<Choice, GemmError> {
    let tile = policy.tuning.fp4_tile(variant);
    let name = format!("{}_f4a{}", r.linear, variant.suffix());
    let k = KernelInstance::fp4_act(t, &name, r.shape, tile, &policy.tuning)?;
    Ok(Choice { quant: Some("quant_rows_fp4"), ..plain(r, name, GemmPath::F4a, tile, Some(k)) })
}

fn batch_choice(t: &Target, tuning: &Tuning, r: &Request, rows: usize, tile: Tile) -> Result<Choice, GemmError> {
    let (stem, path) = if r.weight == WeightFormat::Fp8 { ("f8b", GemmPath::F8b) } else { ("f4b", GemmPath::F4b) };
    let name = format!("{}_{stem}{}", r.linear, batch_suffix(rows));
    let k = KernelInstance::batch(t, &name, r.shape, r.weight, rows, r.split, tuning)?;
    Ok(Choice { reduce: Some(format!("{}_{stem}_reduce", r.linear)), ..plain(r, name, path, tile, Some(k)) })
}

pub fn swap_suffix(tokens: usize) -> usize {
    SwapShape::for_tokens(tokens).tokens
}

fn swap_choice(t: &Target, policy: &Policy, r: &Request, rows: usize) -> Result<Choice, GemmError> {
    let fp4 = r.weight == WeightFormat::Fp4;
    let (stem, path, reduce) = if fp4 { ("f4s", GemmPath::F4s, "f4b") } else { ("f8s", GemmPath::F8s, "f8b") };
    let scale = policy.fp8_weights.unwrap_or(Fp8Scale::Block);
    let name = format!("{}_{stem}{}", r.linear, swap_suffix(rows));
    let k = KernelInstance::swap(t, &name, r.shape, r.weight, (!fp4).then_some(scale), rows)?;
    let quant = match (fp4, scale) {
        (true, _) => "quant_rows_fp4",
        (false, Fp8Scale::Block) => "quant_rows_fp8",
        (false, Fp8Scale::Channel) => "quant_rows_fp8_token",
    };
    Ok(Choice { quant: Some(quant), reduce: Some(format!("{}_{reduce}_reduce", r.linear)), ..plain(r, name, path, Tile::TINY, Some(k)) })
}

fn tile_stem(policy: &Policy, w: WeightFormat, linear: &str) -> &'static str {
    match w {
        WeightFormat::Mxfp8 => "mx8w",
        WeightFormat::Fp8 if policy.fp8_weights.is_none() && !linear.ends_with("head") => "f8w",
        _ => "mma",
    }
}

fn weight_tile_choice(t: &Target, policy: &Policy, r: &Request, variant: Variant) -> Result<Choice, GemmError> {
    let tuning = &policy.tuning;
    let suffix = variant.suffix();
    if r.weight == WeightFormat::Fp4 {
        let tile = tuning.tile(variant);
        let name = format!("{}_f4w{suffix}", r.linear);
        let k = KernelInstance::gemm(t, &name, r.shape, WeightFormat::Fp4, tile, true, false)?;
        return Ok(plain(r, name, GemmPath::F4w, tile, Some(k)));
    }
    let w = r.weight;
    let stem = tile_stem(policy, w, r.linear);
    let name = format!("{}_{stem}{suffix}", r.linear);
    let tile = tuning.mma_tile(t, variant, w, r.shape.n);
    let k = KernelInstance::gemm(t, &name, r.shape, w, tile, r.split, false)?;
    Ok(plain(r, name, GemmPath::Mma, tile, Some(k)))
}

pub fn candidates(t: &Target, policy: &Policy, r: &Request) -> Vec<Choice> {
    if !tunable(t, policy, r) {
        return fixed_select(t, policy, r).into_iter().collect();
    }
    let mut out = Vec::new();
    let fp8_act = policy.fp8_act && policy.fp8_weights.is_some() && t.has(Feature::Fp8Mma);
    let fp4_act = policy.fp4_act && t.has(Feature::BlockScaledFp4);
    match r.weight {
        WeightFormat::Fp8 if fp8_act => out.extend(Variant::FP8_ACT.into_iter().filter_map(|v| fp8_act_choice(t, policy, r, v).ok())),
        WeightFormat::Fp4 if fp4_act && FP4_ACT_LINEARS.contains(&r.linear) => out.extend(Variant::FP4_ACT.into_iter().filter_map(|v| fp4_act_choice(t, policy, r, v).ok())),
        _ => {}
    }
    let swap = match r.weight {
        WeightFormat::Fp8 => fp8_act,
        WeightFormat::Fp4 => fp4_act && FP4_ACT_LINEARS.contains(&r.linear),
        _ => false,
    };
    if policy.swap && swap && r.tokens <= SWAP_MAX_TOKENS {
        out.extend(SWAP_VARIANTS.into_iter().filter(|&v| v >= r.tokens).filter_map(|v| swap_choice(t, policy, r, v).ok()));
    }
    let batch = r.tokens <= BATCH_MAX_TOKENS && (r.weight == WeightFormat::Fp4 || BATCH_LINEARS.contains(&r.linear));
    if batch {
        out.extend(BATCH_VARIANTS.into_iter().filter(|&v| v >= r.tokens).filter_map(|v| batch_choice(t, &policy.tuning, r, v, Tile::TINY).ok()));
    }
    out.extend(Variant::MMA.into_iter().filter_map(|v| weight_tile_choice(t, policy, r, v).ok()));
    out
}

pub fn tilings(t: &Target, policy: &Policy, r: &Request, path: GemmPath) -> Vec<Choice> {
    if t.language != Language::Cuda {
        return Vec::new();
    }
    let mut out: Vec<Choice> = candidates(t, policy, r).into_iter().filter(|c| c.path == path).collect();
    for c in Variant::MMA.into_iter().filter_map(|v| weight_tile_choice(t, policy, r, v).ok()) {
        if c.path == path && !out.iter().any(|o| o.name == c.name) {
            out.push(c);
        }
    }
    out
}

fn tunable(t: &Target, policy: &Policy, r: &Request) -> bool {
    let tiled = matches!(r.weight, WeightFormat::Fp8 | WeightFormat::Fp4);
    policy.tuning.tile == TileChoice::Auto && BATCH_LINEARS.contains(&r.linear) && tiled && t.has(Feature::Mma16816)
}

pub fn tuned(t: &Target, policy: &Policy, r: &Request) -> bool {
    policy.select != Select::Fixed && tune_bucket(r.tokens).is_some() && tunable(t, policy, r)
}

pub fn act_rows(policy: &Policy, tokens: usize) -> bool {
    tokens > if policy.swap { 1 } else { BATCH_VARIANTS[0] }
}

pub fn eligible(t: &Target, policy: &Policy, r: &Request) -> Vec<Choice> {
    let act = act_rows(policy, r.tokens);
    candidates(t, policy, r).into_iter().filter(|c| act || !c.path.quantises()).collect()
}

impl GemmPath {
    pub fn quantises(self) -> bool {
        matches!(self, GemmPath::F8a | GemmPath::F4a | GemmPath::F8s | GemmPath::F4s)
    }

    pub fn swapped(self) -> bool {
        matches!(self, GemmPath::F8s | GemmPath::F4s)
    }
}

pub fn tune_bucket(tokens: usize) -> Option<usize> {
    TUNE_BUCKETS.iter().copied().find(|&b| b >= tokens.max(1))
}

const BATCH_WORK_EXP: f64 = 0.3;
const ACT_WIDE_WORK: f64 = 0.3;
const TILE_MMA_WORK: f64 = 4.0;
const TINY_MMA_WORK: f64 = 1.5;
const SWAP_BASE_WORK: f64 = 0.9;
const SWAP_TILE_WORK: f64 = 0.03;

pub fn estimate(t: &Target, policy: &Policy, c: &Choice, tokens: usize) -> f64 {
    let Some(k) = c.kernel.as_ref() else { return f64::INFINITY };
    let shape = match k.kind {
        Kind::Tile { shape, .. } | Kind::Fp8Act { shape, .. } | Kind::Fp4Act { shape, .. } | Kind::Batch { shape, .. } | Kind::Swap { shape, .. } => shape,
        _ => return f64::INFINITY,
    };
    let weight = if matches!(c.path, GemmPath::F4a | GemmPath::F4b | GemmPath::F4w | GemmPath::F4s) { WeightFormat::Fp4 } else { WeightFormat::Fp8 };
    let (n, sms) = (shape.n, t.sm_count.max(1) as usize);
    let bytes = (n * shape.k) as f64 * weight.bytes_per_weight();
    let (blocks, per_sm, work, launches) = match k.kind {
        Kind::Batch { batch, blocks_per_sm, .. } => {
            let splits = batch.splits(t, n, shape.k);
            (n.div_ceil(batch.rows()) * splits, blocks_per_sm, (batch.tokens as f64 / BATCH_VARIANTS[0] as f64).powf(BATCH_WORK_EXP), 1 + (splits > 1) as usize)
        }
        Kind::Swap { swap, .. } => {
            let splits = swap.splits(t, n, shape.k);
            (n.div_ceil(swap.rows()) * splits, MAX_BLOCKS_PER_SM, SWAP_BASE_WORK + SWAP_TILE_WORK * (swap.nt() - 1) as f64, 2 + (splits > 1) as usize)
        }
        _ => {
            let tile = c.tile;
            let tm = tokens.max(1).div_ceil(tile.bm);
            let per_sm = (t.smem_per_sm() as usize / (k.smem_bytes as usize + t.smem_reserved_per_block() as usize)).clamp(1, MAX_BLOCKS_PER_SM);
            let work = match c.path {
                GemmPath::F8a | GemmPath::F4a if tile.bm > Tile::SMALL.bm => 1.0 + ACT_WIDE_WORK * (tile.bm as f64 / Tile::SMALL.bm as f64 - 1.0),
                GemmPath::F8a | GemmPath::F4a => 1.0,
                _ if tile.bm > Tile::TINY.bm => TILE_MMA_WORK,
                _ => TINY_MMA_WORK,
            };
            (n.div_ceil(tile.bn) * tm, per_sm, work * tm as f64, 1 + c.quant.is_some() as usize)
        }
    };
    let fill = (blocks as f64 / sms as f64).min(1.0);
    let slots = sms * per_sm;
    let waves = blocks.div_ceil(slots);
    let tail = if waves > 1 { blocks as f64 / (waves * slots) as f64 } else { 1.0 };
    bytes * work / (fill * tail) + (launches as u64 * policy.launch_bytes) as f64
}

fn formula_pick(t: &Target, policy: &Policy, r: &Request, all: Vec<Choice>) -> Option<Choice> {
    all.into_iter().map(|c| (estimate(t, policy, &c, r.tokens), c)).min_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, c)| c)
}

fn picks() -> &'static std::sync::RwLock<std::collections::HashMap<String, String>> {
    static PICKS: std::sync::OnceLock<std::sync::RwLock<std::collections::HashMap<String, String>>> = std::sync::OnceLock::new();
    PICKS.get_or_init(Default::default)
}

pub const TUNE_KEY_VERSION: &str = "batch-planes";

pub fn pick_key(t: &Target, policy: &Policy, r: &Request, bucket: usize, candidates: &[Choice]) -> String {
    let p = policy;
    let kernels: Vec<KernelInstance> = candidates.iter().filter_map(|c| c.kernel.clone()).collect();
    format!(
        "{} | {:?} fp8_weights={:?} fp8_act={} fp4_act={} swap={} | {:?} {:?} split={} rows={bucket} | {} | {TUNE_KEY_VERSION}{}",
        t.describe(),
        p.tuning,
        p.fp8_weights,
        p.fp8_act,
        p.fp4_act,
        p.swap,
        r.shape,
        r.weight,
        r.split,
        instances_hash(&kernels),
        if r.residency == crate::residency::Residency::Vram { String::new() } else { format!(" | {}", r.residency.label()) }
    )
}

pub fn record_pick(key: String, suffix: String) {
    picks().write().unwrap_or_else(|e| e.into_inner()).insert(key, suffix);
    memo().write().unwrap_or_else(|e| e.into_inner()).clear();
}

fn memo() -> &'static std::sync::RwLock<std::collections::HashMap<u64, Choice>> {
    static MEMO: std::sync::OnceLock<std::sync::RwLock<std::collections::HashMap<u64, Choice>>> = std::sync::OnceLock::new();
    MEMO.get_or_init(Default::default)
}

fn memo_key(t: &Target, policy: &Policy, r: &Request) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (t.language as u8, t.compute_capability, t.arch_specific, t.sm_count, t.smem_limit, t.features, t.max_threads).hash(&mut h);
    (policy, r.linear, r.shape, r.tokens, r.weight, r.split, r.residency).hash(&mut h);
    h.finish()
}

pub fn measured_pick(key: &str) -> Option<String> {
    picks().read().unwrap_or_else(|e| e.into_inner()).get(key).cloned()
}

pub fn pick_suffix<'a>(r: &Request, name: &'a str) -> &'a str {
    name.strip_prefix(r.linear).unwrap_or(name)
}

pub fn tuned_request<'a>(r: &Request<'a>, bucket: usize) -> Request<'a> {
    Request { tokens: bucket, ..*r }
}

pub fn select(t: &Target, policy: &Policy, r: &Request) -> Result<Choice, GemmError> {
    if r.residency != crate::residency::Residency::Vram {
        return Err(GemmError::Unsupported { kernel: r.linear.to_string(), block: "residency", reason: format!("no {} kernel family is built", r.residency.label()) });
    }
    if policy.select != Select::Fixed
        && let Some(bucket) = tune_bucket(r.tokens)
        && tunable(t, policy, r)
    {
        let memo_key = memo_key(t, policy, r);
        if let Some(c) = memo().read().unwrap_or_else(|e| e.into_inner()).get(&memo_key) {
            return Ok(c.clone());
        }
        if let Some(c) = tuned_select(t, policy, r, bucket) {
            memo().write().unwrap_or_else(|e| e.into_inner()).insert(memo_key, c.clone());
            return Ok(c);
        }
    }
    fixed_select(t, policy, r)
}

fn tuned_select(t: &Target, policy: &Policy, r: &Request, bucket: usize) -> Option<Choice> {
    let all = eligible(t, policy, r);
    if policy.select == Select::Measured
        && let Some(suffix) = measured_pick(&pick_key(t, policy, r, bucket, &eligible(t, policy, &tuned_request(r, bucket))))
        && let Some(c) = all.iter().find(|c| pick_suffix(r, &c.name) == suffix)
    {
        return Some(c.clone());
    }
    formula_pick(t, policy, r, all)
}

fn fixed_select(t: &Target, policy: &Policy, r: &Request) -> Result<Choice, GemmError> {
    let tuning = &policy.tuning;
    let auto = tuning.tile == TileChoice::Auto;
    let variant = variant_for(t, tuning, r.linear, r.shape.n, r.tokens);
    let suffix = variant.suffix();
    let head = r.linear.ends_with("head");
    let huge = policy.fp8_weights.is_some() && r.weight == WeightFormat::Fp8 && auto && variant == Variant::Big && r.tokens > FP8_HUGE_MIN_TOKENS;
    let tile = tuning.tile(variant);
    let act_quant = !head && variant != Variant::Tiny;
    let fp8_act = policy.fp8_act && policy.fp8_weights.is_some() && t.has(Feature::Fp8Mma);
    let fp4_act = policy.fp4_act && t.has(Feature::BlockScaledFp4);
    let mma = t.has(Feature::Mma16816);
    let f8b = auto && mma && r.tokens <= BATCH_MAX_TOKENS && BATCH_LINEARS.contains(&r.linear);
    let ggr = auto && mma && r.tokens <= GGB_MIN_TOKENS && (GGB_LINEARS.contains(&r.linear) || r.linear == "lm_head");
    let ggv = ggr && r.tokens == 1 && r.shape.k.is_multiple_of(GGML_SUPER_BLOCK) && r.shape.k <= GGML_GEMV_MAX_K && r.shape.n.is_multiple_of(ggml_gemv_rows(r.shape.n));
    let f4b = auto && mma && r.tokens <= BATCH_MAX_TOKENS && (!head || r.linear == "mtp_head");
    let plain = |name: String, path: GemmPath, tile: Tile, kernel: Option<KernelInstance>| Choice { name, quant: None, reduce: None, tile, path, decoder: decoder_for(path, r.weight), kernel };
    if auto && mma && r.linear == "lin_ba" && r.tokens <= BATCH_MAX_TOKENS && r.weight == WeightFormat::Bf16 {
        return Ok(plain("lin_ba_rows".to_string(), GemmPath::Rows, tile, None));
    }
    Ok(match r.weight {
        WeightFormat::Fp8 if act_quant && fp8_act => {
            let scale = policy.fp8_weights.unwrap_or(Fp8Scale::Block);
            let (name, tile) = if huge { (format!("{}_f8_huge", r.linear), tuning.tile(Variant::Huge)) } else { (format!("{}_f8{suffix}", r.linear), tile) };
            let k = KernelInstance::fp8_act(t, &name, r.shape, tile, scale)?;
            let quant = match scale {
                Fp8Scale::Block => "quant_rows_fp8",
                Fp8Scale::Channel => "quant_rows_fp8_token",
            };
            Choice { quant: Some(quant), ..plain(name, GemmPath::F8a, tile, Some(k)) }
        }
        WeightFormat::Fp4 if act_quant && fp4_act => {
            let variant = skinny_variant(r, tuning).unwrap_or_else(|| fp4_variant(t, tuning, r, variant));
            let tile = tuning.fp4_tile(variant);
            let name = format!("{}_f4a{}", r.linear, variant.suffix());
            let k = if Variant::FP4_TMA.contains(&variant) { KernelInstance::fp4_act_tma(t, &name, r.shape, tile, tuning)? } else { KernelInstance::fp4_act(t, &name, r.shape, tile, tuning)? };
            Choice { quant: Some("quant_rows_fp4"), ..plain(name, GemmPath::F4a, tile, Some(k)) }
        }
        WeightFormat::Fp8 if f8b => {
            let name = format!("{}_f8b{}", r.linear, batch_suffix(r.tokens));
            let k = KernelInstance::batch(t, &name, r.shape, WeightFormat::Fp8, r.tokens, r.split, tuning)?;
            Choice { reduce: Some(format!("{}_f8b_reduce", r.linear)), ..plain(name, GemmPath::F8b, tile, Some(k)) }
        }
        WeightFormat::Mxfp8 if f8b => {
            let name = format!("{}_mx8b{}", r.linear, batch_suffix(r.tokens));
            let k = KernelInstance::batch(t, &name, r.shape, WeightFormat::Mxfp8, r.tokens, r.split, tuning)?;
            Choice { reduce: Some(format!("{}_mx8b_reduce", r.linear)), ..plain(name, GemmPath::F8b, tile, Some(k)) }
        }
        WeightFormat::Fp4 if f4b => {
            let name = format!("{}_f4b{}", r.linear, batch_suffix(r.tokens));
            let k = KernelInstance::batch(t, &name, r.shape, WeightFormat::Fp4, r.tokens, r.split, tuning)?;
            Choice { reduce: Some(format!("{}_f4b_reduce", r.linear)), ..plain(name, GemmPath::F4b, tile, Some(k)) }
        }
        WeightFormat::Fp4 => {
            let name = format!("{}_f4w{suffix}", r.linear);
            let k = KernelInstance::gemm(t, &name, r.shape, WeightFormat::Fp4, tile, true, false)?;
            plain(name, GemmPath::F4w, tile, Some(k))
        }
        WeightFormat::Ggml if ggv => {
            let name = format!("{}_ggv", r.linear);
            let k = KernelInstance::ggml_gemv(t, &name, r.shape, r.split)?;
            plain(name, GemmPath::Ggv, tile, Some(k))
        }
        WeightFormat::Ggml if ggr => {
            let name = format!("{}_ggr{}", r.linear, ggr_suffix(r.tokens));
            let k = KernelInstance::ggml_batch(t, &name, r.shape, r.tokens, r.split)?;
            Choice { reduce: Some(format!("{}_ggr_reduce", r.linear)), ..plain(name, GemmPath::Ggr, tile, Some(k)) }
        }
        WeightFormat::Ggml if r.tokens > GGB_MIN_TOKENS && GGB_LINEARS.contains(&r.linear) => {
            let name = format!("{}_ggb{suffix}", r.linear);
            let k = KernelInstance::gemm(t, &name, r.shape, WeightFormat::Bf16, tile, r.split, true)?;
            Choice { quant: Some("gg_dequant_bf16"), ..plain(name, GemmPath::Ggb, tile, Some(k)) }
        }
        WeightFormat::Affine(_) => {
            let name = format!("{}_mma{suffix}", r.linear);
            let tile = tuning.mma_tile(t, variant, WeightFormat::Bf16, r.shape.n);
            let k = KernelInstance::gemm(t, &name, r.shape, WeightFormat::Bf16, tile, r.split, false)?;
            Choice { quant: Some("affine_dequant_bf16"), ..plain(name, GemmPath::Affb, tile, Some(k)) }
        }
        w => {
            let stem = tile_stem(policy, w, r.linear);
            let name = format!("{}_{stem}{suffix}", r.linear);
            let tile = tuning.mma_tile(t, variant, w, r.shape.n);
            let k = KernelInstance::gemm(t, &name, r.shape, w, tile, r.split, false)?;
            plain(name, GemmPath::Mma, tile, Some(k))
        }
    })
}
