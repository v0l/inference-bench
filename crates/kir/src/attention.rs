use crate::{Feature, Language, Target, fnv};
use std::fmt::{self, Write as _};

pub const PAGE: usize = 16;
pub const FP8_MAX: f32 = 448.0;
pub const DECODE_MAX_SPLITS: usize = 64;
pub const DECODE_STEP_SPLITS: usize = 256;
pub const DECODE_COMBINE_WARPS: usize = 8;
pub const DECODE_COMBINE_DIMS: usize = 64;
pub const DECODE_FRAGMENT_REGS: usize = 64;

pub fn decode_combine_grid(head_dim: usize) -> (usize, usize) {
    (head_dim.div_ceil(DECODE_COMBINE_DIMS), 32 * DECODE_COMBINE_WARPS)
}
pub const DECODE_CHUNK: usize = 256;
pub const DECODE_KEYS: usize = 16;
pub const DECODE_STAGES: usize = 2;
pub const DECODE_MAX_QLEN: usize = 4;
pub const FLASH_ROWS: usize = 128;
pub const FLASH_ROWS_SMALL: usize = 64;
pub const SPLIT_BLOCK: u32 = 128;

#[derive(Clone, Debug, PartialEq)]
pub struct RopeShape {
    pub rotary_dim: usize,
    pub theta: f64,
    pub kind: u32,
    pub factor: f64,
    pub low: f64,
    pub high: f64,
    pub original: f64,
    pub mscale: f64,
    pub freq_factors: Vec<f64>,
    pub mrope: Option<MropeShape>,
    pub interleaved: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MropeShape {
    pub section: [usize; 3],
    pub interleaved: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AttentionShape {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub qkv_row: usize,
    pub output_gate: bool,
    pub qk_norm: bool,
    pub qk_norm_unit: bool,
    pub eps: f64,
    pub rope: RopeShape,
    pub kv_layers: usize,
    pub kv_planes: usize,
    pub kv_fp8: bool,
    pub kv_f16_layers: usize,
    pub query_scale: f64,
    pub softcap: f64,
    pub local_theta: f64,
    pub local_rope: Vec<bool>,
    pub bidirectional: bool,
    pub nope: Vec<bool>,
}

impl AttentionShape {
    pub fn group(&self) -> usize {
        self.heads / self.kv_heads
    }

    pub fn flash_keys(&self) -> usize {
        flash_keys(self.head_dim, self.kv_planes)
    }

    pub fn flash_stages(&self) -> usize {
        flash_stages(self.head_dim, self.kv_planes)
    }

    pub fn flash_warps(&self) -> usize {
        flash_rows(self.head_dim, self.kv_planes) / 16
    }

    pub fn flash_smem(&self) -> usize {
        let kv = self.flash_stages() * 2 * self.kv_planes * self.flash_keys() * self.head_dim * 2;
        let scales = if self.kv_fp8 { self.flash_stages() * 2 * self.flash_keys() * 4 } else { 0 };
        kv.max(flash_rows(self.head_dim, self.kv_planes) * self.head_dim * 2) + scales
    }

    pub fn legacy_flash_smem(&self) -> usize {
        ((16 + 32) * (self.head_dim + 1) + 32 * self.head_dim + 16 * 33) * 4
    }

    pub fn decode_smem(&self) -> usize {
        self.decode_kv_smem() + self.decode_reduce_smem()
    }

    pub fn decode_kv_smem(&self) -> usize {
        let raw_layers = DECODE_STAGES * 2 * self.kv_planes * DECODE_KEYS * self.head_dim * 2;
        if !self.kv_fp8 {
            return raw_layers;
        }
        let quantised = DECODE_STAGES * 2 * DECODE_KEYS * (self.head_dim + 4);
        if self.kv_f16_layers > 0 { quantised.max(raw_layers) } else { quantised }
    }

    pub fn decode_reduce_smem(&self) -> usize {
        let ds = self.decode_dim_split();
        if ds == 1 { 0 } else { self.decode_max_warps() * ds * DECODE_KEYS * 16 * 4 }
    }

    pub fn decode_dim_split(&self) -> usize {
        decode_dim_split(self.head_dim)
    }

    pub fn decode_threads(&self, qlen: usize) -> usize {
        decode_threads(self.group(), self.head_dim, qlen)
    }

    pub fn decode_warps(&self, qlen: usize) -> usize {
        decode_warps(self.group(), qlen)
    }

    pub fn decode_max_warps(&self) -> usize {
        self.decode_warps(DECODE_MAX_QLEN)
    }
}

pub fn decode_warps(group: usize, qlen: usize) -> usize {
    (group * qlen).div_ceil(16)
}

pub fn decode_dim_split(head_dim: usize) -> usize {
    let (kb, nb) = (head_dim / 16, head_dim / 8);
    let fragment_regs = |d: usize| (2 * kb * 4 + nb * 4) / d;
    [1, 2, 4, 8].into_iter().find(|&d| kb % d == 0 && (nb / 2) % d == 0 && fragment_regs(d) <= DECODE_FRAGMENT_REGS).unwrap_or(1)
}

pub fn decode_threads(group: usize, head_dim: usize, qlen: usize) -> usize {
    32 * decode_warps(group, qlen) * decode_dim_split(head_dim)
}

pub fn flash_rows(head_dim: usize, kv_planes: usize) -> usize {
    if head_dim <= 128 && kv_planes == 1 { FLASH_ROWS_SMALL } else { FLASH_ROWS }
}

pub fn flash_keys(head_dim: usize, kv_planes: usize) -> usize {
    if head_dim > 128 && kv_planes == 2 { 16 } else { 32 }
}

pub fn flash_stages(head_dim: usize, kv_planes: usize) -> usize {
    if head_dim > 128 && kv_planes == 1 { 3 } else { 2 }
}

pub fn decode_splits(max_ctx: usize) -> usize {
    max_ctx.div_ceil(DECODE_CHUNK_MIN).clamp(1, DECODE_MAX_SPLITS)
}

pub fn decode_step_splits(max_ctx: usize) -> usize {
    max_ctx.div_ceil(DECODE_CHUNK_MIN).clamp(1, DECODE_STEP_SPLITS)
}

pub const DECODE_CHUNK_MIN: usize = DECODE_STAGES * DECODE_KEYS;
const REGISTER_FILE: usize = 65536;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeGrid {
    pub kv_heads: usize,
    pub splits: usize,
    pub wave: usize,
}

impl DecodeGrid {
    pub fn chunk(&self, len: usize, groups: usize) -> usize {
        let blocks = |c: usize| self.kv_heads * groups * len.div_ceil(c);
        let mut c = DECODE_CHUNK_MIN;
        while c * self.splits < len || (c < DECODE_CHUNK && blocks(c) > self.wave) {
            c <<= 1;
        }
        c
    }
}

impl AttentionShape {
    pub fn decode_blocks_per_sm(&self, t: &Target) -> usize {
        let by_smem = t.smem_per_sm() as usize / (self.decode_smem() + t.smem_reserved_per_block() as usize);
        let bound = 32 * self.decode_max_warps() * self.decode_dim_split();
        let regs = (REGISTER_FILE / bound).min(t.max_regs.min(255) as usize);
        let by_regs = REGISTER_FILE / (regs * self.decode_threads(1));
        by_smem.min(by_regs).max(1)
    }

    pub fn decode_wave(&self, t: &Target) -> usize {
        (t.sm_count as usize * self.decode_blocks_per_sm(t)).max(1)
    }

    pub fn decode_grid(&self, t: &Target, max_ctx: usize) -> DecodeGrid {
        DecodeGrid { kv_heads: self.kv_heads, splits: decode_splits(max_ctx), wave: self.decode_wave(t) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    RopeKv,
    SplitDecode,
    FlashLegacy,
    FlashMma,
    GroupedDecode,
    FlashSimdgroup,
}

impl Family {
    pub const ALL: [Family; 5] = [Family::RopeKv, Family::SplitDecode, Family::FlashLegacy, Family::FlashMma, Family::GroupedDecode];

    pub fn block(self) -> &'static str {
        match self {
            Family::RopeKv => "RopeKvWrite",
            Family::SplitDecode => "SplitDecode",
            Family::FlashLegacy => "FlashScalar",
            Family::FlashMma => "FlashMma",
            Family::GroupedDecode => "GroupedDecodeMma",
            Family::FlashSimdgroup => "FlashSimdgroup",
        }
    }

    pub fn kernels(self) -> &'static [&'static str] {
        match self {
            Family::RopeKv => &["qk_norm_rope", "kv_norm_rope"],
            Family::SplitDecode => &["attention_split", "attention_reduce"],
            Family::FlashLegacy => &["flash_attention"],
            Family::FlashMma => &["flash_mma"],
            Family::GroupedDecode => &["batch_decode_attention", "batch_decode_combine", "decode_step_combine"],
            Family::FlashSimdgroup => &["flash_prefill"],
        }
    }

    pub fn needs(self) -> &'static [Feature] {
        match self {
            Family::RopeKv | Family::FlashLegacy => &[Feature::WarpShuffle],
            Family::SplitDecode => &[Feature::WarpShuffle],
            Family::FlashMma | Family::GroupedDecode => &[Feature::Mma16816, Feature::CpAsync],
            Family::FlashSimdgroup => &[Feature::SimdgroupMatrix],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AttentionKernel {
    pub family: Family,
    pub target: Target,
    pub shape: AttentionShape,
    pub threads: u32,
    pub smem_bytes: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionError(pub String);

impl fmt::Display for AttentionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AttentionError {}

impl AttentionKernel {
    pub fn new(t: &Target, family: Family, shape: AttentionShape) -> Result<AttentionKernel, AttentionError> {
        let (threads, smem_bytes) = match family {
            Family::RopeKv => (shape.head_dim.max(32) as u32, 0),
            Family::SplitDecode => (SPLIT_BLOCK, 0),
            Family::FlashLegacy => (128, shape.legacy_flash_smem() as u32),
            Family::FlashMma => (32 * shape.flash_warps() as u32, shape.flash_smem() as u32),
            Family::GroupedDecode => (shape.decode_threads(DECODE_MAX_QLEN) as u32, shape.decode_smem() as u32),
            Family::FlashSimdgroup => crate::msl_flash::geometry(shape.head_dim),
        };
        let k = AttentionKernel { family, target: *t, shape: shape.clone(), threads, smem_bytes };
        k.validate()?;
        Ok(k)
    }

    pub fn set(t: &Target, shape: AttentionShape) -> Result<Vec<AttentionKernel>, AttentionError> {
        Family::ALL.iter().map(|&f| AttentionKernel::new(t, f, shape.clone())).collect()
    }

    pub fn validate(&self) -> Result<(), AttentionError> {
        let t = &self.target;
        let bad = |s: String| Err(AttentionError(format!("{}: {s}", self.family.block())));
        t.check_msl(self.family.block(), self.threads, self.smem_bytes, self.family.needs()).map_err(AttentionError)?;
        let wanted = if self.family == Family::FlashSimdgroup { Language::Msl } else { Language::Cuda };
        if t.language != wanted {
            return bad(format!("has no {:?} lowering", t.language));
        }
        for &f in self.family.needs() {
            if !t.has(f) {
                return bad(format!("needs {f:?}, which the target lacks"));
            }
        }
        if self.threads > t.max_threads {
            return bad(format!("{} threads exceed the target maximum {}", self.threads, t.max_threads));
        }
        if self.smem_bytes > t.smem_limit {
            return bad(format!("needs {} bytes of shared memory, the target allows {}", self.smem_bytes, t.smem_limit));
        }
        let s = &self.shape;
        if s.kv_heads == 0 || !s.heads.is_multiple_of(s.kv_heads) {
            return bad("heads must be a multiple of kv_heads".into());
        }
        if self.family == Family::FlashSimdgroup {
            if !s.head_dim.is_multiple_of(8) || s.head_dim > crate::msl_flash::MAX_HEAD_DIM || s.head_dim == 0 {
                return bad(format!("head_dim {} must be a multiple of 8 and at most {}", s.head_dim, crate::msl_flash::MAX_HEAD_DIM));
            }
        } else if !s.head_dim.is_multiple_of(16) || s.head_dim > if self.family == Family::RopeKv { 1024 } else { 256 } {
            return bad(format!("head_dim {} must be a multiple of 16 and at most {}", s.head_dim, if self.family == Family::RopeKv { 1024 } else { 256 }));
        }
        if s.kv_planes != 1 && s.kv_planes != 2 {
            return bad("kv planes must be 1 or 2".into());
        }
        if s.kv_fp8 && s.kv_planes != 1 {
            return bad("fp8 KV needs a single plane".into());
        }
        Ok(())
    }

    pub fn describe(&self) -> String {
        format!("{}\nattention {} threads={} smem={}\n  {:?}", self.target.describe(), self.family.block(), self.threads, self.smem_bytes, self.shape)
    }

    pub fn hash(&self) -> String {
        fnv(self.describe().bytes())
    }
}

pub fn attention_hash(kernels: &[AttentionKernel]) -> String {
    fnv(kernels.iter().flat_map(|k| k.hash().into_bytes().into_iter().chain(std::iter::once(0))))
}

pub(crate) fn constants(s: &AttentionShape, families: &[Family], t: &Target) -> String {
    let mut o = String::new();
    let f = |v: f64| format!("{v:e}f");
    let r = &s.rope;
    let m = r.mrope;
    let _ = writeln!(o, "constexpr int ROT = {};", r.rotary_dim);
    let _ = writeln!(o, "constexpr int ROT_HALF = ROT / 2;");
    let _ = writeln!(o, "constexpr bool QK_NORM = {};", s.qk_norm);
    let _ = writeln!(o, "constexpr bool QK_NORM_UNIT = {};", s.qk_norm_unit);
    let _ = writeln!(o, "constexpr bool ROPE_PAIRS = {};", r.interleaved);
    let local: Vec<String> = s.local_rope.iter().map(|b| b.to_string()).collect();
    let _ = writeln!(o, "constexpr bool LOCAL_ROPE[] = {{ {} }};", if local.is_empty() { "false".into() } else { local.join(", ") });
    let nope: Vec<String> = s.nope.iter().map(|b| b.to_string()).collect();
    let _ = writeln!(o, "constexpr bool NOPE[] = {{ {} }};", if nope.is_empty() { "false".into() } else { nope.join(", ") });
    let _ = writeln!(o, "constexpr float LOCAL_THETA = {};", f(s.local_theta));
    let _ = writeln!(o, "constexpr float QUERY_SCALE = {};", f(s.query_scale));
    let _ = writeln!(o, "constexpr bool BIDI = {};", s.bidirectional);
    let _ = writeln!(o, "constexpr float SOFTCAP = {};", f(s.softcap));
    let _ = writeln!(o, "constexpr float THETA = {};", f(r.theta));
    let _ = writeln!(o, "constexpr int ROPE_KIND = {};", r.kind);
    let _ = writeln!(o, "constexpr bool MROPE = {};", m.is_some());
    let _ = writeln!(o, "constexpr bool MROPE_INTERLEAVED = {};", m.is_some_and(|m| m.interleaved));
    for i in 0..3 {
        let _ = writeln!(o, "constexpr int MROPE_S{i} = {};", m.map_or(0, |m| m.section[i]));
    }
    let _ = writeln!(o, "constexpr float ROPE_FACTOR = {};", f(r.factor));
    let _ = writeln!(o, "constexpr float ROPE_LOW_FREQ = {};", f(r.low));
    let _ = writeln!(o, "constexpr float ROPE_HIGH_FREQ = {};", f(r.high));
    let _ = writeln!(o, "constexpr float ROPE_ORIG_POS = {};", f(r.original));
    let factors: Vec<String> = r.freq_factors.iter().map(|v| f(*v)).collect();
    let _ = writeln!(o, "constexpr float ROPE_FREQ_FACTORS[] = {{ {} }};", if factors.is_empty() { "1.0f".into() } else { factors.join(", ") });
    let _ = writeln!(o, "constexpr float ROPE_MSCALE = {};", f(r.mscale));
    let _ = writeln!(o, "constexpr int PAGE = {PAGE};");
    let _ = writeln!(o, "constexpr int ATTN_LAYERS = {};", s.kv_layers.max(1));
    let _ = writeln!(o, "constexpr int KV_PLANES = {};", s.kv_planes);
    let _ = writeln!(o, "constexpr bool KV_FP8 = {};", s.kv_fp8);
    let _ = writeln!(o, "constexpr int KV_F16_LAYERS = {};", if s.kv_fp8 { s.kv_f16_layers.min(s.kv_layers) } else { 0 });
    if families.contains(&Family::FlashMma) {
        let _ = writeln!(o, "constexpr int FM_WARPS = {};", s.flash_warps());
        let _ = writeln!(o, "constexpr int FM_BQ = 16 * FM_WARPS;");
        let _ = writeln!(o, "constexpr int FM_BK = {};", s.flash_keys());
        let _ = writeln!(o, "constexpr int FM_STAGES = {};", s.flash_stages());
        let _ = writeln!(o, "constexpr int FM_KB = HEAD_DIM / 16;");
        let _ = writeln!(o, "constexpr int FM_NB = HEAD_DIM / 8;");
        let _ = writeln!(o, "constexpr int FM_SMEM = {};", s.flash_smem());
    }
    if families.contains(&Family::GroupedDecode) {
        let _ = writeln!(o, "constexpr int DM_BK = {DECODE_KEYS};");
        let _ = writeln!(o, "constexpr int DM_STAGES = {DECODE_STAGES};");
        let _ = writeln!(o, "constexpr int DM_CHUNK = {DECODE_CHUNK};");
        let _ = writeln!(o, "constexpr int DM_CHUNK_MIN = {DECODE_CHUNK_MIN};");
        let _ = writeln!(o, "constexpr int DM_WAVE = {};", s.decode_wave(t));
        let _ = writeln!(o, "constexpr bool DM_SPLIT = true;");
        let _ = writeln!(o, "constexpr int DM_MAX_WARPS = {};", s.decode_max_warps());
        let _ = writeln!(o, "constexpr int DM_DSPLIT = {};", s.decode_dim_split());
        let _ = writeln!(o, "constexpr int DM_KV_SMEM = {};", s.decode_kv_smem());
        let _ = writeln!(o, "constexpr int DM_MAX_SPLITS = {};", DECODE_MAX_SPLITS.max(DECODE_STEP_SPLITS));
        let _ = writeln!(o, "constexpr int DC_WARPS = {DECODE_COMBINE_WARPS};");
        let _ = writeln!(o, "constexpr int DC_DIMS = {DECODE_COMBINE_DIMS};");
    }
    o
}
