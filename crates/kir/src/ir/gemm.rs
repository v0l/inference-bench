use super::gemv::{self, FRAG, S, SG, W, XH, XL};
use super::lift::{self, Bufs};
use super::{Access, Axis, Buffer, By, Dim, Form, Grid, Ix, Kernel, Owner, ReduceOp, Region, Role, Schedule, Scope, Space, Stage, Via, reg};
use crate::compose::Stage as Light;
use crate::expr::Expr;
use crate::gemm::{BATCH_KC, F4A_TMA_MAX_STAGES, F4W_BK, FP4_GROUP, FP8_BLOCK, Fp4Pipe, Fp8Scale, Q8_GROUP, Tile, WeightFormat};
use crate::heavy::{ACC, Family};
use crate::{Feature, Language, Target};

pub const XQ: &str = "xq";
pub const XS: &str = "xs_q";
pub const XG: &str = "xg";
pub const X: &str = "x";
pub const ATOM_K: u64 = 16;
pub const SPLITS: &str = "splits";
pub const TOKENS: &str = "tokens";
pub const DEQUANT_TILE: u64 = crate::gemm::DEQUANT_TILE as u64;
const TMA_PRODUCER_WARPS: u32 = crate::gemm::F4A_PRODUCER_THREADS / 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Planes { split: bool },
    Quant { form: Form, scale: ActScale },
    F32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActScale {
    Group(u64),
    Token,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WScale {
    None,
    Group(u64),
    Channel,
    Fp4(u64),
    E8m0(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Geo {
    Tile { tile: Tile, bk: u64, token_major: bool },
    Rows { rows: u64, warps: u32, tokens: u64, kc: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feed {
    Staged,
    Streamed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Copy {
    Async,
    Tma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Depth {
    pub want: u32,
    pub floor: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    pub name: String,
    pub n: u64,
    pub k: u64,
    pub tokens: u64,
    pub weight: Form,
    pub scales: WScale,
    pub act: Act,
    pub geo: Geo,
    pub feed: Feed,
    pub decode_in_load: bool,
    pub copy: Copy,
    pub depth: Depth,
    pub staged_form: Option<Form>,
    pub fold: u64,
    pub epilogue: Vec<Light>,
}

fn wscale(wf: WeightFormat) -> WScale {
    match wf {
        WeightFormat::Q8 => WScale::Group(Q8_GROUP as u64),
        WeightFormat::Fp8 => WScale::Group(FP8_BLOCK as u64),
        WeightFormat::Mxfp8 => WScale::E8m0(crate::gemm::MXFP8_GROUP as u64),
        WeightFormat::Fp4 => WScale::Fp4(FP4_GROUP as u64),
        WeightFormat::Affine(a) => WScale::Group(a.group as u64),
        WeightFormat::Bf16 | WeightFormat::Ggml => WScale::None,
    }
}

fn act_fp8(scale: Fp8Scale) -> Act {
    let scale = match scale {
        Fp8Scale::Block => ActScale::Group(FP8_BLOCK as u64),
        Fp8Scale::Channel => ActScale::Token,
    };
    Act::Quant { form: Form::Fp8 { block: FP8_BLOCK as u64 }, scale }
}

fn act_fp4() -> Act {
    Act::Quant { form: Form::Fp4 { group: FP4_GROUP as u64 }, scale: ActScale::Group(FP4_GROUP as u64) }
}

pub fn fold(t: &Target, tile: Tile, k: usize, wf: WeightFormat) -> u64 {
    let _ = t;
    (match wf {
        WeightFormat::Q8 => Q8_GROUP,
        WeightFormat::Affine(a) => a.group as usize,
        WeightFormat::Fp4 => F4W_BK,
        WeightFormat::Fp8 | WeightFormat::Mxfp8 if tile.bm == Tile::TINY.bm => FP8_BLOCK,
        WeightFormat::Fp8 | WeightFormat::Mxfp8 => 64,
        WeightFormat::Bf16 | WeightFormat::Ggml if tile.bm == Tile::TINY.bm && k.is_multiple_of(FP8_BLOCK) => FP8_BLOCK,
        WeightFormat::Bf16 | WeightFormat::Ggml => crate::gemm::BF16_FOLD_K,
    }) as u64
}

#[allow(clippy::too_many_arguments)]
pub fn tile_rule(name: &str, t: &Target, n: u64, k: u64, wf: WeightFormat, tile: Tile, split: bool, token_major: bool, epilogue: &[Light]) -> Result<Rule, String> {
    let weight = gemv::format(wf);
    if t.language == Language::Wgsl {
        let t16 = DEQUANT_TILE as usize;
        let tile = Tile { bm: t16, bn: t16, wm: 1, wn: 1 };
        return Ok(Rule {
            name: name.to_string(),
            n,
            k,
            tokens: tile.bm as u64,
            weight,
            scales: wscale(wf),
            act: Act::F32,
            geo: Geo::Tile { tile, bk: DEQUANT_TILE, token_major },
            feed: Feed::Staged,
            decode_in_load: true,
            copy: Copy::Async,
            depth: Depth { want: 1, floor: 1 },
            staged_form: Some(Form::F16),
            fold: DEQUANT_TILE,
            epilogue: epilogue.to_vec(),
        });
    }
    let bk = fold(t, tile, k as usize, wf);
    let rule = |bk: u64, want: u32, fold: u64| Rule {
        name: name.to_string(),
        n,
        k,
        tokens: tile.bm as u64,
        weight,
        scales: wscale(wf),
        act: Act::Planes { split },
        geo: Geo::Tile { tile, bk, token_major },
        feed: Feed::Staged,
        decode_in_load: wf == WeightFormat::Ggml,
        copy: Copy::Async,
        depth: Depth { want, floor: 2 },
        staged_form: None,
        fold,
        epilogue: epilogue.to_vec(),
    };
    let wide_bk = crate::gemm::WIDE_BK as u64;
    let wide = wf == WeightFormat::Bf16
        && bk == crate::gemm::BF16_FOLD_K as u64
        && tile.bm > Tile::TINY.bm
        && tile.bn > tile.bm
        && k.is_multiple_of(wide_bk)
        && 2 * stage_bytes(&rule(wide_bk, 1, bk), t)? <= t.smem_limit as u64;
    Ok(match wf {
        WeightFormat::Fp4 => rule(bk, crate::gemm::FP4_STAGES as u32, bk),
        _ if wide => rule(wide_bk, crate::gemm::WIDE_STAGES as u32, bk),
        _ => rule(bk, 2, bk),
    })
}

pub fn fp8_act_rule(name: &str, n: u64, k: u64, tile: Tile, scale: Fp8Scale, epilogue: &[Light]) -> Rule {
    let scales = match scale {
        Fp8Scale::Block => WScale::Group(FP8_BLOCK as u64),
        Fp8Scale::Channel => WScale::Channel,
    };
    let stages = crate::gemm::FP8_ACT_STAGES as u32;
    Rule {
        name: name.to_string(),
        n,
        k,
        tokens: tile.bm as u64,
        weight: Form::Fp8 { block: FP8_BLOCK as u64 },
        scales,
        act: act_fp8(scale),
        geo: Geo::Tile { tile, bk: FP8_BLOCK as u64, token_major: false },
        feed: Feed::Staged,
        decode_in_load: false,
        copy: Copy::Async,
        depth: Depth { want: stages, floor: stages },
        staged_form: None,
        fold: FP8_BLOCK as u64,
        epilogue: epilogue.to_vec(),
    }
}

pub fn fp4_act_rule(name: &str, n: u64, k: u64, tile: Tile, pipe: Fp4Pipe, stages: Option<usize>, epilogue: &[Light]) -> Rule {
    let (copy, depth) = match pipe {
        Fp4Pipe::Tma => (Copy::Tma, Depth { want: stages.map_or(F4A_TMA_MAX_STAGES, |c| c.min(F4A_TMA_MAX_STAGES)) as u32, floor: 0 }),
        Fp4Pipe::CpAsync => {
            let want = stages.unwrap_or(if tile.bm <= Tile::SKINNY.bm { crate::gemm::F4A_SKINNY_STAGES } else { crate::gemm::F4A_STAGES });
            (Copy::Async, Depth { want: want as u32, floor: 2 })
        }
    };
    Rule {
        name: name.to_string(),
        n,
        k,
        tokens: tile.bm as u64,
        weight: Form::Fp4 { group: FP4_GROUP as u64 },
        scales: WScale::Fp4(FP4_GROUP as u64),
        act: act_fp4(),
        geo: Geo::Tile { tile, bk: crate::gemm::F4A_BK as u64, token_major: false },
        feed: Feed::Staged,
        decode_in_load: false,
        copy,
        depth,
        staged_form: None,
        fold: crate::gemm::F4A_BK as u64,
        epilogue: epilogue.to_vec(),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rows_rule(name: &str, n: u64, k: u64, weight: WeightFormat, act: Act, rows: u64, warps: u32, tokens: u64, depth: u32, feed: Feed, epilogue: &[Light]) -> Rule {
    Rule {
        name: name.to_string(),
        n,
        k,
        tokens,
        weight: gemv::format(weight),
        scales: wscale(weight),
        act,
        geo: Geo::Rows { rows, warps, tokens, kc: BATCH_KC as u64 },
        feed,
        decode_in_load: false,
        copy: Copy::Async,
        depth: Depth { want: depth, floor: depth },
        staged_form: None,
        fold: BATCH_KC as u64,
        epilogue: epilogue.to_vec(),
    }
}

pub fn batch_rule(name: &str, n: u64, k: u64, wf: WeightFormat, batch: crate::gemm::BatchShape, split: bool, epilogue: &[Light]) -> Rule {
    rows_rule(name, n, k, wf, Act::Planes { split }, batch.rows() as u64, batch.warps as u32, batch.tokens as u64, batch.stages as u32, Feed::Staged, epilogue)
}

pub fn swap_rule(name: &str, n: u64, k: u64, wf: WeightFormat, scale: Option<Fp8Scale>, swap: crate::gemm::SwapShape, epilogue: &[Light]) -> Rule {
    let act = if wf == WeightFormat::Fp4 { act_fp4() } else { act_fp8(scale.unwrap_or(Fp8Scale::Block)) };
    let mut r = rows_rule(name, n, k, wf, act, swap.rows() as u64, swap.warps as u32, swap.tokens as u64, swap.depth as u32, Feed::Streamed, epilogue);
    if scale == Some(Fp8Scale::Channel) {
        r.scales = WScale::Channel;
    }
    r
}

pub fn for_family(name: &str, family: Family, t: &Target, n: usize, k: usize, tile: Option<Tile>, epilogue: &[Light]) -> Result<Rule, String> {
    let need = || tile.ok_or_else(|| format!("{name}: family {family:?} needs a tile"));
    let (n, kk) = (n as u64, k as u64);
    Ok(match family {
        Family::Tile { wf, split, token_major } => tile_rule(name, t, n, kk, wf, need()?, split, token_major, epilogue)?,
        Family::Fp8Act { scale } => fp8_act_rule(name, n, kk, need()?, scale, epilogue),
        Family::Fp4Act { stages, pipe } => fp4_act_rule(name, n, kk, need()?, pipe, Some(stages), epilogue),
        Family::Batch { wf, batch, split, .. } => batch_rule(name, n, kk, wf, batch, split, epilogue),
        Family::GgmlBatch { tokens, split } => batch_rule(name, n, kk, WeightFormat::Ggml, crate::gemm::BatchShape::for_ggml(tokens), split, epilogue),
        Family::Swap { wf, scale, tokens } => swap_rule(name, n, kk, wf, scale, crate::gemm::SwapShape::for_tokens(tokens), epilogue),
        Family::BatchReduce { wf } => {
            let batch = crate::gemm::BatchShape::for_tokens(crate::gemm::BATCH_VARIANTS[0]);
            let act = if wf == WeightFormat::Ggml { Act::Planes { split: false } } else { Act::Planes { split: true } };
            rows_rule(name, n, kk, wf, act, batch.rows() as u64, batch.warps as u32, batch.tokens as u64, batch.stages as u32, Feed::Staged, epilogue)
        }
        f => return Err(format!("{name}: family {f:?} has no gemm lowering rule")),
    })
}

fn pair_of(epilogue: &[Light], n: u64) -> Result<u64, String> {
    let d = lift::domain(epilogue, n)?;
    if d == 0 || !n.is_multiple_of(d) {
        return Err(format!("an epilogue over {d} values does not divide {n} columns"));
    }
    Ok(n / d)
}

pub fn bare(n: usize) -> Vec<Light> {
    crate::heavy::epilogue(crate::gemm::Epilogue::Store, false, n.max(1)).expect("the store epilogue spells for any width")
}

fn act_buffers(r: &Rule) -> Result<Vec<Buffer>, String> {
    let (m, k) = (r.tokens.max(1), r.k.max(1));
    let per = |g: u64| (k / g).max(1);
    Ok(match r.act {
        Act::Planes { split } => {
            let mut v = vec![Buffer::flat(XH, Space::Global, &[m, k], Form::Planes { split })?];
            if split {
                v.push(Buffer::flat(XL, Space::Global, &[m, k], Form::Planes { split })?);
            }
            v
        }
        Act::Quant { form, scale } => {
            let mut v = vec![Buffer::flat(XQ, Space::Global, &[m, k], form)?];
            match (form, scale) {
                (Form::Fp4 { group }, _) => {
                    v.push(Buffer::flat(XS, Space::Global, &[m, per(group)], Form::Fp8 { block: group })?);
                    v.push(Buffer::flat(XG, Space::Global, &[1], Form::F32)?);
                }
                (_, ActScale::Group(g)) => v.push(Buffer::flat(XS, Space::Global, &[m, per(g)], Form::F32)?),
                (_, ActScale::Token) => v.push(Buffer::flat(XS, Space::Global, &[m], Form::F32)?),
            }
            v
        }
        Act::F32 => vec![Buffer::flat(X, Space::Global, &[m, k], Form::F32)?],
    })
}

fn weight_buffers(r: &Rule) -> Result<Vec<Buffer>, String> {
    let (n, k) = (r.n.max(1), r.k.max(1));
    let per = |g: u64| (k / g).max(1);
    let mut v = vec![Buffer::flat(W, Space::Global, &[n, k], r.weight)?];
    match r.scales {
        WScale::None => {}
        WScale::Group(g) => v.push(Buffer::flat(S, Space::Global, &[n, per(g)], Form::F32)?),
        WScale::Channel => v.push(Buffer::flat(S, Space::Global, &[n], Form::F32)?),
        WScale::E8m0(g) => v.push(Buffer::flat(S, Space::Global, &[n, per(g)], Form::E8m0)?),
        WScale::Fp4(g) => {
            v.push(Buffer::flat(S, Space::Global, &[n, per(g)], Form::Fp8 { block: g })?);
            v.push(Buffer::flat(SG, Space::Global, &[1], Form::F32)?);
        }
    }
    Ok(v)
}

fn group_at(map: Ix, g: u64) -> Ix {
    map.over(g as i64)
}

fn act_read(r: &Rule, row: &Ix, kk: &Ix, width: u32, via: Via) -> Vec<Stage> {
    let at = || vec![row.clone(), kk.clone()];
    match r.act {
        Act::Planes { split } => {
            let mut v = vec![Stage::Load { dst: "h".into(), src: Access::wide(XH, at(), width), via }];
            if split {
                v.push(Stage::Load { dst: "l".into(), src: Access::wide(XL, at(), width), via });
                v.push(Stage::Map { dst: "xv".into(), expr: Expr::parse("h + l").expect("planes sum parses") });
            } else {
                v.push(Stage::Map { dst: "xv".into(), expr: Expr::parse("h").expect("plane parses") });
            }
            v
        }
        Act::Quant { form, scale } => {
            let scales = match scale {
                ActScale::Group(g) => vec![Access::new(XS, vec![row.clone(), group_at(kk.clone(), g)])],
                ActScale::Token => vec![Access::new(XS, vec![row.clone()])],
            };
            vec![Stage::Decode { dst: "xv".into(), src: Access::wide(XQ, at(), width), scales, format: form, via }]
        }
        Act::F32 => vec![Stage::Load { dst: "xv".into(), src: Access::wide(X, at(), width), via }],
    }
}

fn weight_read(r: &Rule, col: &Ix, kk: &Ix, width: u32, via: Via) -> Stage {
    let scales = match r.scales {
        WScale::None => Vec::new(),
        WScale::Group(g) | WScale::Fp4(g) | WScale::E8m0(g) => vec![Access::new(S, vec![col.clone(), group_at(kk.clone(), g)])],
        WScale::Channel => vec![Access::new(S, vec![col.clone()])],
    };
    Stage::Decode { dst: "wv".into(), src: Access::wide(W, vec![col.clone(), kk.clone()], width), scales, format: r.weight, via }
}

fn global_scale(r: &Rule) -> Vec<Stage> {
    let mut v = Vec::new();
    if matches!(r.scales, WScale::Fp4(_)) {
        v.push(Stage::Load { dst: "gs".into(), src: Access::new(SG, vec![Ix::lit(0)]), via: Via::Plain });
        let alpha = if matches!(r.act, Act::Quant { form: Form::Fp4 { .. }, .. }) {
            v.push(Stage::Load { dst: "gx".into(), src: Access::new(XG, vec![Ix::lit(0)]), via: Via::Plain });
            "acc * gs / gx"
        } else {
            "acc * gs"
        };
        v.push(Stage::Map { dst: "acc".into(), expr: Expr::parse(alpha).expect("scale parses") });
    }
    v
}

fn owned(var: &str, axis: &str, count: u64, body: Vec<Stage>) -> Stage {
    Stage::Loop { var: var.into(), axis: axis.into(), start: Ix::var("thread"), end: Ix::lit(count as i64), step: Ix::var("threads"), schedule: Schedule::Thread, owner: Owner::Thread, body }
}

fn store_form(dst: &str) -> Form {
    gemv::store_form(dst)
}

fn epilogue_buffers(stages: &[Light], tokens: u64, n: u64, domain: u64) -> Result<Vec<Buffer>, String> {
    let mut names: Vec<&str> = Vec::new();
    for s in stages {
        let n = match s {
            Light::TileLoad { src, .. } if src != ACC => src.as_str(),
            Light::TileStore { dst, .. } => dst.as_str(),
            _ => continue,
        };
        if !names.contains(&n) {
            names.push(n);
        }
    }
    names
        .into_iter()
        .map(|b| match b {
            crate::heavy::BIAS => Buffer::flat(b, Space::Global, &[n], Form::F32),
            _ => Buffer::flat(b, Space::Global, &[tokens, domain], store_form(b)),
        })
        .collect()
}

fn two_d(stages: Vec<Stage>, local_row: &Ix) -> Vec<Stage> {
    let n0 = Ix::var("n0");
    Stage::map_access(stages, &|a| {
        if a.buf == FRAG {
            let col = a.map[0].clone();
            Access { buf: ACC.into(), map: vec![local_row.clone(), col.minus(n0.clone())], width: a.width }
        } else if a.buf == crate::heavy::BIAS || a.map.len() != 1 {
            a
        } else {
            Access { map: std::iter::once(Ix::var("m")).chain(a.map).collect(), ..a }
        }
    })
    .into_iter()
    .map(|s| match s {
        Stage::Store { dst, value, form, .. } => Stage::Store { dst, value, form, by: By::All },
        s => s,
    })
    .collect()
}

fn epilogue_body(r: &Rule, pair: u64) -> Result<Vec<Stage>, String> {
    let local = Ix::var("m").minus(Ix::var("m0"));
    let mut stages = Vec::new();
    if needs_acc(&r.epilogue) {
        stages.push(Light::TileLoad { dst: ACC.into(), src: ACC.into(), tile: None, mat: Default::default() });
    }
    stages.extend(r.epilogue.iter().cloned());
    let cols = lift::columns(&stages, "c", &Bufs { fragment: FRAG, acc: ACC, store_form: &store_form }).map_err(|e| format!("{}: {e}", r.name))?;
    let _ = pair;
    Ok(two_d(cols, &local))
}

fn needs_acc(stages: &[Light]) -> bool {
    stages.iter().any(|s| match s {
        Light::Epilogue { expr, .. } => expr.count(ACC) > 0,
        Light::TileStore { value, .. } => value == ACC,
        _ => false,
    })
}

pub fn epilogue_loop(r: &Rule, rows: u64, cols: u64, pair: u64) -> Result<Stage, String> {
    let per = cols / pair;
    let mut body = vec![
        Stage::Let { var: "m".into(), value: Ix::var("m0").plus(Ix::var("e").over(per as i64)) },
        Stage::Let { var: "c".into(), value: Ix::var("n0").over(pair as i64).plus(Ix::var("e").modulo(per as i64)) },
    ];
    let guarded = Stage::When { lhs: Ix::var("c"), rhs: Ix::var("out"), body: epilogue_body(r, pair)? };
    body.push(Stage::When { lhs: Ix::var("m"), rhs: Ix::var(TOKENS), body: vec![guarded] });
    Ok(owned("e", "out", rows * per, body))
}

fn block_extent(r: &Rule) -> (u64, u64) {
    match r.geo {
        Geo::Tile { tile, .. } => (tile.bm as u64, tile.bn as u64),
        Geo::Rows { rows, tokens, .. } => (tokens, rows),
    }
}

pub fn epilogue_ir(r: &Rule) -> Result<Stage, String> {
    let pair = pair_of(&r.epilogue, r.n).map_err(|e| format!("{}: {e}", r.name))?;
    let (rows, cols) = block_extent(r);
    epilogue_loop(r, rows, cols, pair)
}

pub fn lower(r: &Rule) -> Result<Kernel, String> {
    let name = &r.name;
    let pair = pair_of(&r.epilogue, r.n).map_err(|e| format!("{name}: {e}"))?;
    let domain = r.n / pair;
    let (rows_m, cols_n, warps, bk, grid) = match r.geo {
        Geo::Tile { tile, bk, token_major } => {
            let (bm, bn) = (tile.bm as u64, tile.bn as u64);
            let warps = (tile.wm * tile.wn) as u32;
            let workgroup = r.staged_form == Some(Form::F16);
            let lanes = if workgroup { (DEQUANT_TILE * DEQUANT_TILE) as u32 } else { 32 };
            let warps = if workgroup { 1 } else { warps };
            let mut g = if token_major { Grid::new(TOKENS, bm, warps, lanes) } else { Grid::new("n", bn, warps, lanes) };
            g.rest.push(if token_major { Dim { var: "nb".into(), axis: "n".into(), per_block: bn } } else { Dim { var: "mb".into(), axis: TOKENS.into(), per_block: bm } });
            g.tiling = (tile.wm as u32, tile.wn as u32);
            (bm, bn, warps, bk, g)
        }
        Geo::Rows { rows, warps, tokens, kc } => {
            let mut g = Grid::new("n", rows, warps, 32);
            g.rest.push(Dim { var: "split".into(), axis: SPLITS.into(), per_block: 1 });
            (tokens, rows, warps, kc, g)
        }
    };
    let _ = warps;
    if !cols_n.is_multiple_of(pair) {
        return Err(format!("{name}: a block of {cols_n} columns does not hold whole epilogue groups of {pair}"));
    }
    let tokens_axis = Ix::var(TOKENS);
    let (m0, n0, tm) = match r.geo {
        Geo::Tile { token_major: true, .. } => (Ix::var("blk").times(rows_m as i64), Ix::var("nb").times(cols_n as i64), true),
        Geo::Tile { .. } => (Ix::var("mb").times(rows_m as i64), Ix::var("blk").times(cols_n as i64), false),
        Geo::Rows { .. } => (Ix::lit(0), Ix::var("blk").times(cols_n as i64), false),
    };
    let _ = tm;
    let mut buffers = weight_buffers(r)?;
    buffers.extend(act_buffers(r)?);
    buffers.push(Buffer::flat(ACC, Space::Fragment, &[rows_m, cols_n], Form::F32)?);
    buffers.extend(epilogue_buffers(&r.epilogue, r.tokens.max(1), r.n.max(1), domain.max(1))?);
    let out = rows_m * cols_n;
    let i = Ix::var("e").over(cols_n as i64);
    let j = Ix::var("e").modulo(cols_n as i64);
    let row = Ix::var("m0").plus(i.clone()).min(tokens_axis.clone().minus(Ix::lit(1)));
    let col = Ix::var("n0").plus(j.clone()).min(Ix::var("n").minus(Ix::lit(1)));
    let kk = Ix::var("kk");
    let (wvia, xvia) = match r.feed {
        Feed::Staged => (Via::Plain, Via::Plain),
        Feed::Streamed => (Via::Stream, Via::Cached),
    };
    let mut dot = act_read(r, &row, &kk, ATOM_K as u32, xvia);
    dot.push(weight_read(r, &col, &kk, ATOM_K as u32, wvia));
    dot.push(Stage::Dot { acc: Access::new(ACC, vec![i.clone(), j.clone()]), a: "wv".into(), b: reg("xv"), atom: super::Atom::Fma });
    let inner = Stage::Loop {
        var: "kk".into(),
        axis: "k".into(),
        start: Ix::var("kf"),
        end: Ix::var("kf").plus(Ix::lit(r.fold as i64)),
        step: Ix::lit(ATOM_K as i64),
        schedule: Schedule::Unroll((r.fold / ATOM_K) as u32),
        owner: Owner::Thread,
        body: dot,
    };
    let k_slice = Stage::Loop {
        var: "kf".into(),
        axis: "k".into(),
        start: Ix::var("kt"),
        end: Ix::var("kt").plus(Ix::lit(bk as i64)),
        step: Ix::lit(r.fold as i64),
        schedule: Schedule::Unroll((bk / r.fold) as u32),
        owner: Owner::Thread,
        body: vec![inner],
    };
    let compute = owned("e", "out", out, vec![k_slice]);
    let (k_start, k_end) = match r.geo {
        Geo::Rows { kc, .. } => {
            let chunks = (r.k / kc) as i64;
            let at = |s: Ix| s.times(chunks).quot(Ix::var(SPLITS)).times(kc as i64);
            (at(Ix::var("split")), at(Ix::var("split").plus(Ix::lit(1))))
        }
        Geo::Tile { .. } => (Ix::lit(0), Ix::var("k")),
    };
    let k_loop = Stage::Loop { var: "kt".into(), axis: "k".into(), start: k_start, end: k_end, step: Ix::lit(bk as i64), schedule: Schedule::Serial, owner: Owner::Block, body: vec![compute] };
    let mut body = vec![Stage::Let { var: "m0".into(), value: m0.clone() }, Stage::Let { var: "n0".into(), value: n0.clone() }];
    body.push(Stage::Map { dst: "zero".into(), expr: Expr::Lit("0".into()) });
    body.push(owned("e", "out", out, vec![Stage::Store { dst: Access::new(ACC, vec![i.clone(), j.clone()]), value: "zero".into(), form: Form::F32, by: By::All }]));
    body.push(k_loop);
    let scale = global_scale(r);
    if !scale.is_empty() {
        let mut per = vec![Stage::Load { dst: "acc".into(), src: Access::new(ACC, vec![i.clone(), j.clone()]), via: Via::Plain }];
        per.extend(scale);
        per.push(Stage::Store { dst: Access::new(ACC, vec![i.clone(), j.clone()]), value: "acc".into(), form: Form::F32, by: By::All });
        body.push(owned("e", "out", out, per));
    }
    if matches!(r.geo, Geo::Rows { .. }) {
        body.push(Stage::Reduce { dst: reg(ACC), value: reg(ACC), scope: Scope::Grid, op: ReduceOp::Sum });
    }
    body.push(epilogue_loop(r, rows_m, cols_n, pair)?);
    let mut regions = Vec::new();
    if r.feed == Feed::Staged {
        regions.extend(act_regions(r, rows_m, bk));
        if !matches!(r.geo, Geo::Rows { .. }) {
            regions.extend(weight_regions(r, cols_n, bk));
        }
    }
    let axes = vec![
        Axis { name: TOKENS.into(), extent: Expr::Name(TOKENS.into()) },
        lift::axis("n", r.n),
        lift::axis("k", r.k),
        lift::axis("out", domain),
        Axis { name: SPLITS.into(), extent: Expr::Name(SPLITS.into()) },
    ];
    let consts = vec![(TOKENS.to_string(), r.tokens as f64), (SPLITS.to_string(), 1.0)];
    let hints = super::Hints { want: r.depth.want, floor: r.depth.floor, tma: r.copy == Copy::Tma, decode_in_load: r.decode_in_load, staged_form: r.staged_form, streamed: r.feed == Feed::Streamed };
    Ok(Kernel { name: name.clone(), axes, consts, buffers, grid, body, align: 0, regions, hints: Some(hints), functions: Vec::new() })
}

fn act_regions(r: &Rule, rows: u64, bk: u64) -> Vec<Region> {
    let origin = Ix::var("m0");
    let at = origin.clone().plus(Ix::var("r")).min(Ix::var(TOKENS).minus(Ix::lit(1)));
    let region = |bufs: Vec<&str>, planes: u64, width: u64, per_k: u64, role: Role| Region {
        bufs: bufs.into_iter().map(String::from).collect(),
        planes,
        origin: origin.clone(),
        at: at.clone(),
        rows,
        width,
        per_k,
        role,
        layout: None,
    };
    match r.act {
        Act::Planes { split } => {
            let bufs = if split { vec![XH, XL] } else { vec![XH] };
            let mut v = region(bufs, if split { 2 } else { 1 }, bk, 1, Role::Operand);
            if let Geo::Rows { tokens, kc, .. } = r.geo {
                v.layout = Some(batch_layout(tokens, kc));
                v.planes = 2;
            }
            vec![v]
        }
        Act::Quant { form: Form::Fp4 { group }, .. } => vec![region(vec![XQ], 1, bk, 1, Role::Operand), region(vec![XS], 1, bk / group, group, Role::Scales)],
        Act::Quant { .. } => vec![region(vec![XQ], 1, bk, 1, Role::Operand)],
        Act::F32 => vec![region(vec![X], 1, bk, 1, Role::Operand)],
    }
}

fn weight_regions(r: &Rule, cols: u64, bk: u64) -> Vec<Region> {
    let origin = Ix::var("n0");
    let at = origin.clone().plus(Ix::var("r")).min(Ix::var("n").minus(Ix::lit(1)));
    let region = |bufs: Vec<&str>, width: u64, per_k: u64, role: Role| Region {
        bufs: bufs.into_iter().map(String::from).collect(),
        planes: 1,
        origin: origin.clone(),
        at: at.clone(),
        rows: cols,
        width,
        per_k,
        role,
        layout: None,
    };
    let mut v = vec![region(vec![W], bk, 1, Role::Operand)];
    if let WScale::Fp4(g) | WScale::E8m0(g) = r.scales
        && !r.decode_in_load
    {
        v.push(region(vec![S], bk / g, g, Role::Scales));
    }
    v
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub threads: u32,
    pub smem: u32,
    pub depth: u32,
    pub bk: u64,
    pub fold: u64,
}

fn measure(k: &Kernel, r: &Rule) -> Geometry {
    Geometry { threads: k.grid.threads(), smem: k.staged_bytes() as u32, depth: super::pass::depth(k), bk: super::pass::k_tile(k).unwrap_or(r.fold), fold: super::pass::fold(k).unwrap_or(r.fold) }
}

fn memo_key(r: &Rule, t: &Target, what: u8) -> String {
    format!(
        "{what} {} {} {:?} {:?} {:?} {:?} {:?} {:?} {} {:?} {:?} {:?} | {:?} {:?} {} {} {}",
        r.k, r.tokens, r.weight, r.scales, r.act, r.geo, r.feed, r.copy, r.decode_in_load, r.depth, r.staged_form, r.fold, t.language, t.compute_capability, t.features, t.smem_limit, t.warp_size
    )
}

fn memo<T: Clone>(
    key: String,
    f: impl FnOnce() -> Result<T, String>,
    table: &'static std::sync::OnceLock<std::sync::RwLock<std::collections::HashMap<String, Result<T, String>>>>,
) -> Result<T, String> {
    let table = table.get_or_init(Default::default);
    if let Some(v) = table.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return v.clone();
    }
    let v = f();
    table.write().unwrap_or_else(|e| e.into_inner()).insert(key, v.clone());
    v
}

type Table<T> = std::sync::OnceLock<std::sync::RwLock<std::collections::HashMap<String, Result<T, String>>>>;
static GEOMETRY: Table<Geometry> = std::sync::OnceLock::new();
static STAGE_BYTES: Table<u64> = std::sync::OnceLock::new();

fn untitled(r: &Rule) -> Rule {
    Rule { name: "mainloop".into(), n: 1, epilogue: bare(1), ..r.clone() }
}

pub fn geometry(r: &Rule, t: &Target) -> Result<Geometry, String> {
    memo(
        memo_key(r, t, 0),
        || {
            let lowered = super::pass::run(lower(&untitled(r))?, t)?;
            Ok(measure(&lowered.main, r))
        },
        &GEOMETRY,
    )
}

pub fn stage_bytes(r: &Rule, t: &Target) -> Result<u64, String> {
    memo(
        memo_key(r, t, 1),
        || {
            let k = super::pass::stage(lower(&untitled(r))?, t)?;
            Ok(k.staged_bytes() - k.align)
        },
        &STAGE_BYTES,
    )
}

pub fn reduce_geometry(r: &Rule, t: &Target) -> Result<Geometry, String> {
    memo(
        memo_key(r, t, 2),
        || {
            let lowered = super::pass::run(lower(&untitled(r))?, t)?;
            let k = lowered.reduce.ok_or_else(|| format!("{}: the rule has no grid reduce", r.name))?;
            Ok(measure(&k, r))
        },
        &GEOMETRY,
    )
}

pub fn batch_layout(tokens: u64, kc: u64) -> crate::layout::Layout {
    use crate::layout::{Layout, leaf, tuple};
    let pieces = kc / 4;
    Layout::new(tuple(vec![leaf(tokens), tuple(vec![leaf(4), leaf(8), leaf(pieces / 8)])]), tuple(vec![leaf(16), tuple(vec![leaf(1), leaf(16 * tokens), leaf(4)])]))
        .expect("the batch staging layout is congruent")
}

pub fn atom_for(t: &Target, weight: Form, act: Form) -> super::Atom {
    use super::Atom;
    match (weight, act) {
        (Form::Fp4 { .. }, Form::Fp4 { .. }) if t.has(Feature::BlockScaledFp4) => Atom::BlockScaledFp4,
        (Form::Fp8 { .. }, Form::Fp8 { .. }) if t.has(Feature::Fp8Mma) => Atom::MmaE4m3,
        (_, Form::Planes { .. } | Form::Bf16) if t.has(Feature::Mma16816) => Atom::Mma16816,
        _ => Atom::Fma,
    }
}

pub fn act_form(k: &Kernel) -> Form {
    [XQ, XH, X].iter().find_map(|b| k.buffer(b)).map_or(Form::F32, |b| b.form)
}

pub fn weight_form(k: &Kernel) -> Form {
    k.buffer(W).map_or(Form::F32, |b| b.form)
}

pub fn tma_box_rows() -> u64 {
    crate::gemm::F4A_TMA_MAX_BOX as u64
}

pub fn producer_warps() -> u32 {
    TMA_PRODUCER_WARPS
}
