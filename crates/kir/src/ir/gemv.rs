use super::lift::{self, Bufs, axis};
use super::{Access, Atom, Buffer, By, Form, Grid, Ix, Kernel, Owner, ReduceOp, Schedule, Scope, Space, Stage, Via, reg};
use crate::compose::Stage as Light;
use crate::expr::Expr;
use crate::gemm::WeightFormat;
use crate::heavy::{ACC, Family, OUT, PLANES, STAGED, X};
use crate::layout::{Layout, leaf, tuple};

pub const W: &str = "w";
pub const S: &str = "s";
pub const SG: &str = "sg";
pub const FRAG: &str = "frag";
pub const XH: &str = "xh";
pub const XL: &str = "xl";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XIn {
    F32,
    Planes { split: bool },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    pub name: String,
    pub format: Form,
    pub n: u64,
    pub k: u64,
    pub warps: u32,
    pub rows: u64,
    pub vec: u64,
    pub unroll: u32,
    pub x: XIn,
    pub transposed: bool,
    pub epilogue: Vec<Light>,
}

pub fn format(wf: WeightFormat) -> Form {
    match wf {
        WeightFormat::Bf16 => Form::Bf16,
        WeightFormat::Q8 => Form::Q8 { group: crate::gemm::Q8_GROUP as u64 },
        WeightFormat::Fp8 => Form::Fp8 { block: crate::gemm::FP8_BLOCK as u64 },
        WeightFormat::Mxfp8 => Form::Mxfp8 { group: crate::gemm::MXFP8_GROUP as u64 },
        WeightFormat::Ggml => Form::Ggml,
        WeightFormat::Fp4 => Form::Fp4 { group: crate::gemm::FP4_GROUP as u64 },
        WeightFormat::Affine(a) => Form::Affine(a),
    }
}

pub fn atom(format: Form) -> (u64, u32) {
    match format {
        Form::Bf16 => (8, 8),
        Form::Q8 { .. } | Form::Fp8 { .. } | Form::Mxfp8 { .. } => (16, 2),
        Form::Ggml => (8, 4),
        Form::Affine(_) => (32, 1),
        Form::Fp4 { .. } => (16, 4),
        Form::F32 | Form::Planes { .. } | Form::F16 | Form::Mbarrier | Form::E8m0 => (4, 1),
    }
}

fn ratio(stages: &[Light], n: u64) -> Result<u64, String> {
    let d = lift::domain(stages, n)?;
    if d == 0 || !n.is_multiple_of(d) {
        return Err(format!("an epilogue over {d} values does not divide {n} rows"));
    }
    Ok(n / d)
}

impl Rule {
    pub fn for_family(name: &str, family: Family, n: usize, k: usize, normed: bool, epilogue: &[Light]) -> Result<Rule, String> {
        let (n, k) = (n as u64, k as u64);
        let pair = ratio(epilogue, n).map_err(|e| format!("{name}: {e}"))?;
        let (wf, warps, x, transposed) = match family {
            Family::Gemv { wf } => (wf, crate::gemv::GEMV_THREADS / 32, XIn::F32, false),
            Family::GgmlGemv { split } => (WeightFormat::Ggml, crate::gemm::GGML_GEMV_THREADS / 32, XIn::Planes { split }, false),
            Family::Fp4Gemv => (WeightFormat::Fp4, crate::gemm::FP4_GEMV_THREADS / 32, XIn::F32, true),
            f => return Err(format!("{name}: family {f:?} has no gemv lowering rule")),
        };
        let rows = match family {
            _ if pair > 1 => pair,
            Family::GgmlGemv { .. } => crate::gemm::ggml_gemv_rows(n as usize) as u64,
            Family::Fp4Gemv if normed && n.is_multiple_of(2) => 2,
            Family::Gemv { wf } if n.is_multiple_of(wf.gemv_rows() as u64) => wf.gemv_rows() as u64,
            _ => 1,
        };
        let format = format(wf);
        let (vec, unroll) = atom(format);
        Ok(Rule { name: name.to_string(), format, n, k, warps, rows, vec, unroll, x, transposed, epilogue: epilogue.to_vec() })
    }
}

pub fn transposed(width: u64, group: u64) -> Result<Layout, String> {
    if width == 0 || !width.is_multiple_of(group) {
        return Err(format!("a transposed fp4 row of {width} does not split into groups of {group}"));
    }
    Layout::new(tuple(vec![tuple(vec![leaf(group), leaf(width / group)])]), tuple(vec![tuple(vec![leaf(width / group), leaf(1)])]))
}

fn vector(name: &str, space: Space, width: u64, form: Form, group: Option<u64>) -> Result<Buffer, String> {
    let layout = match group {
        Some(g) => transposed(width, g)?,
        None => Layout::new(leaf(width), leaf(1))?,
    };
    Buffer::new(name, space, &[width], layout, form)
}

fn scales(format: Form, n: u64, k: u64) -> Result<Vec<Buffer>, String> {
    let grid = |group: u64, form: Form| Buffer::flat(S, Space::Global, &[n, k.div_ceil(group)], form);
    Ok(match format {
        Form::Q8 { group } => vec![grid(group, Form::F32)?],
        Form::Fp8 { block } => vec![grid(block, Form::F32)?],
        Form::Mxfp8 { group } => vec![grid(group, Form::E8m0)?],
        Form::Fp4 { group } => vec![grid(group, Form::Fp8 { block: group })?, Buffer::flat(SG, Space::Global, &[1], Form::F32)?],
        Form::Affine(a) => {
            let ty = match a.scale {
                crate::Scalar::F32 => Form::F32,
                crate::Scalar::Bf16 => Form::Bf16,
                _ => Form::F16,
            };
            let per = if a.bias.is_some() { 2 } else { 1 };
            vec![Buffer::flat(S, Space::Global, &[n, per * k.div_ceil(a.group as u64)], ty)?]
        }
        _ => Vec::new(),
    })
}

fn scale_access(format: Form, row: &Ix) -> Vec<Access> {
    match format {
        Form::Q8 { group: g } | Form::Fp4 { group: g } | Form::Fp8 { block: g } | Form::Mxfp8 { group: g } => vec![Access::new(S, vec![row.clone(), Ix::var("kk").over(g as i64)])],
        Form::Affine(a) => {
            let g = a.group as i64;
            let mut v = vec![Access::new(S, vec![row.clone(), Ix::var("kk").over(g)])];
            if a.bias.is_some() {
                v.push(Access::new(S, vec![row.clone(), Ix::var("k").over(g).plus(Ix::var("kk").over(g))]));
            }
            v
        }
        _ => Vec::new(),
    }
}

pub fn store_form(dst: &str) -> Form {
    if dst == PLANES { Form::Planes { split: true } } else { Form::F32 }
}

fn planes_load(split: bool) -> Vec<Stage> {
    let at = || vec![Ix::var("c")];
    let mut body = vec![Stage::Load { dst: "h".into(), src: Access::new(XH, at()), via: Via::Plain }];
    let sum = if split {
        body.push(Stage::Load { dst: "l".into(), src: Access::new(XL, at()), via: Via::Plain });
        "h + l"
    } else {
        "h"
    };
    body.push(Stage::Map { dst: "xv".into(), expr: Expr::parse(sum).expect("planes sum parses") });
    body.push(Stage::Store { dst: Access::new(STAGED, at()), value: "xv".into(), form: Form::F32, by: By::All });
    vec![lift::thread_loop("c", "k", body), Stage::Barrier { scope: Scope::Block }]
}

fn needs_acc(stages: &[Light]) -> bool {
    stages.iter().any(|s| match s {
        Light::Epilogue { expr, .. } => expr.count(ACC) > 0,
        Light::TileStore { value, .. } => value == ACC,
        _ => false,
    })
}

fn epilogue_buffers(stages: &[Light], domain: u64, out_group: Option<u64>) -> Result<Vec<Buffer>, String> {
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
    names.into_iter().map(|n| vector(n, Space::Global, domain, store_form(n), if n == OUT { out_group } else { None })).collect()
}

pub fn lower(r: &Rule) -> Result<Kernel, String> {
    let name = &r.name;
    let pair = ratio(&r.epilogue, r.n).map_err(|e| format!("{name}: {e}"))?;
    let domain = r.n / pair;
    if !r.rows.is_multiple_of(pair) {
        return Err(format!("{name}: {} rows per warp do not hold whole epilogue groups of {pair}", r.rows));
    }
    let group = match r.format {
        Form::Fp4 { group } if r.transposed => Some(group),
        _ => None,
    };
    let mut buffers = vec![Buffer::flat(W, Space::Global, &[r.n, r.k], r.format)?];
    buffers.extend(scales(r.format, r.n, r.k)?);
    let mut body = Vec::new();
    let x_name = match r.x {
        XIn::F32 => {
            buffers.push(vector(X, Space::Global, r.k, Form::F32, group)?);
            X
        }
        XIn::Planes { split } => {
            buffers.push(vector(XH, Space::Global, r.k, Form::Planes { split }, None)?);
            if split {
                buffers.push(vector(XL, Space::Global, r.k, Form::Planes { split }, None)?);
            }
            buffers.push(vector(STAGED, Space::Staged, r.k, Form::F32, group)?);
            body.extend(planes_load(split));
            STAGED
        }
    };
    buffers.push(vector(FRAG, Space::Fragment, r.n, Form::F32, None)?);
    let row = Ix::var("row").plus(Ix::var("j"));
    let width = r.vec as u32;
    let dot = vec![
        Stage::Decode { dst: "wv".into(), src: Access::wide(W, vec![row.clone(), Ix::var("kk")], width), scales: scale_access(r.format, &row), format: r.format, via: Via::Plain },
        Stage::Dot { acc: reg("acc"), a: "wv".into(), b: Access::wide(x_name, vec![Ix::var("kk")], width), atom: Atom::Fma },
    ];
    let k_loop = Stage::Loop {
        var: "kk".into(),
        axis: "k".into(),
        start: Ix::var("lane").times(r.vec as i64),
        end: Ix::var("k"),
        step: Ix::lit(32 * r.vec as i64),
        schedule: Schedule::Unroll(r.unroll),
        owner: Owner::Lane,
        body: dot,
    };
    let mut per_row = vec![Stage::Map { dst: "acc".into(), expr: Expr::Lit("0".into()) }, k_loop, Stage::Reduce { dst: reg("acc"), value: reg("acc"), scope: Scope::Warp, op: ReduceOp::Sum }];
    if matches!(r.format, Form::Fp4 { .. }) {
        per_row.push(Stage::Load { dst: "gs".into(), src: Access::new(SG, vec![Ix::lit(0)]), via: Via::Plain });
        per_row.push(Stage::Map { dst: "acc".into(), expr: Expr::parse("acc * gs").expect("scale parses") });
    }
    per_row.push(Stage::Store { dst: Access::new(FRAG, vec![row]), value: "acc".into(), form: Form::F32, by: By::Lane0 });
    let rows_loop = Stage::Loop {
        var: "j".into(),
        axis: "n".into(),
        start: Ix::lit(0),
        end: Ix::lit(r.rows as i64),
        step: Ix::lit(1),
        schedule: Schedule::Unroll(r.rows as u32),
        owner: Owner::Warp,
        body: per_row,
    };
    let mut epi = Vec::new();
    if needs_acc(&r.epilogue) {
        epi.push(Stage::Load { dst: ACC.into(), src: Access::new(FRAG, vec![Ix::var("i")]), via: Via::Plain });
    }
    epi.extend(lift::columns(&r.epilogue, "i", &Bufs { fragment: FRAG, acc: ACC, store_form: &store_form }).map_err(|e| format!("{name}: {e}"))?);
    let epi_loop = Stage::Loop {
        var: "i".into(),
        axis: "out".into(),
        start: Ix::var("row").over(pair as i64),
        end: Ix::var("row").plus(Ix::lit(r.rows as i64)).over(pair as i64),
        step: Ix::lit(1),
        schedule: Schedule::Unroll((r.rows / pair) as u32),
        owner: Owner::Warp,
        body: epi,
    };
    let per_block = r.warps as u64 * r.rows;
    let start = Ix::var("blk").times(r.warps as i64).plus(Ix::var("warp")).times(r.rows as i64);
    let step = Ix::var("grid").times(per_block as i64);
    body.push(Stage::Loop { var: "row".into(), axis: "n".into(), start, end: Ix::var("n"), step, schedule: Schedule::Serial, owner: Owner::Warp, body: vec![rows_loop, epi_loop] });
    buffers.extend(epilogue_buffers(&r.epilogue, domain, group.filter(|_| pair > 1))?);
    let axes = vec![axis("n", r.n), axis("k", r.k), axis("out", domain)];
    Ok(Kernel { name: name.clone(), axes, consts: Vec::new(), buffers, grid: Grid::new("n", per_block, r.warps, 32), body, align: 0, regions: Vec::new(), hints: None })
}
