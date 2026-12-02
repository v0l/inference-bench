use crate::expr::{Const, Expr};
use crate::layout::{Dialect, Layout};
use crate::{Access, BlockSum, Kernel, Language, Param, Target, lit};

pub const RESERVED: [&str; 16] = ["i", "ss", "base", "scratch", "t", "idx", "src", "dst", "p", "red", "li", "wid", "gid", "sg", "sgs", "lane"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Iter {
    Block,
    Grid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Address {
    Advance,
    Base,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rows {
    pub iter: Iter,
    pub address: Address,
    pub per_row: Vec<(String, u32)>,
    pub stride: Vec<(String, u32)>,
    pub offset: Vec<(String, u32)>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mat {
    pub cuda: bool,
    pub wgsl: bool,
    pub msl: bool,
}

impl Mat {
    fn on(self, d: Dialect) -> bool {
        match d {
            Dialect::Cuda => self.cuda,
            Dialect::Wgsl => self.wgsl,
            Dialect::Msl => self.msl,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tile {
    pub layout: Layout,
    pub at: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stage {
    TileLoad { dst: String, src: String, tile: Option<Tile>, mat: Mat },
    Epilogue { dst: String, expr: Expr, mat: Mat },
    BlockSum { dst: String, expr: Expr },
    TileStore { dst: String, value: String, tile: Option<Tile> },
    SplitStore { hi: String, lo: String, value: String, tile: Option<Tile> },
    Index { dst: String },
    Gather { dst: String, src: String, index: String },
    Lookup { dst: String, src: String, index: String },
    Scatter { dst: String, value: String, index: String },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Compose {
    pub width: u32,
    pub rows: Rows,
    pub consts: Vec<Const>,
    pub sum: Option<BlockSum>,
    pub stages: Vec<Stage>,
}

#[derive(Debug, Default)]
struct Plan {
    passes: Vec<Vec<String>>,
    between: Vec<Vec<String>>,
    total: Option<String>,
}

impl Plan {
    fn final_pass(&self) -> &[String] {
        self.passes.last().map_or(&[], |p| p.as_slice())
    }
}

fn decl(d: Dialect) -> &'static str {
    match d {
        Dialect::Cuda | Dialect::Msl => "float",
        Dialect::Wgsl => "let",
    }
}

fn name_ok(n: &str) -> bool {
    !n.is_empty()
        && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !n.starts_with(|c: char| c.is_ascii_digit())
        && !RESERVED.contains(&n)
        && !VECTOR_NAMES.contains(&n)
        && !VECTOR_PREFIXES.iter().any(|p| n.starts_with(p))
        && n != "width"
}

fn sums(stages: &[Stage]) -> usize {
    stages.iter().filter(|s| matches!(s, Stage::BlockSum { .. })).count()
}

fn lane_map(tile: Option<&Tile>, width: u32) -> Option<(u64, u64)> {
    let Some(t) = tile else { return Some((1, 0)) };
    if !t.at.iter().any(|a| a == "i") || t.at.iter().any(|a| a != "i" && a.parse::<u64>().is_err()) {
        return None;
    }
    let at = |i: u64| -> Option<u64> {
        let coords: Vec<u64> = t.at.iter().map(|a| if a == "i" { i } else { a.parse().unwrap_or(0) }).collect();
        t.layout.at(&coords).ok()
    };
    let c = at(0)?;
    let a = at(1)?.checked_sub(c)?;
    (0..width as u64).all(|i| at(i) == Some(a * i + c)).then_some((a, c))
}

fn names_word(line: &str, name: &str) -> bool {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    line.match_indices(name).any(|(at, _)| !line[..at].ends_with(ident) && !line[at + name.len()..].starts_with(ident))
}

fn lane_at(a: u64, c: u64) -> String {
    match (a, c) {
        (1, _) => "lane".into(),
        (a, 0) => format!("{a} * lane"),
        (a, c) => format!("{a} * lane + {c}"),
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Lanes {
    name: String,
    stride: u64,
}

#[derive(Clone, Debug, PartialEq)]
struct Vector {
    lanes: u64,
    access: Vec<Lanes>,
}

impl Vector {
    fn of(&self, name: &str) -> Result<&Lanes, String> {
        self.access.iter().find(|l| l.name == name).ok_or_else(|| format!("{name:?} has no vector access"))
    }

    fn floats(&self, l: &Lanes) -> u64 {
        l.stride * self.lanes
    }

    fn chunk(&self, l: &Lanes) -> u64 {
        if self.floats(l).is_multiple_of(4) { 4 } else { 2 }
    }
}

const VECTOR_NAMES: [&str; 3] = ["vj", "vr", "aligned"];
const VECTOR_PREFIXES: [&str; 3] = ["vl_", "vs_", "kr_"];
const SLOT_RESERVED_REGS: u64 = 32;

#[derive(Clone, Debug, Default)]
struct PassSlots {
    keep: Vec<String>,
    reuse: Vec<String>,
}

#[derive(Clone, Debug)]
struct Slots {
    rounds: u64,
    threads: u32,
    names: Vec<String>,
    passes: Vec<PassSlots>,
}

fn slot_fit(floats: u64, threads: u32) -> bool {
    let regs = (65536 / threads.max(1) as u64).min(255);
    floats <= regs.saturating_sub(SLOT_RESERVED_REGS)
}

fn chunk_type(c: u64) -> &'static str {
    if c == 4 { "float4" } else { "float2" }
}

fn scalar_flags(stages: &[Stage], consts: &[Const]) -> Vec<bool> {
    let mut scalars: Vec<String> = Vec::new();
    let mut after = false;
    stages
        .iter()
        .map(|s| match s {
            Stage::BlockSum { dst, .. } => {
                scalars.push(dst.clone());
                after = true;
                false
            }
            Stage::Epilogue { dst, expr, .. } if after => {
                let mut names = Vec::new();
                expr.names(&mut names);
                names.retain(|n| !consts.iter().any(|c| c.name == *n));
                let scalar = !names.is_empty() && names.iter().all(|n| scalars.contains(n));
                if scalar {
                    scalars.push(dst.clone());
                }
                scalar
            }
            _ => false,
        })
        .collect()
}

impl Compose {
    pub fn has_sum(&self) -> bool {
        self.stages.iter().any(|s| matches!(s, Stage::BlockSum { .. }))
    }

    pub fn describe(&self) -> String {
        let mut s = format!("compose width={} rows={:?} sum={:?}", self.width, self.rows, self.sum);
        for c in &self.consts {
            s.push_str(&format!("\n    const {} = {:e} wgsl_const={} fold={}", c.name, c.value, c.wgsl_const, c.fold));
        }
        for st in &self.stages {
            s.push_str(&format!("\n    {st:?}"));
        }
        s
    }

    pub fn smem_bytes(&self, language: Language, threads: u32) -> u32 {
        self.sum.map(|s| s.scratch_bytes(language, threads)).unwrap_or(0)
    }

    pub fn check(&self, t: &Target, params: &[Param]) -> Result<(), String> {
        if self.width == 0 {
            return Err("compose width must be positive".into());
        }
        if params.is_empty() {
            return Err("compose needs params".into());
        }
        let cuda_like = matches!(t.language, crate::Language::Cuda | crate::Language::Hip);
        if sums(&self.stages) > 1 && !cuda_like {
            return Err("compose has more than one block_sum, which only the CUDA lowering runs".into());
        }
        if (!self.rows.stride.is_empty() || !self.rows.offset.is_empty()) && !cuda_like {
            return Err("compose row strides and offsets have only a CUDA lowering".into());
        }
        for (n, _) in &self.rows.offset {
            if !params.iter().any(|p| p.name == n) {
                return Err(format!("rows offset names unknown param {n:?}"));
            }
        }
        for (n, s) in &self.rows.stride {
            if !params.iter().any(|p| p.name == n) || *s == 0 || self.rows.per_row.iter().any(|(m, _)| m == n) {
                return Err(format!("rows stride names unknown param {n:?}, a zero stride or a param that also advances per row"));
            }
        }
        if self.has_sum() != self.sum.is_some() {
            return Err("compose block sum and its reduction strategy disagree".into());
        }
        if self.has_sum() && self.rows.iter == Iter::Grid {
            return Err("a block_sum needs block iteration".into());
        }
        if let Some(sum) = self.sum
            && !sum.fits(t.language)
        {
            return Err(format!("block sum {sum:?} cannot run on {:?}", t.language));
        }
        for (i, p) in params.iter().enumerate() {
            if !name_ok(p.name) || params[..i].iter().any(|q| q.name == p.name) {
                return Err(format!("param name {:?} is not usable", p.name));
            }
        }
        for (i, c) in self.consts.iter().enumerate() {
            if !name_ok(&c.name) || params.iter().any(|p| p.name == c.name) || self.consts[..i].iter().any(|o| o.name == c.name) || !c.value.is_finite() {
                return Err(format!("constant {:?} is not usable", c.name));
            }
        }
        for (n, m) in &self.rows.per_row {
            if !params.iter().any(|p| p.name == n) || *m == 0 {
                return Err(format!("rows name unknown param {n:?} or a zero multiple"));
            }
            if self.rows.address == Address::Base && *m != 1 {
                return Err("base addressing needs unit row multiples".into());
            }
        }
        if t.language == crate::Language::Msl {
            let d = Dialect::Msl;
            return self.plan(d, params, None).map(|_| ());
        }
        let d = if cuda_like { Dialect::Cuda } else { Dialect::Wgsl };
        self.plan(d, params, None)?;
        Ok(())
    }

    fn vector(&self, params: &[Param]) -> Option<Vector> {
        let mut access: Vec<Lanes> = Vec::new();
        for st in &self.stages {
            let (name, tile, store) = match st {
                Stage::TileLoad { src, tile, .. } => (src, tile, false),
                Stage::TileStore { dst, tile, .. } => (dst, tile, true),
                Stage::Epilogue { .. } | Stage::BlockSum { .. } | Stage::Index { .. } => continue,
                Stage::SplitStore { .. } | Stage::Gather { .. } | Stage::Lookup { .. } | Stage::Scatter { .. } => return None,
            };
            let (a, c) = lane_map(tile.as_ref(), self.width)?;
            if a == 0 || c >= a || (store && a != 1) || params.iter().find(|p| p.name == name)?.ty != crate::Scalar::F32 {
                return None;
            }
            match access.iter().find(|l| l.name == *name) {
                Some(l) if l.stride != a => return None,
                Some(_) => {}
                None => access.push(Lanes { name: name.clone(), stride: a }),
            }
        }
        let widest = access.iter().map(|l| l.stride).max()?;
        let lanes = [4 / widest, 2 / widest].into_iter().find(|n| *n >= 2 && (self.width as u64).is_multiple_of(*n))?;
        Some(Vector { lanes, access })
    }

    fn lane_text(&self, v: &Vector, buf: &str, tile: Option<&Tile>, store: bool) -> Result<String, String> {
        v.of(buf)?;
        let (a, c) = lane_map(tile, self.width).ok_or_else(|| format!("{buf:?} has no unit stride lane map"))?;
        Ok(format!("{}{buf}[{}]", if store { "vs_" } else { "vl_" }, lane_at(a, c)))
    }

    fn pointer(&self, p: &str) -> String {
        let row = self.rows.per_row.iter().any(|(n, _)| n == p) && !self.rows.stride.iter().any(|(n, _)| n == p);
        if self.rows.address == Address::Base && row { format!("({p} + base)") } else { p.to_string() }
    }

    fn slots(&self, v: &Vector, passes: &[Vec<String>], threads: u32) -> Option<Slots> {
        if self.rows.iter != Iter::Block || passes.len() < 2 || threads == 0 {
            return None;
        }
        let rounds = (self.width as u64 / v.lanes).div_ceil(threads as u64);
        let uses = |pre: &str, name: &str, p: usize| passes[p].iter().any(|x| names_word(x, &format!("{pre}{name}")));
        let mut out = Slots { rounds, threads, names: Vec::new(), passes: vec![PassSlots::default(); passes.len()] };
        let mut floats = 0;
        for l in &v.access {
            let Some(first) = (0..passes.len()).find(|p| uses("vl_", &l.name, *p) || uses("vs_", &l.name, *p)) else { continue };
            let mut reuse = Vec::new();
            for q in first + 1..passes.len() {
                if uses("vl_", &l.name, q) {
                    reuse.push(q);
                }
                if uses("vs_", &l.name, q) {
                    break;
                }
            }
            if reuse.is_empty() || !slot_fit(floats + v.floats(l) * rounds, threads) {
                continue;
            }
            floats += v.floats(l) * rounds;
            out.names.push(l.name.clone());
            out.passes[first].keep.push(l.name.clone());
            for q in reuse {
                out.passes[q].reuse.push(l.name.clone());
            }
        }
        (!out.names.is_empty()).then_some(out)
    }

    fn vector_pass(&self, v: &Vector, lines: &[String], head: &str, indent: &str, slot: Option<(&Slots, usize)>) -> String {
        let (kept, reused) = match slot {
            Some((s, p)) => (s.passes[p].keep.as_slice(), s.passes[p].reuse.as_slice()),
            None => (&[][..], &[][..]),
        };
        let n = v.lanes;
        let named = |pre: &str| -> Vec<&Lanes> { v.access.iter().filter(|l| lines.iter().any(|x| names_word(x, &format!("{pre}{}", l.name)))).collect() };
        let (loads, stores) = (named("vl_"), named("vs_"));
        let ty = chunk_type;
        let mut s = String::new();
        if let Some((sl, _)) = slot {
            s.push_str(&format!("{indent}#pragma unroll\n{indent}for (int vr = 0; vr < {}; vr++) {{\n", sl.rounds));
            s.push_str(&format!("{indent}    int vj = threadIdx.x + vr * {};\n{indent}    if (vj >= WIDTH / {n}) break;\n", sl.threads));
        } else {
            s.push_str(&format!("{indent}{head} {{\n"));
        }
        let inner = format!("{indent}    ");
        for l in &loads {
            let (f, c) = (v.floats(l), v.chunk(l));
            s.push_str(&format!("{inner}alignas({}) float vl_{}[{f}];\n", c * 4, l.name));
            for q in 0..f / c {
                let at = if f / c == 1 { "vj".to_string() } else { format!("{} * vj + {q}", f / c) };
                if reused.contains(&l.name) {
                    s.push_str(&format!("{inner}(({t}*)vl_{n})[{q}] = (({t}*)kr_{n}[vr])[{q}];\n", t = ty(c), n = l.name));
                } else {
                    s.push_str(&format!("{inner}(({t}*)vl_{n})[{q}] = ((const {t}*){p})[{at}];\n", t = ty(c), n = l.name, p = self.pointer(&l.name)));
                }
            }
        }
        for l in loads.iter().filter(|l| kept.contains(&l.name) && !stores.iter().any(|st| st.name == l.name)) {
            let (f, c) = (v.floats(l), v.chunk(l));
            for q in 0..f / c {
                s.push_str(&format!("{inner}(({t}*)kr_{n}[vr])[{q}] = (({t}*)vl_{n})[{q}];\n", t = ty(c), n = l.name));
            }
        }
        for l in &stores {
            s.push_str(&format!("{inner}alignas({}) float vs_{}[{}];\n", v.chunk(l) * 4, l.name, v.floats(l)));
        }
        s.push_str(&format!("{inner}#pragma unroll\n{inner}for (int lane = 0; lane < {n}; lane++) {{\n"));
        if lines.iter().any(|x| names_word(x, "i")) {
            s.push_str(&format!("{inner}    int i = {n} * vj + lane;\n"));
        }
        for x in lines {
            s.push_str(&format!("{inner}    {x}\n"));
        }
        s.push_str(&format!("{inner}}}\n"));
        for l in &stores {
            let (f, c) = (v.floats(l), v.chunk(l));
            for q in 0..f / c {
                let at = if f / c == 1 { "vj".to_string() } else { format!("{} * vj + {q}", f / c) };
                s.push_str(&format!("{inner}(({t}*){p})[{at}] = (({t}*)vs_{n})[{q}];\n", t = ty(c), n = l.name, p = self.pointer(&l.name)));
                if kept.contains(&l.name) {
                    s.push_str(&format!("{inner}(({t}*)kr_{n}[vr])[{q}] = (({t}*)vs_{n})[{q}];\n", t = ty(c), n = l.name));
                }
            }
        }
        s.push_str(&format!("{indent}}}\n"));
        s
    }

    fn aligned(&self, v: &Vector, lines: &[String]) -> String {
        let mut terms = Vec::new();
        for l in &v.access {
            if ["vl_", "vs_"].iter().any(|pre| lines.iter().any(|x| names_word(x, &format!("{pre}{}", l.name)))) {
                terms.push(format!("((size_t){} & {})", self.pointer(&l.name), v.chunk(l) * 4 - 1));
            }
        }
        format!("({}) == 0", terms.join(" | "))
    }

    fn slot_decls(&self, v: &Vector, slots: &Slots) -> String {
        let mut s = String::new();
        for n in &slots.names {
            if let Ok(l) = v.of(n) {
                s.push_str(&format!("    alignas({}) float kr_{n}[{}][{}];\n", v.chunk(l) * 4, slots.rounds, v.floats(l)));
            }
        }
        s
    }

    fn named(&self) -> Vec<String> {
        self.consts.iter().filter(|c| c.wgsl_const).map(|c| c.name.clone()).collect()
    }

    fn index(&self, d: Dialect, params: &[Param], p: &str, tile: Option<&Tile>) -> Result<String, String> {
        let u = if d == Dialect::Wgsl { "u" } else { "" };
        let local = match tile {
            Some(t) => t.layout.expr(&t.at.iter().map(String::as_str).collect::<Vec<_>>(), d)?,
            None => "i".to_string(),
        };
        if self.rows.stride.iter().any(|(n, _)| n == p) {
            return Ok(local);
        }
        let Some((_, m)) = self.rows.per_row.iter().find(|(n, _)| n == p) else {
            return Ok(local);
        };
        Ok(match (d, self.rows.address, self.rows.iter) {
            (Dialect::Cuda, Address::Advance, _) => local,
            (Dialect::Cuda, Address::Base, _) => format!("base + {local}"),
            (Dialect::Msl, _, Iter::Grid) if tile.is_none() && *m == 1 => "idx".to_string(),
            (Dialect::Msl, _, Iter::Grid) if *m == 1 => format!("t * WIDTH + {local}"),
            (Dialect::Msl, _, Iter::Grid) => format!("t * {m}{u} * WIDTH + {local}"),
            (Dialect::Msl, Address::Advance, _) => local,
            (Dialect::Msl, Address::Base, _) => format!("base + {local}"),
            (Dialect::Wgsl, _, Iter::Block) => {
                let write = params.iter().any(|q| q.name == p && q.access == Access::Write);
                format!("{} + {local}", if write { "dst" } else { "src" })
            }
            (Dialect::Wgsl, _, Iter::Grid) if tile.is_none() && *m == 1 => "idx".to_string(),
            (Dialect::Wgsl, _, Iter::Grid) if *m == 1 => format!("t * WIDTH + {local}"),
            (Dialect::Wgsl, _, Iter::Grid) => format!("t * {m}{u} * WIDTH + {local}"),
        })
    }

    fn row_index(&self, d: Dialect, params: &[Param], table: &str, index: &str, wide: bool) -> Result<String, String> {
        if d != Dialect::Cuda {
            return Err("gather, lookup and scatter have no WGSL or MSL lowering".into());
        }
        let table_param = params.iter().find(|p| p.name == table).ok_or_else(|| format!("indexed access to unknown param {table:?}"))?;
        let index_param = params.iter().find(|p| p.name == index).ok_or_else(|| format!("index param {index:?} is unknown"))?;
        if index_param.ty != crate::Scalar::I32 || index_param.access != Access::Read {
            return Err(format!("index param {index:?} must be a read i32 buffer"));
        }
        if table_param.ty != crate::Scalar::F32 {
            return Err(format!("indexed param {table:?} must be f32"));
        }
        if self.rows.per_row.iter().any(|(n, _)| n == table || n == index) {
            return Err(format!("{table:?} and {index:?} are indexed, so they cannot also advance per row"));
        }
        let _ = wide;
        let row = match self.rows.iter {
            Iter::Block => "x",
            Iter::Grid => "y",
        };
        Ok(format!("(size_t){index}[blockIdx.{row}]"))
    }

    fn plan(&self, d: Dialect, params: &[Param], lanes: Option<&Vector>) -> Result<Plan, String> {
        let named = self.named();
        let flags = scalar_flags(&self.stages, &self.consts);
        let sum_text = if d == Dialect::Cuda { "kir_block_sum(ss, scratch)" } else { "" };
        let mut env: Vec<(String, Expr)> = Vec::new();
        let mut plan = Plan::default();
        let mut defined: Vec<String> = Vec::new();
        let mut scalar_names: Vec<String> = Vec::new();
        let mut define = |n: &str| -> Result<(), String> {
            if !name_ok(n) || params.iter().any(|p| p.name == n) || self.consts.iter().any(|c| c.name == n) || defined.iter().any(|e| e == n) {
                return Err(format!("stage name {n:?} is not usable or is defined twice"));
            }
            defined.push(n.to_string());
            Ok(())
        };
        let total_sums = sums(&self.stages);
        plan.passes.push(Vec::new());
        for (st, scalar) in self.stages.iter().zip(flags.iter()) {
            macro_rules! emit {
                ($line:expr) => {
                    plan.passes.last_mut().expect("a pass").push($line)
                };
            }
            match st {
                Stage::TileLoad { dst, src, tile, mat } => {
                    define(dst)?;
                    if !params.iter().any(|p| p.name == src) {
                        return Err(format!("load from unknown param {src:?}"));
                    }
                    let text = match lanes {
                        Some(v) => self.lane_text(v, src, tile.as_ref(), false)?,
                        None => format!("{src}[{}]", self.index(d, params, src, tile.as_ref())?),
                    };
                    if mat.on(d) {
                        emit!(format!("{} {dst} = {text};", decl(d)));
                        env.push((dst.clone(), Expr::Raw(dst.clone())));
                    } else {
                        env.push((dst.clone(), Expr::Raw(text)));
                    }
                }
                Stage::Index { dst } => {
                    define(dst)?;
                    if d != Dialect::Cuda {
                        return Err("an index stage has only a CUDA lowering".into());
                    }
                    let row = match self.rows.iter {
                        Iter::Block => "x",
                        Iter::Grid => "y",
                    };
                    let text = match dst.as_str() {
                        "col" => "(float)i".to_string(),
                        "row" => format!("(float)blockIdx.{row}"),
                        other => return Err(format!("index stage {other:?} is not col or row")),
                    };
                    env.push((dst.clone(), Expr::Raw(text)));
                }
                Stage::Epilogue { dst, expr, mat } => {
                    define(dst)?;
                    let e = expr.clone().bind(&self.consts).subst(&|n| env.iter().find(|(k, _)| k == n).map(|(_, x)| x.clone()))?;
                    if *scalar {
                        plan.between.last_mut().expect("a gap").push(format!("{} {dst} = {};", decl(d), e.lower(d, &named)?));
                        env.push((dst.clone(), Expr::Raw(dst.clone())));
                        scalar_names.push(dst.clone());
                    } else if mat.on(d) {
                        emit!(format!("{} {dst} = {};", decl(d), e.lower(d, &named)?));
                        env.push((dst.clone(), Expr::Raw(dst.clone())));
                    } else {
                        env.push((dst.clone(), e));
                    }
                }
                Stage::BlockSum { dst, expr } => {
                    if d == Dialect::Msl {
                        let e = expr.clone().bind(&self.consts).subst(&|n| env.iter().find(|(k, _)| k == n).map(|(_, x)| x.clone()))?;
                        emit!(format!("ss += {};", e.lower(d, &named)?));
                        define(dst)?;
                        plan.total = Some(dst.clone());
                        env.retain(|(n, x)| scalar_names.contains(n) || !matches!(x, Expr::Raw(r) if r == n));
                        plan.between.push(Vec::new());
                        env.push((dst.clone(), Expr::Raw(dst.clone())));
                        plan.passes.push(Vec::new());
                        continue;
                    }
                    let e = expr.clone().bind(&self.consts).subst(&|n| env.iter().find(|(k, _)| k == n).map(|(_, x)| x.clone()))?;
                    emit!(format!("ss += {};", e.lower(d, &named)?));
                    define(dst)?;
                    let mut uses = 0;
                    let mut wide = 0;
                    for (s2, f2) in self.stages.iter().zip(flags.iter()) {
                        if let Stage::Epilogue { expr, .. } = s2 {
                            let n = expr.count(dst);
                            if *f2 { uses += n } else { wide += n }
                        }
                    }
                    plan.total = Some(dst.clone());
                    env.retain(|(n, x)| scalar_names.contains(n) || !matches!(x, Expr::Raw(r) if r == n));
                    plan.between.push(Vec::new());
                    let gap = plan.between.last_mut().expect("a gap");
                    if d == Dialect::Cuda && total_sums == 1 && uses <= 1 && wide == 0 {
                        env.push((dst.clone(), Expr::Raw(sum_text.to_string())));
                    } else {
                        if d == Dialect::Cuda {
                            gap.insert(0, format!("float {dst} = {sum_text};"));
                        }
                        env.push((dst.clone(), Expr::Raw(dst.clone())));
                    }
                    plan.passes.push(Vec::new());
                }
                Stage::Gather { dst, src, index } | Stage::Lookup { dst, src, index } => {
                    define(dst)?;
                    let row = self.row_index(d, params, src, index, matches!(st, Stage::Gather { .. }))?;
                    let wide = matches!(st, Stage::Gather { .. });
                    let at = if wide { format!("{row} * WIDTH + i") } else { row };
                    emit!(format!("float {dst} = {src}[{at}];"));
                    env.push((dst.clone(), Expr::Raw(dst.clone())));
                }
                Stage::Scatter { dst, value, index } => {
                    match params.iter().find(|p| p.name == dst) {
                        Some(p) if p.access == Access::Write => {}
                        _ => return Err(format!("scatter to {dst:?}, which is not a written param")),
                    }
                    let row = self.row_index(d, params, dst, index, true)?;
                    let e = env.iter().find(|(k, _)| k == value).map(|(_, x)| x.clone()).ok_or_else(|| format!("scatter of unknown value {value:?}"))?;
                    emit!(format!("{dst}[{row} * WIDTH + i] = {};", e.lower(d, &named)?));
                }
                Stage::TileStore { dst, value, tile } => {
                    match params.iter().find(|p| p.name == dst) {
                        Some(p) if p.access == Access::Write => {}
                        _ => return Err(format!("store to {dst:?}, which is not a written param")),
                    }
                    let e = env.iter().find(|(k, _)| k == value).map(|(_, x)| x.clone()).ok_or_else(|| format!("store of unknown value {value:?}"))?;
                    let at = match lanes {
                        Some(v) => self.lane_text(v, dst, tile.as_ref(), true)?,
                        None => format!("{dst}[{}]", self.index(d, params, dst, tile.as_ref())?),
                    };
                    emit!(format!("{at} = {};", e.lower(d, &named)?));
                }
                Stage::SplitStore { hi, lo, value, tile } => {
                    if d != Dialect::Cuda {
                        return Err("a split store has only a CUDA lowering".into());
                    }
                    for p in [hi, lo] {
                        match params.iter().find(|q| q.name == p) {
                            Some(q) if q.access == Access::Write && q.ty == crate::Scalar::Bf16 => {}
                            _ => return Err(format!("split store to {p:?}, which is not a written bf16 param")),
                        }
                    }
                    let e = env.iter().find(|(k, _)| k == value).map(|(_, x)| x.clone()).ok_or_else(|| format!("store of unknown value {value:?}"))?;
                    let at_hi = self.index(d, params, hi, tile.as_ref())?;
                    let at_lo = self.index(d, params, lo, tile.as_ref())?;
                    emit!(format!("kir_split_bf16({}, {hi}[{at_hi}], {lo}[{at_lo}]);", e.lower(d, &named)?));
                }
            }
        }
        if !self.stages.iter().any(|s| matches!(s, Stage::TileStore { .. } | Stage::Scatter { .. } | Stage::SplitStore { .. })) {
            return Err("compose has no tile_store".into());
        }
        Ok(plan)
    }

    pub fn splits(&self) -> bool {
        self.stages.iter().any(|s| matches!(s, Stage::SplitStore { .. }))
    }

    pub fn emit_cuda(&self, k: &Kernel) -> Result<String, String> {
        let plan = self.plan(Dialect::Cuda, &k.params, None)?;
        let vector = self.vector(&k.params).filter(|v| self.rows.iter == Iter::Block || v.access.iter().any(|l| l.stride > 1));
        let lanes = match &vector {
            Some(v) => Some((v, self.plan(Dialect::Cuda, &k.params, Some(v))?)),
            None => None,
        };
        let slots = lanes.as_ref().and_then(|(v, vp)| self.slots(v, &vp.passes, k.threads));
        let sig: Vec<String> = k
            .params
            .iter()
            .map(|p| {
                let ty = match p.ty {
                    crate::Scalar::I32 => "int",
                    crate::Scalar::Bf16 => "unsigned short",
                    _ => "float",
                };
                format!("{}{ty}* {}", if p.access == Access::Write { "" } else { "const " }, p.name)
            })
            .collect();
        let grid = self.rows.iter == Iter::Grid;
        let row = if grid { "y" } else { "x" };
        let (start, step) = if grid { ("blockIdx.x * blockDim.x + threadIdx.x", "gridDim.x * blockDim.x") } else { ("threadIdx.x", "blockDim.x") };
        let loop_head = format!("for (int i = {start}; i < WIDTH; i += {step})");
        let vector_head = |n: u64| format!("for (int vj = {start}; vj < WIDTH / {n}; vj += {step})");
        let loop_head = loop_head.as_str();
        let mut s = format!("extern \"C\" __global__ void __launch_bounds__({}) {}({}) {{\n    constexpr int WIDTH = {};\n", k.threads, k.name, sig.join(", "), self.width);
        if self.has_sum() {
            s.push_str("    __shared__ float scratch[32];\n");
        }
        match self.rows.address {
            Address::Advance => {
                for (n, m) in &self.rows.per_row {
                    let mul = if *m == 1 { String::new() } else { format!("{m} * ") };
                    s.push_str(&format!("    {n} += (size_t)blockIdx.{row} * {mul}WIDTH;\n"));
                }
            }
            Address::Base => s.push_str(&format!("    size_t base = (size_t)blockIdx.{row} * WIDTH;\n")),
        }
        for (n, stride) in &self.rows.stride {
            s.push_str(&format!("    {n} += (size_t)blockIdx.{row} * {stride};\n"));
        }
        for (n, off) in self.rows.offset.iter().filter(|(_, o)| *o > 0) {
            s.push_str(&format!("    {n} += {off};\n"));
        }
        let scalar_loop = |lines: &[String], indent: &str, head: &str| -> String {
            match lines {
                [one] => format!("{indent}{head} {one}\n"),
                many => format!("{indent}{head} {{\n{}{indent}}}\n", many.iter().map(|l| format!("{indent}    {l}\n")).collect::<String>()),
            }
        };
        let looped = |pass: usize| -> String {
            let scalar = plan.passes.get(pass).map_or(&[][..], |p| p.as_slice());
            let Some((v, vp)) = &lanes else { return scalar_loop(scalar, "    ", loop_head) };
            let mut s = String::from("    if (aligned) {\n");
            let slot = slots.as_ref().filter(|sl| !sl.passes[pass].keep.is_empty() || !sl.passes[pass].reuse.is_empty()).map(|sl| (sl, pass));
            s.push_str(&self.vector_pass(v, &vp.passes[pass], &vector_head(v.lanes), "        ", slot));
            s.push_str("    } else {\n");
            if scalar.iter().any(|l| l.starts_with("ss += ")) {
                let n = v.lanes;
                s.push_str(&format!("        {} {{\n            #pragma unroll\n            for (int lane = 0; lane < {n}; lane++) {{\n                int i = {n} * vj + lane;\n", vector_head(n)));
                for l in scalar {
                    s.push_str(&format!("                {l}\n"));
                }
                s.push_str("            }\n        }\n");
            } else {
                s.push_str(&scalar_loop(scalar, "        ", loop_head));
            }
            s.push_str("    }\n");
            s
        };
        if let Some((v, vp)) = &lanes {
            let all: Vec<String> = vp.passes.iter().flatten().cloned().collect();
            s.push_str(&format!("    const bool aligned = {};\n", self.aligned(v, &all)));
            if let Some(sl) = &slots {
                s.push_str(&self.slot_decls(v, sl));
            }
        }
        if self.has_sum() {
            let sums = plan.passes.len() - 1;
            for (n, between) in plan.between.iter().enumerate().take(sums) {
                s.push_str(if n == 0 { "    float ss = 0.0f;\n" } else { "    ss = 0.0f;\n" });
                s.push_str(&looped(n));
                for l in between {
                    s.push_str(&format!("    {l}\n"));
                }
            }
        }
        s.push_str(&looped(plan.passes.len() - 1));
        s.push_str("}\n\n");
        Ok(s)
    }

    pub fn emit_wgsl(&self, k: &Kernel, header: &str) -> Result<String, String> {
        let plan = self.plan(Dialect::Wgsl, &k.params, None)?;
        let t = k.threads;
        let mut s = String::from(header);
        s.push_str(&format!("const WIDTH: u32 = {}u;\n", self.width));
        for c in self.consts.iter().filter(|c| c.wgsl_const) {
            s.push_str(&format!("const {}: f32 = {};\n", c.name.to_uppercase(), lit(c.value)));
        }
        match self.rows.iter {
            Iter::Block => {
                let sum = self.sum.ok_or_else(|| format!("{}: WGSL block rows need a block_sum", k.name))?;
                if self.rows.address != Address::Advance {
                    return Err(format!("{}: WGSL block rows need advance addressing", k.name));
                }
                let total = plan.total.clone().unwrap_or_default();
                let (builtins, scratch, reduce) = match sum {
                    BlockSum::SharedTree => (
                        "@builtin(local_invocation_index) li: u32".to_string(),
                        format!("var<workgroup> red: array<f32, {t}>;\n"),
                        format!(
                            "    red[li] = ss;
    workgroupBarrier();
    for (var s = {half}u; s > 0u; s >>= 1u) {{
        if (li < s) {{
            red[li] += red[li + s];
        }}
        workgroupBarrier();
    }}
    let {total} = red[0];
",
                            half = t / 2
                        ),
                    ),
                    BlockSum::Subgroup => {
                        if t > 128 * k.target.warp_size.max(1) {
                            return Err(format!("{}: too many subgroups for the scratch array", k.name));
                        }
                        (
                            "@builtin(local_invocation_index) li: u32, @builtin(subgroup_id) sg: u32, @builtin(subgroup_invocation_id) lane: u32, @builtin(num_subgroups) sgs: u32".to_string(),
                            "var<workgroup> red: array<f32, 128>;\n".to_string(),
                            format!(
                                "    let part = subgroupAdd(ss);
    if (lane == 0u) {{
        red[sg] = part;
    }}
    workgroupBarrier();
    var {total} = 0.0;
    for (var i = 0u; i < sgs; i++) {{
        {total} += red[i];
    }}
"
                            ),
                        )
                    }
                    BlockSum::WarpShuffle => return Err(format!("{}: block sum {sum:?} has no WGSL snippet", k.name)),
                };
                s.push_str(&format!(
                    "{scratch}
@compute @workgroup_size({t})
fn main(@builtin(workgroup_id) wid: vec3<u32>, {builtins}) {{
    let t = wid.x;
    let src = (p.a.x + t) * WIDTH;
    let dst = (p.a.y + t) * WIDTH;
    var ss = 0.0;
"
                ));
                let looped = |lines: &[String]| -> String {
                    format!("    for (var i = li; i < WIDTH; i += {t}u) {{\n{}    }}\n", lines.iter().map(|l| format!("        {l}\n")).collect::<String>())
                };
                s.push_str(&looped(&plan.passes[0]));
                s.push_str(&reduce);
                for l in plan.between.first().into_iter().flatten() {
                    s.push_str(&format!("    {l}\n"));
                }
                s.push_str(&looped(plan.final_pass()));
                s.push_str("}\n");
            }
            Iter::Grid => {
                if self.has_sum() {
                    return Err(format!("{}: a block_sum needs block iteration", k.name));
                }
                s.push_str(&format!(
                    "
@compute @workgroup_size({t})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let idx = gid.x + gid.y * 8388608u;
    if (idx >= p.a.x * WIDTH) {{
        return;
    }}
    let t = idx / WIDTH;
    let i = idx % WIDTH;
"
                ));
                for l in plan.final_pass() {
                    s.push_str(&format!("    {l}\n"));
                }
                s.push_str("}\n");
            }
        }
        Ok(s)
    }

    pub fn emit_msl(&self, k: &Kernel, head: &str) -> Result<String, String> {
        let plan = self.plan(Dialect::Msl, &k.params, None)?;
        let t = k.threads;
        let mut s = String::from(head);
        s.push_str(&format!("    constexpr uint WIDTH = {}u;\n", self.width));
        for c in self.consts.iter().filter(|c| c.wgsl_const) {
            s.push_str(&format!("    constexpr float {} = {}f;\n", c.name.to_uppercase(), lit(c.value)));
        }
        if self.has_sum() {
            let sum = self.sum.expect("a sum");
            s.push_str(&format!("    {}", crate::msl::scratch(sum, k)));
        }
        match self.rows.iter {
            Iter::Block => {
                let sum = self.sum.ok_or_else(|| format!("{}: MSL block rows need a block_sum", k.name))?;
                match self.rows.address {
                    Address::Advance => {
                        for (n, m) in &self.rows.per_row {
                            let mul = if *m == 1 { String::new() } else { format!("{m}u * ") };
                            s.push_str(&format!("    {n} += (ulong)wid.x * {mul}WIDTH;\n"));
                        }
                        for (n, stride) in &self.rows.stride {
                            s.push_str(&format!("    {n} += (ulong)wid.x * {stride}u;\n"));
                        }
                        for (n, off) in self.rows.offset.iter().filter(|(_, o)| *o > 0) {
                            s.push_str(&format!("    {n} += {off}u;\n"));
                        }
                    }
                    Address::Base => {
                        s.push_str("    ulong base = (ulong)wid.x * WIDTH;\n");
                    }
                }
                let total = plan.total.clone().unwrap_or_default();
                s.push_str("    float ss = 0.0f;\n");
                let looped = |lines: &[String]| -> String {
                    format!(
                        "    for (uint i = lid.x; i < WIDTH; i += {t}u) {{\n{}    }}\n",
                        lines.iter().map(|l| format!("        {l}\n")).collect::<String>()
                    )
                };
                s.push_str(&looped(&plan.passes[0]));
                s.push_str(&crate::msl::reduce(t, sum, &total));
                for l in plan.between.first().into_iter().flatten() {
                    s.push_str(&format!("    {l}\n"));
                }
                s.push_str(&looped(plan.final_pass()));
            }
            Iter::Grid => {
                if self.has_sum() {
                    return Err(format!("{}: a block_sum needs block iteration", k.name));
                }
                s.push_str(&format!(
                    "    if (gid.x >= p.a[0] * WIDTH) {{\n        return;\n    }}\n    uint t = gid.x / WIDTH;\n    uint i = gid.x % WIDTH;\n    uint idx = gid.x;\n"
                ));
                for l in plan.final_pass() {
                    s.push_str(&format!("    {l}\n"));
                }
            }
        }
        s.push_str("}\n\n");
        Ok(s)
    }
}
