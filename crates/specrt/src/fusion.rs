use crate::gemm::{self, GGML_GEMV_THREADS, GemmPath, ggml_gemv_rows};
use crate::plan::{Buf, Op, Phase, Plan, QuantSource, Weight, weight_kind};
use crate::signature::{Class, Count, Form, Place, Rows, Signer, Tensor, key, ranked, sections};
use crate::spec::{Quant, Spec};
use anyhow::Result;
use kir::gemm::Epilogue;
use kir::heavy::{BASE_REGS, acc_regs};
use kir::ir::Ix;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

const CUDA_GBS: f64 = 1600.0;
const CUDA_LAUNCH_US: f64 = 2.0;
const CUDA_ROUND_TRIP_US: f64 = 0.8;
const CUDA_REREAD_RATE: f64 = 0.25;
const WGSL_GBS: f64 = 200.0;
const MSL_GBS: f64 = WGSL_GBS;
const MSL_LAUNCH_US: f64 = WGSL_LAUNCH_US;
const MSL_ROUND_TRIP_US: f64 = WGSL_ROUND_TRIP_US;
const WGSL_LAUNCH_US: f64 = 5.0;
const WGSL_ROUND_TRIP_US: f64 = 2.0;
const FP4_ACT_GROUP: usize = 16;
const CONV_THREADS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Costs {
    pub launch_bytes: u64,
    pub round_trip_bytes: u64,
    pub reread_rate: f64,
    pub reread_overlap: f64,
    pub smem_limit: u64,
    pub max_regs: u32,
    pub peak_flops_per_byte: Option<f64>,
}

fn us_bytes(us: f64, gbs: f64) -> u64 {
    (us * gbs * 1e3) as u64
}

impl Costs {
    pub fn with_compute(self, tflops: f64, gbs: f64) -> Costs {
        Costs { peak_flops_per_byte: Some(tflops * 1e12 / (gbs * 1e9)), ..self }
    }

    pub fn time_bytes(&self, bytes: u64, flops: u64) -> u64 {
        match self.peak_flops_per_byte {
            Some(ridge) => bytes.max((flops as f64 / ridge) as u64),
            None => bytes,
        }
    }

    pub fn compute_bound(&self, bytes: u64, flops: u64) -> bool {
        self.peak_flops_per_byte.is_some_and(|ridge| flops as f64 / ridge > bytes as f64)
    }

    pub fn for_target(t: &kir::Target) -> Costs {
        match t.language {
            kir::Language::Cuda => Costs {
                launch_bytes: us_bytes(CUDA_LAUNCH_US, CUDA_GBS),
                round_trip_bytes: us_bytes(CUDA_ROUND_TRIP_US, CUDA_GBS),
                reread_rate: CUDA_REREAD_RATE,
                reread_overlap: 1.0,
                smem_limit: t.smem_limit as u64,
                max_regs: t.max_regs,
                peak_flops_per_byte: None,
            },
            kir::Language::Msl => Costs {
                launch_bytes: us_bytes(MSL_LAUNCH_US, MSL_GBS),
                round_trip_bytes: us_bytes(MSL_ROUND_TRIP_US, MSL_GBS),
                reread_rate: 1.0,
                reread_overlap: 0.0,
                smem_limit: t.smem_limit as u64,
                max_regs: t.max_regs,
                peak_flops_per_byte: None,
            },
            kir::Language::Wgsl | kir::Language::Hip => Costs {
                launch_bytes: us_bytes(WGSL_LAUNCH_US, WGSL_GBS),
                round_trip_bytes: us_bytes(WGSL_ROUND_TRIP_US, WGSL_GBS),
                reread_rate: 1.0,
                reread_overlap: 0.0,
                smem_limit: t.smem_limit as u64,
                max_regs: t.max_regs,
                peak_flops_per_byte: None,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    Tile { cols: usize },
    Flat { cols: usize },
    Split { serial: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub col_blocks: usize,
    pub rows_block: usize,
    pub cols: usize,
    pub serial: usize,
    pub flat: bool,
    pub smem: u64,
    pub regs: u32,
    pub k_tile: Option<usize>,
}

impl Geometry {
    pub fn tiled(cols: usize, col_blocks: usize, rows_block: usize) -> Geometry {
        Geometry { col_blocks, rows_block, cols, serial: 0, flat: false, smem: 0, regs: BASE_REGS, k_tile: None }
    }

    pub fn owner(&self) -> Owner {
        match (self.serial, self.flat) {
            (s, _) if s > 0 => Owner::Split { serial: s },
            (_, true) => Owner::Flat { cols: self.cols },
            _ => Owner::Tile { cols: self.cols },
        }
    }

    pub fn split(&self) -> Option<usize> {
        (self.serial > 0).then_some(self.serial)
    }

    fn own(&self, width: usize) -> Own {
        match self.owner() {
            Owner::Split { .. } => Own::Partial(self.cols.max(1)),
            Owner::Flat { cols } => Own::Window(gcd(cols, width.max(1)).max(1)),
            Owner::Tile { cols } => Own::Window(cols.max(1)),
        }
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

const UNOWNED: u32 = u32::MAX;

#[derive(Debug, PartialEq, Eq)]
struct Assign {
    block: Vec<u32>,
    end: Vec<usize>,
    owned: usize,
}

impl Assign {
    fn new(block: Vec<u32>, owned: usize) -> Assign {
        let mut end = vec![0; block.len()];
        for x in (0..block.len()).rev() {
            end[x] = if x + 1 < block.len() && block[x + 1] == block[x] { end[x + 1] } else { x };
        }
        Assign { block, end, owned }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Own {
    Whole,
    Window(usize),
    Assign(Rc<Assign>),
    Partial(usize),
    Scattered,
}

impl Own {
    fn range(&self, x: usize, span: usize, width: usize) -> Option<u32> {
        let last = x.checked_add(span.max(1) - 1).filter(|&l| l < width)?;
        match self {
            Own::Window(w) => (x / w == last / w).then_some((x / w) as u32),
            Own::Assign(a) => (a.end[x] >= last && a.block[x] != UNOWNED).then_some(a.block[x]),
            Own::Whole | Own::Partial(_) | Own::Scattered => None,
        }
    }

    fn owned(&self) -> usize {
        match self {
            Own::Window(w) | Own::Partial(w) => *w,
            Own::Assign(a) => a.owned,
            Own::Whole | Own::Scattered => 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Map {
    pub lo: usize,
    pub hi: usize,
    pub reads: Vec<Ix>,
    pub span: usize,
    pub out: usize,
    pub col: Ix,
    pub row: Ix,
    pub need: usize,
}

impl Map {
    pub fn new(lo: usize, hi: usize, reads: Vec<Ix>, span: usize, col: Ix) -> Map {
        Map { lo, hi, reads, span: span.max(1), out: 0, col, row: Ix::var("t"), need: span.max(1) }
    }

    pub fn identity(lo: usize, hi: usize) -> Map {
        Map::new(lo, hi, vec![Ix::var("c")], 1, Ix::var("c"))
    }

    pub fn into(self, out: usize, col: Ix, row: Ix) -> Map {
        Map { out, col, row, ..self }
    }

    pub fn needing(self, need: usize) -> Map {
        Map { need, ..self }
    }

    fn scattered(&self) -> bool {
        self.row != Ix::var("t")
    }

    fn is_identity(&self, width: usize) -> bool {
        self.lo == 0 && self.hi == width && self.span == 1 && self.reads == [Ix::var("c")] && self.col == Ix::var("c") && self.out == 0 && !self.scattered()
    }

    fn block(&self, c: usize, own: &Own, width: usize) -> Option<u32> {
        let mut k = None;
        for r in &self.reads {
            let b = own.range(at(r, c)?, self.span, width)?;
            if k.is_some_and(|k| k != b) {
                return None;
            }
            k = Some(b);
        }
        k
    }
}

fn at(ix: &Ix, c: usize) -> Option<usize> {
    ix.eval(&|n| (n == "c").then_some(c as i64)).ok().and_then(|v| usize::try_from(v).ok())
}

fn value_name(t: &Tensor) -> String {
    let d = t.describe();
    d.split(" [").next().unwrap_or(&d).to_string()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Edge {
    InTile,
    Recompute,
    GridBarrier,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dim {
    Rows,
    Cols,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Whole,
    Quant,
    Dequant,
    Main,
    Reduce,
    Residual,
    Act,
    QkNorm,
    Rope,
    KvWrite,
    Split,
    Combine,
    Stats,
    Apply,
    Resample,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Unit {
    pub label: String,
    pub op: usize,
    pub part: Part,
    pub class: Class,
    pub reads: Vec<Tensor>,
    pub writes: Vec<Tensor>,
    pub launches: usize,
    pub geometry: Option<Geometry>,
    pub barrier: bool,
    pub bound: bool,
    pub row: usize,
    pub flops: u64,
    pub maps: Vec<Map>,
    pub tilings: Vec<(Geometry, u64)>,
    pub history: usize,
}

impl Unit {
    pub fn new(label: impl Into<String>, op: usize, class: Class, reads: Vec<Tensor>, writes: Vec<Tensor>) -> Unit {
        let row = writes.first().map_or(1, |t| t.cols);
        Unit {
            label: label.into(),
            op,
            part: Part::Whole,
            class,
            reads,
            writes,
            launches: 1,
            geometry: None,
            barrier: false,
            bound: matches!(class, Class::Attention | Class::Scan),
            row,
            flops: 0,
            maps: Vec::new(),
            tilings: Vec::new(),
            history: 0,
        }
    }

    pub fn with_history(self, history: usize) -> Unit {
        Unit { history, ..self }
    }

    pub fn with_maps(self, maps: Vec<Map>) -> Unit {
        Unit { maps, ..self }
    }

    pub fn column_maps(&self) -> Vec<Map> {
        if !self.maps.is_empty() {
            return self.maps.clone();
        }
        let (Some(r), Some(w)) = (self.reads.first(), self.writes.first()) else { return Vec::new() };
        let (rc, wc) = (r.cols.max(1), w.cols.max(1));
        let c = Ix::var("c");
        if self.class == Class::RowReduce {
            let group = match () {
                _ if rc == wc => self.row.clamp(1, rc),
                _ if rc.is_multiple_of(wc) => rc / wc,
                _ => return vec![Map::new(0, wc, vec![Ix::lit(0)], rc, c)],
            };
            let read = if rc == wc { c.clone().over(group as i64).times(group as i64) } else { c.clone().times(group as i64) };
            return vec![Map::new(0, wc, vec![read], group, c)];
        }
        match () {
            _ if rc == wc => vec![Map::identity(0, wc)],
            _ if rc.is_multiple_of(wc) => vec![Map::new(0, wc, vec![c.clone().times((rc / wc) as i64)], rc / wc, c)],
            _ if wc.is_multiple_of(rc) => vec![Map::new(0, wc, vec![c.clone().over((wc / rc) as i64)], 1, c)],
            _ => vec![Map::new(0, wc, vec![Ix::lit(0)], rc, c)],
        }
    }

    pub fn with_part(self, part: Part) -> Unit {
        Unit { part, ..self }
    }

    pub fn with_row(self, row: usize) -> Unit {
        Unit { row, ..self }
    }

    pub fn with_geometry(self, g: Option<Geometry>) -> Unit {
        Unit { geometry: g, ..self }
    }

    pub fn with_tilings(self, tilings: Vec<(Geometry, u64)>) -> Unit {
        Unit { tilings, ..self }
    }

    fn heavy(&self) -> bool {
        matches!(self.class, Class::Gemm | Class::Attention | Class::Scan)
    }

    fn anchored(&self) -> bool {
        self.heavy() || self.geometry.is_some()
    }

    fn light(&self) -> bool {
        matches!(self.class, Class::Elementwise | Class::RowReduce | Class::GridReduce)
    }

    fn resample(&self) -> bool {
        self.part == Part::Resample
    }

    fn opaque(&self) -> bool {
        self.launches != 1 || !(self.light() || self.heavy() || self.resample())
    }

    fn regs(&self) -> u32 {
        match (self.geometry, self.class) {
            (Some(g), _) => g.regs,
            (None, Class::RowReduce | Class::GridReduce) => 8,
            _ => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    Prologue,
    Epilogue,
    Light,
    Pair,
    Fill,
    Split,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reason {
    SlotFit(Box<Reason>),
    Opaque,
    TwoHeavy,
    Barrier,
    Boundary,
    Rows,
    Schedule,
    Path,
    NotElementwise,
    Ownership { owned: usize, row: usize },
    Readers,
    Smem { need: u64, limit: u64 },
    Regs { need: u32, limit: u32 },
    Cost,
    Outscored { by: Vec<String>, saving: u64 },
    NoKernel,
    ComputeBound,
    GridBarrier,
    Layout,
    Footprint { value: String, dim: Dim, need: usize, owned: usize },
    Duplicated,
    Live,
}

impl Reason {
    pub fn describe(&self) -> String {
        match self {
            Reason::SlotFit(inner) => format!("slot fit split, the fused group {}", inner.describe()),
            Reason::Opaque => "a unit is several launches or has no kernel geometry".into(),
            Reason::TwoHeavy => "a group holds at most one op with its own block geometry".into(),
            Reason::Barrier => "the consumer waits on a device-wide barrier".into(),
            Reason::Boundary => "attention and scan units fuse only inside their own op".into(),
            Reason::Rows => "the consumer reads earlier token rows, which other row blocks write".into(),
            Reason::Schedule => "the row reductions do not share a row schedule".into(),
            Reason::Path => "another group sits on a path between them".into(),
            Reason::NotElementwise => "an epilogue takes only elementwise and row ops".into(),
            Reason::Ownership { owned, row } => format!("a block owns {owned} columns of the accumulator, the consumer needs {row}"),
            Reason::Readers => "the intermediate has readers outside the group or is live after it".into(),
            Reason::Smem { need, limit } => format!("needs {need} bytes of shared memory, the target has {limit}"),
            Reason::Regs { need, limit } => format!("needs {need} registers per thread, the target has {limit}"),
            Reason::Cost => "the penalty is at least the saving".into(),
            Reason::Outscored { by, saving } => format!("{} saves more ({saving}) with the same units", by.join(" + ")),
            Reason::NoKernel => "the passes emit no kernel that runs these ops as one".into(),
            Reason::ComputeBound => "the GEMM is compute bound, so a norm prologue sits on its critical load path ([runtime] compute_prologue turns it on)".into(),
            Reason::GridBarrier => "a grid reduction is complete only after every block ran, so its readers run in a later launch".into(),
            Reason::Layout => "an index map folds only into the tile load of an implicit GEMM".into(),
            Reason::Footprint { value, dim, need, owned } => {
                format!("a consumer block reads {value} {} in windows of {need}, its producer block writes windows of {owned}", if *dim == Dim::Rows { "rows" } else { "columns" })
            }
            Reason::Duplicated => "a duplicated prologue reaches only heavy consumers; a light reader would need its own copy".into(),
            Reason::Live => "a duplicated prologue keeps no store, and its output is live after the group".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub rule: Rule,
    pub producer: Vec<String>,
    pub consumers: Vec<Vec<String>>,
    pub saving: u64,
    pub penalty: u64,
    pub verdict: Result<(), Reason>,
    pub edges: Vec<(String, String, Edge)>,
}

impl Decision {
    pub fn describe(&self) -> String {
        let consumers: Vec<String> = self.consumers.iter().map(|c| c.join(" + ")).collect();
        let head = format!("{:?} {} -> {}: saves {} penalty {}", self.rule, self.producer.join(" + "), consumers.join(" | "), self.saving, self.penalty);
        match &self.verdict {
            Ok(()) => head,
            Err(r) => format!("{head}, {}", r.describe()),
        }
    }

    pub fn involves(&self, producer: &str, consumer: &str) -> bool {
        self.producer.iter().any(|p| p == producer) && self.consumers.iter().any(|c| c.iter().any(|u| u == consumer))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub units: Vec<String>,
    pub members: Vec<usize>,
    pub ops: Vec<usize>,
    pub launches: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Best,
    Worst,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Probe {
    pub cap: usize,
    pub order: Order,
}

impl Probe {
    pub fn exhaustive(cap: usize) -> Probe {
        Probe { cap, order: Order::Best }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Search {
    pub greedy: u64,
    pub best: u64,
    pub states: usize,
    pub capped: bool,
    pub split: bool,
    pub greedy_only: Vec<Vec<String>>,
    pub best_only: Vec<Vec<String>>,
}

impl Search {
    pub fn gap(&self) -> f64 {
        if self.best == 0 { 0.0 } else { self.best.saturating_sub(self.greedy) as f64 * 100.0 / self.best as f64 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SectionFusion {
    pub name: String,
    pub repeats: usize,
    pub units: Vec<Unit>,
    pub groups: Vec<Group>,
    pub fused: Vec<Decision>,
    pub rejected: Vec<Decision>,
    pub launches_before: usize,
    pub launches_after: usize,
    pub search: Option<Search>,
}

impl SectionFusion {
    pub fn group_of(&self, label: &str) -> Vec<&Group> {
        self.groups.iter().filter(|g| g.units.iter().any(|u| u == label)).collect()
    }

    pub fn rejected_between(&self, producer: &str, consumer: &str) -> Option<&Decision> {
        self.rejected.iter().find(|d| d.involves(producer, consumer))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FusionReport {
    pub phase: Phase,
    pub count: Count,
    pub costs: Costs,
    pub sections: Vec<SectionFusion>,
    pub capture: Vec<CaptureSection>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CaptureSection {
    pub name: String,
    pub groups: Vec<Vec<(usize, String)>>,
}

impl FusionReport {
    pub fn section(&self, name: &str) -> Option<&SectionFusion> {
        self.sections.iter().find(|s| s.name == name)
    }

    pub fn render(&self) -> String {
        let c = &self.count;
        let mut out = format!("fusion {:?} tokens {} context {} launch cost {} bytes, dry run\n", self.phase, c.tokens, c.context, self.costs.launch_bytes);
        for s in &self.sections {
            out.push_str(&format!("\n== {} (x{}) launches {} -> {}\n", s.name, s.repeats, s.launches_before, s.launches_after));
            for g in &s.groups {
                out.push_str(&format!("  group [{}] launches {}\n", g.units.join(" + "), g.launches));
            }
            for d in &s.fused {
                out.push_str(&format!("  fused {}\n", d.describe()));
            }
            for d in &s.rejected {
                out.push_str(&format!("  kept apart {}\n", d.describe()));
            }
        }
        for c in &self.capture {
            out.push_str(&format!("\n== {} capture groups\n", c.name));
            for g in &c.groups {
                let members: Vec<String> = g.iter().map(|(i, l)| format!("{i} {l}")).collect();
                out.push_str(&format!("  one launch group [{}]\n", members.join(" | ")));
            }
        }
        out
    }
}

struct Lower<'a> {
    spec: &'a Spec,
    signer: &'a Signer<'a>,
    target: &'a kir::Target,
    count: Count,
    phase: Phase,
    layer: usize,
    units: Vec<Unit>,
    internal: BTreeSet<Place>,
}

impl Lower<'_> {
    fn local(&mut self, name: String, rows: Rows, cols: usize, form: Form) -> Tensor {
        let t = Tensor::new(Place::Local(name), rows, cols, form);
        self.internal.insert(t.place.clone());
        t
    }

    fn geometry(&self, weight: Weight, quant: QuantSource, tokens: usize, n: usize, k: usize) -> Option<(Geometry, GemmPath, Vec<(Geometry, u64)>)> {
        if self.target.language == kir::Language::Wgsl {
            let (per, rows_block) = if tokens == 1 { (kir::wgsl::SG_ROWS as usize, 1) } else { (kir::wgsl::TILE_ROWS as usize, tokens.min(kir::wgsl::TILE_TOKENS as usize)) };
            return Some((Geometry::tiled(per, n.div_ceil(per), rows_block), GemmPath::Mma, Vec::new()));
        }
        let q = quant.resolve_for(self.spec, self.layer, weight);
        let kind = weight_kind(self.spec, q);
        let choice = gemm::select(self.spec, self.target, weight.name(), tokens, kind).ok()?;
        let gemv = tokens == 1 && self.phase == Phase::Decode && choice.path != GemmPath::Ggv;
        if gemv || choice.path == GemmPath::Ggv {
            let (threads, rows) = match () {
                _ if !gemv => (GGML_GEMV_THREADS, ggml_gemv_rows(n)),
                _ if q == Quant::Nvfp4G16 => (gemm::FP4_GEMV_THREADS, 1),
                _ => (kir::gemv::GEMV_THREADS, 1),
            };
            let warps = threads as usize / 32;
            let bytes = (n * k) as f64 * kind.format().bytes_per_weight();
            let time = |cols: usize| bytes / (n.div_ceil(cols) as f64 / self.target.sm_count.max(1) as f64).min(1.0);
            let per = warps * rows;
            let alts = (1..)
                .map(|j| per << j)
                .take_while(|&c| c < 2 * n)
                .map(|c| (Geometry { regs: BASE_REGS + (c / warps) as u32, ..Geometry::tiled(c, n.div_ceil(c), 1) }, (time(c) - time(per)).max(0.0) as u64))
                .collect();
            return Some((Geometry::tiled(per, n.div_ceil(per), 1), if gemv { GemmPath::Mma } else { GemmPath::Ggv }, alts));
        }
        let g = self.geometry_of(&choice, tokens, n, k)?;
        let base = gemm::estimate(self.spec, self.target, &choice, tokens);
        if !base.is_finite() {
            return Some((g, choice.path, Vec::new()));
        }
        let alts = gemm::tilings(self.spec, self.target, weight.name(), tokens, kind, choice.path)
            .into_iter()
            .filter_map(|(c, e)| self.geometry_of(&c, tokens, n, k).map(|a| (a, e)))
            .filter(|(a, e)| a.cols > g.cols && a.serial == g.serial && e.is_finite())
            .map(|(a, e)| (a, (e - base).max(0.0) as u64))
            .collect();
        Some((g, choice.path, alts))
    }

    fn geometry_of(&self, choice: &gemm::KernelChoice, tokens: usize, n: usize, k: usize) -> Option<Geometry> {
        let t = self.target;
        Some(match choice.path {
            GemmPath::F8b | GemmPath::F4b | GemmPath::Ggr => {
                let kernel = choice.kernel.as_ref()?;
                let b = kernel.batch_shape()?;
                let splits = if choice.path == GemmPath::Ggr { b.ggml_splits(t, n, k) } else { b.splits(t, n, k) };
                let rows = b.rows();
                Geometry {
                    col_blocks: n.div_ceil(rows) * splits,
                    rows_block: b.tokens.min(tokens),
                    cols: rows,
                    serial: if splits > 1 { splits } else { 0 },
                    flat: false,
                    smem: b.smem() as u64,
                    regs: acc_regs(b.tokens * rows, b.threads()),
                    k_tile: None,
                }
            }
            GemmPath::Rows => Geometry { regs: BASE_REGS + tokens as u32, ..Geometry::tiled(1, n, tokens) },
            GemmPath::F8s | GemmPath::F4s => {
                let s = choice.kernel.as_ref()?.swap_shape()?;
                let splits = s.splits(t, n, k);
                let rows = s.rows();
                Geometry {
                    col_blocks: n.div_ceil(rows) * splits,
                    rows_block: s.tokens.min(tokens),
                    cols: rows,
                    serial: if splits > 1 { splits } else { 0 },
                    flat: false,
                    smem: 0,
                    regs: acc_regs(s.tokens * rows * s.depth, s.threads()),
                    k_tile: None,
                }
            }
            _ => {
                let tile = choice.tile;
                let kernel = choice.kernel.as_ref()?;
                Geometry { smem: kernel.smem_bytes as u64, regs: acc_regs(tile.bm * tile.bn, kernel.threads), ..Geometry::tiled(tile.bn, n.div_ceil(tile.bn), tile.bm.min(tokens)) }
            }
        })
    }

    fn linear(&mut self, i: usize, op: &Op, weight: Weight, quant: QuantSource, output: Buf) -> Result<()> {
        let sig = self.signer.signature(op, self.layer)?;
        let s = gemm::linear_shape(self.spec, weight.name());
        let out = sig.writes[0].clone();
        let tokens = self.count.rows(out.rows).max(1);
        let label = op.label();
        let residual = s.epi == Epilogue::Residual;
        let act = matches!(s.epi, Epilogue::Act | Epilogue::Map) && output.holds_activation();
        let Some((geo, path, alts)) = self.geometry(weight, quant, tokens, s.n, s.k) else {
            let mut u = Unit::new(label, i, sig.class, sig.reads, sig.writes).with_part(Part::Main);
            u.launches = 0;
            self.units.push(u);
            return Ok(());
        };
        let mut reads: Vec<Tensor> = sig.reads.iter().filter(|t| !(residual && t.place == out.place)).cloned().collect();
        let quantised = match path {
            GemmPath::F4a | GemmPath::F4s => Some((Form::Weight(Quant::Nvfp4G16), FP4_ACT_GROUP)),
            GemmPath::F8a | GemmPath::F8s => Some(match gemm::policy(self.spec).fp8_weights {
                Some(kir::gemm::Fp8Scale::Block) => (Form::Weight(Quant::Fp8Block128), kir::gemm::FP8_BLOCK),
                _ => (Form::Weight(Quant::Fp8Channel), s.k),
            }),
            _ => None,
        };
        if let Some((form, row)) = quantised {
            let input = reads[0].clone();
            let t = self.local(format!("{label} act quant"), input.rows, s.k, form);
            self.units.push(Unit::new(format!("{label} quant"), i, Class::RowReduce, vec![input], vec![t.clone()]).with_row(row).with_part(Part::Quant));
            reads[0] = t;
        } else if path == GemmPath::Ggb || path == GemmPath::Affb {
            let w = reads[1].clone();
            let staged = self.local(format!("{label} dequant"), Rows::Fixed(s.n), s.k, Form::Bf16);
            self.units.push(Unit::new(format!("{label} dequant"), i, Class::Gather, vec![w], vec![staged.clone()]).with_part(Part::Dequant));
            reads[1] = staged;
        }
        let result = if residual || act { self.local(format!("{label} acc"), out.rows, s.n, Form::F32) } else { out.clone() };
        match geo.split() {
            Some(serial) => {
                let parts = self.local(format!("{label} parts"), out.rows, s.n * serial, Form::F32);
                self.units.push(Unit::new(label.clone(), i, Class::Gemm, reads, vec![parts.clone()]).with_geometry(Some(geo)).with_tilings(alts).with_part(Part::Main));
                let block = gemm::BATCH_REDUCE_BLOCK;
                let reduce = Geometry { flat: true, ..Geometry::tiled(block, (tokens * s.n).div_ceil(block), 1) };
                self.units.push(Unit::new(format!("{label} reduce"), i, Class::Elementwise, vec![parts], vec![result.clone()]).with_geometry(Some(reduce)).with_part(Part::Reduce));
            }
            None => self.units.push(Unit::new(label.clone(), i, Class::Gemm, reads, vec![result.clone()]).with_geometry(Some(geo)).with_tilings(alts).with_part(Part::Main)),
        }
        if residual {
            self.units.push(Unit::new(format!("{label} residual"), i, Class::Elementwise, vec![result, out.clone()], vec![out]).with_part(Part::Residual));
        } else if act {
            self.units.push(Unit::new(format!("{label} act"), i, Class::Elementwise, vec![result], vec![out]).with_part(Part::Act));
        }
        Ok(())
    }

    fn head_maps(&self) -> (usize, Vec<Map>, Vec<Map>) {
        let a = &self.spec.attention;
        let (hd, rot) = (a.head_dim.max(1), self.spec.rotary_dim().max(2));
        let roped = self.spec.q_dim() + self.spec.kv_dim();
        let width = self.spec.qkv_rows();
        let c = Ix::var("c");
        let head = c.clone().over(hd as i64).times(hd as i64);
        let (partner, need) = match self.spec.rope.style {
            crate::spec::RopeStyle::Neox => (head.clone().plus(c.clone().modulo(hd as i64).plus(Ix::lit(rot as i64 / 2)).modulo(rot as i64)), rot),
            crate::spec::RopeStyle::Pairs => (c.clone().over(2).times(2).plus(c.clone().plus(Ix::lit(1)).modulo(2)), 2),
        };
        let rest = Map::identity(roped, width);
        let rope = vec![Map::new(0, roped, vec![c.clone(), partner], 1, c.clone()).needing(need), rest.clone()];
        let norm = vec![Map::new(0, roped, vec![head], hd, c), rest];
        (width, rope, norm)
    }

    fn kv_maps(&self, caches: usize) -> Vec<Map> {
        let a = &self.spec.attention;
        let (q, kv, hd) = (self.spec.q_dim(), self.spec.kv_dim(), a.head_dim.max(1));
        let c = Ix::var("c");
        let slot = Ix::var("page").times(crate::codegen::PAGE as i64).plus(Ix::var("slot"));
        let scaled = self.spec.runtime.kv_dtype.is_fp8();
        (0..2)
            .map(|j| {
                let lo = q + j * kv;
                let (read, span) = if scaled { (c.clone().over(hd as i64).times(hd as i64), hd) } else { (c.clone(), 1) };
                let out = j.min(caches.saturating_sub(1));
                let col = if caches > 1 { c.clone().plus(Ix::lit(-(lo as i64))) } else { c.clone().plus(Ix::lit(-(q as i64))) };
                Map::new(lo, lo + kv, vec![read], span, c.clone()).into(out, col, slot.clone())
            })
            .collect()
    }

    fn rope(&mut self, i: usize) {
        let a = &self.spec.attention;
        let qkv = self.signer.qkv();
        let (_, rope_maps, norm_maps) = self.head_maps();
        let mut src = qkv.clone();
        if a.qk_norm && !a.qk_norm_full {
            let normed = self.local("qk normed".into(), Rows::Tokens, qkv.cols, Form::F32);
            let mut reads = vec![qkv.clone()];
            reads.extend(self.signer.qk_weights());
            self.units.push(Unit::new("qk norm", i, Class::RowReduce, reads, vec![normed.clone()]).with_row(a.head_dim).with_part(Part::QkNorm).with_maps(norm_maps));
            src = normed;
        }
        self.units.push(Unit::new("rope", i, Class::Elementwise, vec![src], vec![qkv.clone()]).with_part(Part::Rope).with_maps(rope_maps));
        let caches = self.signer.caches(self.layer, Rows::Tokens);
        if !caches.is_empty() {
            let maps = self.kv_maps(caches.len());
            self.units.push(Unit::new("kv write", i, Class::Elementwise, vec![qkv], caches).with_part(Part::KvWrite).with_maps(maps));
        }
    }

    fn delta(&mut self, i: usize, op: &Op) -> Result<()> {
        let sig = self.signer.signature(op, self.layer)?;
        let Some(la) = self.signer.delta_shape() else {
            self.units.push(Unit::new(op.label(), i, sig.class, sig.reads, sig.writes));
            return Ok(());
        };
        let hd = la.head;
        let c = Ix::var("c");
        let head = c.clone().over(hd as i64).times(hd as i64);
        let label = op.label();
        let value_dim = la.value_heads * la.value_head;
        match *op {
            Op::GdnConv => {
                let width = la.conv_width;
                let tile = CONV_THREADS.min(width);
                let history = la.history;
                let (window, state) = (&sig.writes[0], sig.writes[1..].to_vec());
                let conv = Unit::new(label.clone(), i, Class::Elementwise, sig.reads.clone(), vec![window.clone()])
                    .with_geometry(Some(Geometry::tiled(tile, width.div_ceil(tile), 1)))
                    .with_maps(vec![Map::identity(0, width)])
                    .with_history(history);
                self.units.push(conv);
                self.units.push(Unit::new(format!("{label} keep"), i, Class::Elementwise, vec![sig.reads[0].clone()], state).with_history(history));
            }
            Op::GdnScan => {
                let d = la.value_head;
                let tuning = kir::linear::LinearTuning::for_target(self.target);
                let chunks = self.local("delta chunks".into(), Rows::Tokens, la.value_heads * (4 * d + tuning.chunk + 1), Form::F32);
                let ssm: Vec<Tensor> = sig.reads.iter().filter(|t| matches!(t.place, Place::State(_))).cloned().collect();
                let inputs: Vec<Tensor> = sig.reads.iter().filter(|t| !matches!(t.place, Place::State(_))).cloned().collect();
                let mut prep = Unit::new(format!("{label} prep"), i, Class::Scan, inputs, vec![chunks.clone()]).with_geometry(Some(Geometry::tiled(d, la.value_heads, tuning.chunk)));
                prep.launches = 1;
                self.units.push(prep);
                let cols = tuning.cols.min(d);
                let mut reads = vec![chunks];
                reads.extend(ssm);
                let mut scan = Unit::new(label, i, Class::Scan, reads, sig.writes).with_geometry(Some(Geometry::tiled(cols, value_dim / cols, self.count.tokens.max(1)))).with_history(tuning.chunk);
                scan.bound = false;
                self.units.push(scan);
            }
            Op::GdnQkNorm => {
                let kd = la.key_dim;
                let maps = vec![Map::new(0, kd, vec![head.clone()], hd, c.clone()), Map::new(kd, 2 * kd, vec![head], hd, c.clone()).into(1, c.plus(Ix::lit(-(kd as i64))), Ix::var("t"))];
                self.units.push(Unit::new(label, i, Class::RowReduce, sig.reads, sig.writes).with_row(hd).with_maps(maps));
            }
            _ => {
                let maps = vec![Map::new(0, value_dim, vec![head], la.value_head, c)];
                self.units.push(Unit::new(label, i, Class::RowReduce, sig.reads, sig.writes).with_row(la.value_head).with_maps(maps));
            }
        }
        Ok(())
    }

    fn decode_attention(&mut self, i: usize, op: &Op) -> Result<()> {
        self.rope(i);
        let a = &self.spec.attention;
        let splits = kir::attention::decode_splits(self.count.context.max(1));
        let group = (a.heads / a.kv_heads.max(1)).max(1);
        let parts = self.local("attention parts".into(), Rows::Tokens, a.heads * splits * (a.head_dim + 2), Form::F32);
        let mut reads = vec![self.signer.qkv()];
        reads.extend(self.signer.caches(self.layer, Rows::Context));
        let geo = Geometry { serial: group, ..Geometry::tiled(a.head_dim, a.kv_heads * splits, 1) };
        self.units.push(Unit::new("attention split", i, Class::Attention, reads, vec![parts.clone()]).with_geometry(Some(geo)).with_part(Part::Split));
        let out = self.signer.signature(op, self.layer)?.writes.last().cloned().expect("decode attention writes its output");
        let mut combine = Unit::new("attention combine", i, Class::Elementwise, vec![parts], vec![out]).with_row(a.head_dim).with_part(Part::Combine);
        combine.bound = true;
        self.units.push(combine);
        Ok(())
    }

    fn op(&mut self, i: usize, op: &Op) -> Result<()> {
        match *op {
            Op::Linear { weight, quant, output, .. } => self.linear(i, op, weight, quant, output),
            Op::KvRope | Op::QkRope | Op::DecodeRope => {
                self.rope(i);
                Ok(())
            }
            Op::DecodeAttention => self.decode_attention(i, op),
            Op::GdnConv | Op::GdnQkNorm | Op::GdnScan | Op::GdnGatedNorm => self.delta(i, op),
            _ => {
                let sig = self.signer.signature(op, self.layer)?;
                let mut u = Unit::new(op.label(), i, sig.class, sig.reads, sig.writes);
                u.launches = self.signer.launches(op, self.phase, self.layer, &self.count, self.target);
                u.barrier = *op == Op::AllReduce;
                self.units.push(u);
                Ok(())
            }
        }
    }
}

fn unique_labels(units: &mut [Unit]) {
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for u in units {
        let n = seen.entry(u.label.clone()).or_insert(0);
        *n += 1;
        if *n > 1 {
            u.label = format!("{} {}", u.label, n);
        }
    }
}

struct Value {
    writer: usize,
    tensor: Tensor,
    readers: Vec<(usize, Tensor)>,
    live: bool,
}

fn tracked(p: &Place) -> bool {
    matches!(p, Place::Buf(_) | Place::Local(_) | Place::Cache(_) | Place::State(_))
}

type Slots = Vec<Vec<Option<usize>>>;

fn values(units: &[Unit], internal: &BTreeSet<Place>) -> (Vec<Value>, Slots, Slots) {
    let mut out: Vec<Value> = Vec::new();
    let mut current: BTreeMap<Place, usize> = BTreeMap::new();
    let mut overwritten: BTreeSet<usize> = BTreeSet::new();
    let (mut ins, mut outs) = (Vec::with_capacity(units.len()), Vec::with_capacity(units.len()));
    for (u, unit) in units.iter().enumerate() {
        let mut slots = Vec::with_capacity(unit.reads.len());
        for r in &unit.reads {
            let v = if tracked(&r.place) { current.get(&key(&r.place)).copied() } else { None };
            if let Some(v) = v {
                out[v].readers.push((u, r.clone()));
            }
            slots.push(v);
        }
        ins.push(slots);
        let mut slots = Vec::with_capacity(unit.writes.len());
        for w in &unit.writes {
            if !tracked(&w.place) {
                slots.push(None);
                continue;
            }
            if let Some(old) = current.insert(key(&w.place), out.len()) {
                overwritten.insert(old);
            }
            slots.push(Some(out.len()));
            out.push(Value { writer: u, tensor: w.clone(), readers: Vec::new(), live: false });
        }
        outs.push(slots);
    }
    for (i, v) in out.iter_mut().enumerate() {
        let last = !overwritten.contains(&i);
        v.live = match &v.tensor.place {
            Place::Cache(_) | Place::State(_) => true,
            Place::Buf(Buf::X | Buf::Partial | Buf::Logits | Buf::MtpLogits) => last,
            Place::Local(_) => last && !internal.contains(&v.tensor.place),
            _ => false,
        };
    }
    (out, ins, outs)
}

pub type Emits<'a> = &'a dyn Fn(&[&Unit]) -> Option<usize>;

struct Engine<'a> {
    units: &'a [Unit],
    values: Vec<Value>,
    ins: Slots,
    outs: Slots,
    groups: Vec<BTreeSet<usize>>,
    costs: &'a Costs,
    count: Count,
    emits: Option<Emits<'a>>,
    compute_prologue: bool,
    order: Order,
    split: bool,
    budgeted: bool,
    tilings: RefCell<HashMap<Vec<usize>, Result<Tiling, Reason>>>,
}

#[derive(Clone, Debug, PartialEq)]
struct Tiling {
    geometry: Option<Geometry>,
    extra: u64,
    edges: Vec<(usize, usize, Edge)>,
}

const ANY: u32 = u32::MAX - 1;

fn meet(a: u32, b: u32) -> Option<u32> {
    match (a, b) {
        (ANY, x) | (x, ANY) => Some(x),
        (x, y) if x == y => Some(x),
        _ => None,
    }
}

struct Candidate {
    decision: Decision,
    apply: Apply,
}

enum Apply {
    Prologue { producer: usize, consumers: Vec<usize> },
    Pair { producer: usize, consumer: usize },
}

fn constant(units: &[Unit], g: &BTreeSet<usize>) -> bool {
    g.iter().all(|&u| units[u].reads.is_empty() && units[u].class == Class::Elementwise && units[u].launches == 1)
}

impl Engine<'_> {
    fn bytes(&self, t: &Tensor) -> u64 {
        t.bytes(&self.count)
    }

    fn labels(&self, g: &BTreeSet<usize>) -> Vec<String> {
        g.iter().map(|&u| self.units[u].label.clone()).collect()
    }

    fn launches(&self, g: &BTreeSet<usize>) -> usize {
        if g.len() == 1 {
            return self.units[*g.first().unwrap()].launches;
        }
        self.emitted(g).unwrap_or(1)
    }

    fn emitted(&self, g: &BTreeSet<usize>) -> Option<usize> {
        let units: Vec<&Unit> = g.iter().map(|&u| &self.units[u]).collect();
        self.emits.map_or(Some(1), |emits| emits(&units))
    }

    fn ops(&self, g: &BTreeSet<usize>) -> Vec<usize> {
        let ops: BTreeSet<usize> = g.iter().map(|&u| self.units[u].op).collect();
        ops.into_iter().collect()
    }

    fn realisable(&self, merged: &BTreeSet<usize>) -> Result<(), Reason> {
        self.emitted(merged).map(|_| ()).ok_or(Reason::NoKernel)
    }

    fn heavy(&self, g: &BTreeSet<usize>) -> Option<usize> {
        g.iter().copied().find(|&u| self.units[u].heavy())
    }

    fn anchor(&self, g: &BTreeSet<usize>) -> Option<usize> {
        g.iter().copied().rfind(|&u| self.units[u].anchored())
    }

    fn root(&self, g: &BTreeSet<usize>) -> Option<usize> {
        g.iter().copied().find(|&u| self.units[u].anchored())
    }

    fn geometry_in(&self, g: &BTreeSet<usize>, h: usize) -> Option<Geometry> {
        if self.root(g) == Some(h)
            && let Ok(t) = self.tiling(g)
        {
            return t.geometry;
        }
        self.units[h].geometry
    }

    fn extra(&self, g: &BTreeSet<usize>) -> u64 {
        self.tiling(g).map_or(0, |t| t.extra)
    }

    fn tiling(&self, g: &BTreeSet<usize>) -> Result<Tiling, Reason> {
        let key: Vec<usize> = g.iter().copied().collect();
        if let Some(t) = self.tilings.borrow().get(&key) {
            return t.clone();
        }
        let t = self.negotiate(g);
        self.tilings.borrow_mut().insert(key, t.clone());
        t
    }

    fn negotiate(&self, g: &BTreeSet<usize>) -> Result<Tiling, Reason> {
        let root = self.root(g);
        let base = root.and_then(|r| self.units[r].geometry);
        let (reason, open) = match self.footprints(g, root, base) {
            Ok(edges) => return Ok(Tiling { geometry: base, extra: 0, edges }),
            Err(e) => e,
        };
        let Some(r) = root.filter(|&r| open && self.anchor(g) == Some(r)) else { return Err(reason) };
        let mut alts = self.units[r].tilings.clone();
        alts.sort_by_key(|(a, e)| (*e, a.cols));
        for (geo, extra) in alts {
            if self.budget_with(g, r, geo).is_err() {
                continue;
            }
            if let Ok(edges) = self.footprints(g, root, Some(geo)) {
                return Ok(Tiling { geometry: Some(geo), extra, edges });
            }
        }
        Err(reason)
    }

    fn edge(&self, own: &Own, recompute: bool) -> Edge {
        match own {
            Own::Whole if recompute => Edge::Recompute,
            Own::Partial(_) => Edge::GridBarrier,
            _ => Edge::InTile,
        }
    }

    fn footprints(&self, g: &BTreeSet<usize>, root: Option<usize>, geo: Option<Geometry>) -> Result<Vec<(usize, usize, Edge)>, (Reason, bool)> {
        let mut own: HashMap<usize, Own> = HashMap::new();
        let mut edges = Vec::new();
        let recompute = root.is_some() && geo.is_some_and(|g| g.col_blocks > 1);
        for &u in g {
            let unit = &self.units[u];
            let mut ins: Vec<(usize, usize, Own)> = Vec::new();
            for (i, slot) in self.ins[u].iter().enumerate() {
                let Some(v) = *slot else { continue };
                let value = &self.values[v];
                if value.writer == u || !g.contains(&value.writer) {
                    continue;
                }
                let o = own.get(&v).cloned().unwrap_or(Own::Whole);
                let (need, have) = (self.count.rows(unit.reads[i].rows), self.count.rows(value.tensor.rows));
                if unit.history > 0 {
                    return Err((Reason::Rows, false));
                }
                if need != have || o == Own::Scattered {
                    return Err((Reason::Footprint { value: value_name(&value.tensor), dim: Dim::Rows, need, owned: have }, false));
                }
                if self.units[value.writer].class == Class::GridReduce {
                    return Err((Reason::GridBarrier, false));
                }
                edges.push((value.writer, u, self.edge(&o, recompute)));
                ins.push((i, v, o));
            }
            let n = unit.writes.len();
            let width = unit.writes.first().map_or(1, |t| t.cols);
            let foreign =
                |x: &(usize, usize, Own), open: bool| (Reason::Footprint { value: value_name(&self.values[x.1].tensor), dim: Dim::Cols, need: unit.reads[x.0].cols, owned: x.2.owned() }, open);
            let partial = ins.iter().find(|x| matches!(x.2, Own::Partial(_)));
            let out: Vec<Own> = if Some(u) == root {
                if let Some(x) = ins.iter().find(|x| x.2 != Own::Whole) {
                    return Err(foreign(x, false));
                }
                vec![geo.map_or(Own::Whole, |g| g.own(width)); n]
            } else if unit.anchored() {
                let own = unit.geometry.map_or(Own::Whole, |g| g.own(width));
                match ins.iter().find(|x| x.2 != Own::Whole && !matches!(x.2, Own::Partial(_))) {
                    Some(x) => return Err(foreign(x, false)),
                    None if partial.is_some() && !unit.heavy() => vec![own; n],
                    None => {
                        let need = unit.reads.first().map_or(0, |t| t.cols);
                        let owned = geo.filter(|_| root.is_some()).map_or(0, |g| g.cols);
                        let value = unit.reads.first().map(value_name).unwrap_or_default();
                        return Err((Reason::Footprint { value, dim: Dim::Cols, need, owned }, false));
                    }
                }
            } else if unit.class == Class::GridReduce {
                vec![Own::Partial(0); n]
            } else if ins.iter().all(|x| x.2 == Own::Whole) {
                vec![Own::Whole; n]
            } else if let Some(x) = partial {
                if unit.class == Class::RowReduce || ins.iter().any(|y| !matches!(y.2, Own::Whole | Own::Partial(_))) {
                    return Err((Reason::Footprint { value: value_name(&self.values[x.1].tensor), dim: Dim::Cols, need: unit.row, owned: 0 }, false));
                }
                vec![x.2.clone(); n]
            } else {
                self.light_footprint(unit, &ins)?
            };
            for (j, slot) in self.outs[u].iter().enumerate() {
                if let Some(v) = slot {
                    own.insert(*v, out[j].clone());
                }
            }
        }
        Ok(edges)
    }

    fn light_footprint(&self, unit: &Unit, ins: &[(usize, usize, Own)]) -> Result<Vec<Own>, (Reason, bool)> {
        let width = unit.writes.first().map_or(1, |t| t.cols);
        let maps = unit.column_maps();
        let first = ins.iter().map(|x| &x.2).find(|o| **o != Own::Whole).cloned().unwrap_or(Own::Whole);
        let identity = ins.iter().all(|x| {
            let read = unit.reads[x.0].cols == width && (x.0 > 0 || (maps.len() == 1 && maps[0].is_identity(width)));
            read && (x.2 == Own::Whole || x.2 == first)
        });
        if identity && unit.writes.iter().all(|w| w.cols == width) {
            return Ok(vec![first; unit.writes.len()]);
        }
        let fail = |x: &(usize, usize, Own), need: usize| {
            (Reason::Footprint { value: value_name(&self.values[x.1].tensor), dim: Dim::Cols, need, owned: x.2.owned() }, matches!(x.2, Own::Window(_) | Own::Assign(_)))
        };
        let mut block: Vec<Option<Vec<u32>>> = unit.writes.iter().map(|_| None).collect();
        let mut scattered = vec![false; unit.writes.len()];
        for m in &maps {
            let Some(slot) = block.get_mut(m.out) else { continue };
            scattered[m.out] |= m.scattered();
            for c in m.lo..m.hi {
                let mut k = ANY;
                for x in ins.iter().filter(|x| x.2 != Own::Whole) {
                    let cols = unit.reads[x.0].cols;
                    let b = match x.0 {
                        0 => m.block(c, &x.2, cols),
                        _ if cols == width => x.2.range(c, 1, cols),
                        _ => None,
                    };
                    k = match b.and_then(|b| meet(k, b)) {
                        Some(k) => k,
                        None => return Err(fail(x, if x.0 == 0 { m.need } else { cols })),
                    };
                }
                if scattered[m.out] {
                    continue;
                }
                let cols = unit.writes[m.out].cols;
                if let Some(at) = at(&m.col, c).filter(|&x| x < cols) {
                    let cell = &mut slot.get_or_insert_with(|| vec![UNOWNED; cols])[at];
                    if *cell != UNOWNED && meet(*cell, k).is_none() {
                        return Err((Reason::Footprint { value: value_name(&unit.writes[m.out]), dim: Dim::Cols, need: m.need, owned: 0 }, true));
                    }
                    *cell = k;
                }
            }
        }
        let mut out: Vec<Own> = Vec::with_capacity(unit.writes.len());
        for (o, b) in block.into_iter().enumerate() {
            out.push(match b {
                _ if scattered[o] => Own::Scattered,
                Some(b) => {
                    let a = Assign::new(b, 0);
                    let owned = (0..a.block.len()).filter(|&x| x == 0 || a.block[x - 1] != a.block[x]).map(|x| a.end[x] + 1 - x).max().unwrap_or(0);
                    Own::Assign(Rc::new(Assign { owned, ..a }))
                }
                None if o > 0 && unit.writes[o].cols == width => out[0].clone(),
                None => Own::Scattered,
            });
        }
        Ok(out)
    }

    fn served(groups: &[BTreeSet<usize>], v: &Value, reader: usize) -> bool {
        groups.iter().filter(|g| g.contains(&reader)).all(|g| g.contains(&v.writer))
    }

    fn needs_memory(groups: &[BTreeSet<usize>], v: &Value) -> bool {
        v.live || v.readers.iter().any(|(r, _)| !Self::served(groups, v, *r))
    }

    fn edges(&self) -> BTreeSet<(usize, usize)> {
        let mut owners: Vec<Vec<usize>> = vec![Vec::new(); self.units.len()];
        for (g, members) in self.groups.iter().enumerate() {
            for &u in members {
                owners[u].push(g);
            }
        }
        let mut out = BTreeSet::new();
        for v in &self.values {
            for (r, _) in &v.readers {
                for &b in &owners[*r] {
                    if self.groups[b].contains(&v.writer) {
                        continue;
                    }
                    for &a in &owners[v.writer] {
                        if a != b {
                            out.insert((a, b));
                        }
                    }
                }
            }
        }
        out
    }

    fn crosses_grid_reduce(&self, from: &BTreeSet<usize>, to: &BTreeSet<usize>) -> bool {
        self.flow(from, to).any(|(v, _)| self.units[v.writer].class == Class::GridReduce)
    }

    fn edge_kinds(&self, merged: &BTreeSet<usize>) -> Vec<(String, String, Edge)> {
        self.tiling(merged).map(|t| t.edges.into_iter().map(|(p, c, e)| (self.units[p].label.clone(), self.units[c].label.clone(), e)).collect()).unwrap_or_default()
    }

    fn path_between(edges: &BTreeSet<(usize, usize)>, from: usize, to: usize) -> bool {
        let mut reach: BTreeSet<usize> = BTreeSet::new();
        let mut stack = vec![from];
        while let Some(n) = stack.pop() {
            for &(_, b) in edges.iter().filter(|(a, _)| *a == n) {
                if b != to && b != from && reach.insert(b) {
                    stack.push(b);
                }
            }
        }
        reach.iter().any(|x| edges.contains(&(*x, to)))
    }

    fn flow<'v>(&'v self, from: &'v BTreeSet<usize>, to: &'v BTreeSet<usize>) -> impl Iterator<Item = (&'v Value, Vec<&'v Tensor>)> + 'v {
        self.values.iter().filter(move |v| from.contains(&v.writer) && !to.contains(&v.writer)).filter_map(move |v| {
            let reads: Vec<&Tensor> = v.readers.iter().filter(|(r, _)| to.contains(r)).map(|(_, t)| t).collect();
            (!reads.is_empty()).then_some((v, reads))
        })
    }

    fn rows_match(&self, from: &BTreeSet<usize>, to: &BTreeSet<usize>) -> Result<(), Reason> {
        for (v, reads) in self.flow(from, to) {
            let have = self.count.rows(v.tensor.rows);
            if let Some(t) = reads.iter().find(|t| self.count.rows(t.rows) != have) {
                return Err(Reason::Footprint { value: value_name(&v.tensor), dim: Dim::Rows, need: self.count.rows(t.rows), owned: have });
            }
        }
        Ok(())
    }

    fn boundary(&self, merged: &BTreeSet<usize>) -> bool {
        let ops: BTreeSet<usize> = merged.iter().map(|&u| self.units[u].op).collect();
        ops.len() > 1 && merged.iter().any(|&u| self.units[u].bound)
    }

    fn external_reads(&self, g: &BTreeSet<usize>) -> u64 {
        let inside: BTreeSet<Place> = self.values.iter().filter(|v| g.contains(&v.writer)).map(|v| key(&v.tensor.place)).collect();
        g.iter().flat_map(|&u| self.units[u].reads.iter()).filter(|t| !inside.contains(&key(&t.place))).map(|t| self.bytes(t)).sum()
    }

    fn decision(&self, rule: Rule, producer: &BTreeSet<usize>, consumers: &[&BTreeSet<usize>], saving: u64, penalty: u64, verdict: Result<(), Reason>) -> Decision {
        Decision { rule, producer: self.labels(producer), consumers: consumers.iter().map(|c| self.labels(c)).collect(), saving, penalty, verdict, edges: Vec::new() }
    }

    fn reread(&self, h: usize, geo: Geometry, up: &BTreeSet<usize>) -> u64 {
        let rereads = geo.col_blocks.saturating_sub(1) as f64 * self.external_reads(up) as f64 * self.costs.reread_rate;
        let hidden = self.external_reads(&BTreeSet::from([h])) as f64 * self.costs.reread_overlap;
        (rereads - hidden).max(0.0) as u64
    }

    fn prologue(&self, edges: &BTreeSet<(usize, usize)>, a: usize) -> Option<Candidate> {
        let g1 = &self.groups[a];
        let consumers: Vec<usize> = edges.iter().filter(|(x, _)| *x == a).map(|(_, b)| *b).collect();
        if consumers.is_empty() || !consumers.iter().any(|&c| self.heavy(&self.groups[c]).is_some()) {
            return None;
        }
        let cs: Vec<&BTreeSet<usize>> = consumers.iter().map(|&c| &self.groups[c]).collect();
        let produced: Vec<&Value> = self.values.iter().filter(|v| g1.contains(&v.writer) && v.readers.iter().any(|(r, _)| !g1.contains(r))).collect();
        let mut saving = self.launches(g1) as u64 * self.costs.launch_bytes;
        for v in &produced {
            saving += self.bytes(&v.tensor) + v.readers.iter().filter(|(r, _)| !g1.contains(r)).map(|(_, t)| self.bytes(t)).sum::<u64>();
        }
        let verdict = self.prologue_legal(edges, a, &consumers);
        let mut penalty = 0;
        let mut through = Vec::new();
        for c in &cs {
            let merged: BTreeSet<usize> = g1.union(c).copied().collect();
            if let Some(h) = self.heavy(c)
                && let Some(geo) = self.geometry_in(&merged, h)
            {
                penalty += self.reread(h, geo, g1);
            }
            penalty += self.extra(&merged).saturating_sub(self.extra(c));
            if verdict.is_ok() {
                through.extend(self.edge_kinds(&merged));
            }
        }
        let verdict = verdict.and(if saving > penalty { Ok(()) } else { Err(Reason::Cost) });
        let decision = Decision { edges: through, ..self.decision(Rule::Prologue, g1, &cs, saving, penalty, verdict) };
        Some(Candidate { decision, apply: Apply::Prologue { producer: a, consumers } })
    }

    fn prologue_legal(&self, edges: &BTreeSet<(usize, usize)>, a: usize, consumers: &[usize]) -> Result<(), Reason> {
        let g1 = &self.groups[a];
        if g1.iter().any(|&u| self.units[u].opaque()) {
            return Err(Reason::Opaque);
        }
        if g1.iter().any(|&u| self.units[u].barrier) {
            return Err(Reason::Barrier);
        }
        if g1.iter().any(|&u| self.units[u].class == Class::GridReduce) {
            return Err(Reason::GridBarrier);
        }
        let mut heavies = Vec::new();
        for &c in consumers {
            let g2 = &self.groups[c];
            let Some(h) = self.heavy(g2) else { return Err(Reason::Duplicated) };
            if self.units[h].class == Class::Gemm
                && !self.compute_prologue
                && self.costs.compute_bound(self.external_reads(&BTreeSet::from([h])) + self.units[h].writes.iter().map(|t| self.bytes(t)).sum::<u64>(), self.units[h].flops)
            {
                return Err(Reason::ComputeBound);
            }
            if g2.iter().any(|&u| self.units[u].opaque()) {
                return Err(Reason::Opaque);
            }
            let merged: BTreeSet<usize> = g1.union(g2).copied().collect();
            if self.boundary(&merged) {
                return Err(Reason::Boundary);
            }
            self.realisable(&merged)?;
            self.within_budget(&merged)?;
            heavies.push((c, h));
        }
        let produced: Vec<&Value> = self.values.iter().filter(|v| g1.contains(&v.writer) && v.readers.iter().any(|(r, _)| !g1.contains(r))).collect();
        if produced.iter().any(|v| v.live) {
            return Err(Reason::Live);
        }
        for &(c, _) in &heavies {
            let g2 = &self.groups[c];
            self.rows_match(g1, g2)?;
            if Self::path_between(edges, a, c) {
                return Err(Reason::Path);
            }
            let merged: BTreeSet<usize> = g1.union(g2).copied().collect();
            self.tiling(&merged)?;
        }
        Ok(())
    }

    fn within_budget(&self, g: &BTreeSet<usize>) -> Result<(), Reason> {
        if self.budgeted { self.budget(g) } else { Ok(()) }
    }

    fn budget(&self, g: &BTreeSet<usize>) -> Result<(), Reason> {
        let Some(h) = self.anchor(g) else { return Ok(()) };
        let Some(geo) = self.geometry_in(g, h) else { return Ok(()) };
        self.budget_with(g, h, geo)
    }

    fn budget_with(&self, g: &BTreeSet<usize>, h: usize, geo: Geometry) -> Result<(), Reason> {
        let staged: usize = if geo.k_tile.is_some() {
            0
        } else {
            self.values.iter().filter(|v| g.contains(&v.writer) && !self.units[v.writer].anchored() && v.readers.iter().any(|(r, _)| *r == h)).map(|v| v.tensor.cols).sum()
        };
        let need = geo.smem + (geo.rows_block * staged * 4) as u64;
        if need > self.costs.smem_limit {
            return Err(Reason::Smem { need, limit: self.costs.smem_limit });
        }
        let regs = geo.regs + g.iter().filter(|&&u| u != h).map(|&u| self.units[u].regs()).sum::<u32>();
        if regs > self.costs.max_regs {
            return Err(Reason::Regs { need: regs, limit: self.costs.max_regs });
        }
        Ok(())
    }

    fn whole_ops(&self, g: &BTreeSet<usize>) -> bool {
        let ops: BTreeSet<usize> = g.iter().map(|&u| self.units[u].op).collect();
        ops.len() <= 1 || self.units.iter().enumerate().filter(|(_, u)| ops.contains(&u.op)).all(|(i, _)| g.contains(&i))
    }

    fn cut_cost(&self, left: &BTreeSet<usize>, right: &BTreeSet<usize>) -> u64 {
        self.costs.launch_bytes + self.flow(left, right).map(|(v, reads)| self.bytes(&v.tensor) + reads.iter().map(|t| self.bytes(t)).sum::<u64>()).sum::<u64>()
    }

    fn slot_fit(&self, g: &BTreeSet<usize>, splits: &mut Vec<Decision>) -> Vec<BTreeSet<usize>> {
        let Err(reason) = self.budget(g) else { return vec![g.clone()] };
        let members: Vec<usize> = g.iter().copied().collect();
        let mut best: Option<(bool, u64, BTreeSet<usize>, BTreeSet<usize>)> = None;
        for k in 1..members.len() {
            let left: BTreeSet<usize> = members[..k].iter().copied().collect();
            let right: BTreeSet<usize> = members[k..].iter().copied().collect();
            if !self.whole_ops(&left) || !self.whole_ops(&right) || self.emitted(&left).is_none() || self.emitted(&right).is_none() {
                continue;
            }
            let fits = self.budget(&left).is_ok() && self.budget(&right).is_ok();
            let cost = self.cut_cost(&left, &right);
            if best.as_ref().is_none_or(|(f, c, _, _)| (!fits, cost) < (!*f, *c)) {
                best = Some((fits, cost, left, right));
            }
        }
        let Some((_, cost, left, right)) = best else {
            return members.iter().map(|&u| BTreeSet::from([u])).collect();
        };
        splits.push(self.decision(Rule::Split, &left, &[&right], 0, cost, Err(Reason::SlotFit(Box::new(reason)))));
        let mut out = self.slot_fit(&left, splits);
        out.extend(self.slot_fit(&right, splits));
        out
    }

    fn split_over_budget(&mut self) -> Vec<Decision> {
        let mut splits = Vec::new();
        let groups = std::mem::take(&mut self.groups);
        for g in &groups {
            let pieces = self.slot_fit(g, &mut splits);
            self.groups.extend(pieces);
        }
        splits
    }

    fn pair(&self, edges: &BTreeSet<(usize, usize)>, a: usize, b: usize) -> Candidate {
        let (g1, g2) = (&self.groups[a], &self.groups[b]);
        let merged: BTreeSet<usize> = g1.union(g2).copied().collect();
        let rule = match (self.anchor(g1), self.heavy(g2)) {
            (Some(_), Some(_)) => Rule::Pair,
            (Some(_), None) => Rule::Epilogue,
            _ => Rule::Light,
        };
        let anchor = self.anchor(g1);
        let split = anchor.and_then(|h| self.units[h].geometry).and_then(|g| g.split());
        let after: Vec<BTreeSet<usize>> = self.groups.iter().enumerate().filter(|(i, _)| *i != a && *i != b).map(|(_, g)| g.clone()).chain([merged.clone()]).collect();
        let mut saving = (self.launches(g1) + self.launches(g2)).saturating_sub(1) as u64 * self.costs.launch_bytes;
        for (v, reads) in self.flow(g1, g2) {
            let from_split = split.is_some() && Some(v.writer) == anchor;
            if !Self::needs_memory(&after, v) && !from_split {
                saving += self.bytes(&v.tensor);
            }
            if !from_split {
                saving += reads.iter().map(|t| self.bytes(t)).sum::<u64>();
            }
        }
        let verdict = self.pair_legal(edges, a, b, rule, &merged);
        let mut penalty = match (rule, split) {
            (Rule::Epilogue, Some(serial)) => (serial as u64 + 1) * self.costs.round_trip_bytes,
            _ => 0,
        };
        penalty += self.extra(&merged).saturating_sub(self.extra(g1) + self.extra(g2));
        let edges = if verdict.is_ok() { self.edge_kinds(&merged) } else { Vec::new() };
        let verdict = verdict.and(if saving > penalty { Ok(()) } else { Err(Reason::Cost) });
        Candidate { decision: Decision { edges, ..self.decision(rule, g1, &[g2], saving, penalty, verdict) }, apply: Apply::Pair { producer: a, consumer: b } }
    }

    fn pair_legal(&self, edges: &BTreeSet<(usize, usize)>, a: usize, b: usize, rule: Rule, merged: &BTreeSet<usize>) -> Result<(), Reason> {
        let (g1, g2) = (&self.groups[a], &self.groups[b]);
        if merged.iter().any(|&u| self.units[u].opaque()) {
            return Err(Reason::Opaque);
        }
        self.realisable(merged)?;
        if g2.iter().any(|&u| self.units[u].barrier) {
            return Err(Reason::Barrier);
        }
        if self.boundary(merged) {
            return Err(Reason::Boundary);
        }
        self.rows_match(g1, g2)?;
        if Self::path_between(edges, a, b) {
            return Err(Reason::Path);
        }
        if self.crosses_grid_reduce(g1, g2) {
            return Err(Reason::GridBarrier);
        }
        if merged.iter().any(|&u| self.units[u].resample()) {
            return Err(Reason::Layout);
        }
        match rule {
            Rule::Light => {
                let rows: Vec<usize> = merged.iter().filter(|&&u| self.units[u].class == Class::RowReduce).map(|&u| self.units[u].row.max(1)).collect();
                let widest = rows.iter().copied().max().unwrap_or(1);
                if rows.iter().any(|r| !widest.is_multiple_of(*r)) {
                    return Err(Reason::Schedule);
                }
            }
            Rule::Epilogue if self.anchor(g1).is_some_and(|h| self.units[h].geometry.is_none()) => return Err(Reason::Opaque),
            Rule::Epilogue if g2.iter().any(|&u| !self.units[u].light()) => return Err(Reason::NotElementwise),
            _ => {}
        }
        self.tiling(merged)?;
        self.within_budget(merged)
    }

    fn fill(&self, edges: &BTreeSet<(usize, usize)>, a: usize, b: usize) -> Candidate {
        let (g1, g2) = (&self.groups[a], &self.groups[b]);
        let merged: BTreeSet<usize> = g1.union(g2).copied().collect();
        let after: Vec<BTreeSet<usize>> = self.groups.iter().enumerate().filter(|(i, _)| *i != a && *i != b).map(|(_, g)| g.clone()).chain([merged.clone()]).collect();
        let mut saving = self.launches(g1) as u64 * self.costs.launch_bytes;
        for (v, reads) in self.flow(g1, g2) {
            if !Self::needs_memory(&after, v) {
                saving += self.bytes(&v.tensor);
            }
            saving += reads.iter().map(|t| self.bytes(t)).sum::<u64>();
        }
        let verdict = self.fill_legal(edges, a, b, &merged);
        Candidate { decision: self.decision(Rule::Fill, g1, &[g2], saving, 0, verdict), apply: Apply::Pair { producer: b, consumer: a } }
    }

    fn fill_legal(&self, edges: &BTreeSet<(usize, usize)>, a: usize, b: usize, merged: &BTreeSet<usize>) -> Result<(), Reason> {
        let (g1, g2) = (&self.groups[a], &self.groups[b]);
        if merged.iter().any(|&u| self.units[u].opaque()) {
            return Err(Reason::Opaque);
        }
        self.realisable(merged)?;
        if g2.iter().any(|&u| self.units[u].barrier) {
            return Err(Reason::Barrier);
        }
        let anchor = self.anchor(g2);
        let readers: Vec<usize> = self.values.iter().filter(|v| g1.contains(&v.writer)).flat_map(|v| v.readers.iter().map(|(r, _)| *r)).filter(|r| g2.contains(r)).collect();
        if readers.iter().any(|&r| Some(r) == anchor || !self.units[r].light()) {
            return Err(Reason::NotElementwise);
        }
        self.rows_match(g1, g2)?;
        if Self::path_between(edges, a, b) {
            return Err(Reason::Path);
        }
        self.within_budget(merged)
    }

    fn candidates(&self) -> Vec<Candidate> {
        let edges = self.edges();
        let mut out = Vec::new();
        let mut prologued = BTreeSet::new();
        for &(a, b) in &edges {
            if constant(self.units, &self.groups[a]) {
                if self.anchor(&self.groups[b]).is_some() {
                    out.push(self.fill(&edges, a, b));
                }
                continue;
            }
            let light = self.anchor(&self.groups[a]).is_none();
            if light && self.heavy(&self.groups[b]).is_some() {
                if prologued.insert(a)
                    && let Some(c) = self.prologue(&edges, a)
                {
                    out.push(c);
                }
            } else {
                out.push(self.pair(&edges, a, b));
            }
        }
        out
    }

    fn apply(&mut self, apply: &Apply) {
        match apply {
            Apply::Prologue { producer, consumers } => {
                let units = self.groups[*producer].clone();
                for &c in consumers {
                    self.groups[c].extend(units.iter().copied());
                }
                self.groups.remove(*producer);
            }
            Apply::Pair { producer, consumer } => {
                let units = self.groups[*consumer].clone();
                self.groups[*producer].extend(units);
                self.groups.remove(*consumer);
            }
        }
    }

    fn run(&mut self) -> (Vec<Decision>, Vec<Decision>) {
        let mut fused = Vec::new();
        let mut seen = Vec::new();
        loop {
            let mut changed = false;
            for phase in PHASES {
                loop {
                    let mut candidates = self.candidates();
                    if phase.contains(&Rule::Light) {
                        self.defer_blocking_lights(&mut candidates);
                    }
                    let Some(best) = Self::best(&candidates, phase, self.order) else {
                        seen.extend(candidates.into_iter().map(|c| c.decision));
                        break;
                    };
                    let chosen = candidates.swap_remove(best);
                    let taken = self.apply_set(&chosen.apply);
                    let net = chosen.decision.saving - chosen.decision.penalty;
                    let by: Vec<String> = chosen.decision.producer.iter().chain(chosen.decision.consumers.iter().flatten()).cloned().collect();
                    for c in candidates {
                        let mut d = c.decision;
                        if d.verdict.is_ok() && self.touches(&c.apply, &taken) {
                            d.verdict = Err(Reason::Outscored { by: by.clone(), saving: net });
                        }
                        seen.push(d);
                    }
                    self.apply(&chosen.apply);
                    fused.push(chosen.decision);
                    changed = true;
                }
            }
            if !changed {
                let splits = self.split_over_budget();
                if !splits.is_empty() && !self.budgeted {
                    self.split = true;
                    self.budgeted = true;
                    seen.extend(splits);
                    continue;
                }
                self.split |= !splits.is_empty();
                let kept = |d: &Decision| self.groups.iter().any(|g| d.producer.iter().chain(d.consumers.iter().flatten()).all(|u| g.iter().any(|&m| self.units[m].label == *u)));
                let fused = fused.into_iter().filter(|d| kept(d)).collect();
                seen.extend(splits);
                return (fused, seen);
            }
        }
    }

    fn defer_blocking_lights(&mut self, candidates: &mut [Candidate]) {
        let net = |c: &Candidate| c.decision.saving - c.decision.penalty;
        let prologues: Vec<(usize, Vec<String>, u64)> = candidates
            .iter()
            .filter_map(|c| match c.apply {
                Apply::Prologue { producer, .. } if c.decision.verdict.is_ok() => Some((producer, c.decision.producer.clone(), net(c))),
                _ => None,
            })
            .collect();
        for c in candidates.iter_mut().filter(|c| c.decision.rule == Rule::Light && c.decision.verdict.is_ok()) {
            let Apply::Pair { producer, consumer } = c.apply else { continue };
            let Some((_, by, saving)) = prologues.iter().filter(|(g, _, s)| (*g == producer || *g == consumer) && *s > net(c)).max_by_key(|(_, _, s)| *s) else { continue };
            if self.holds_after(&c.apply) {
                c.decision.verdict = Err(Reason::Outscored { by: by.clone(), saving: *saving });
            }
        }
    }

    fn holds_after(&mut self, apply: &Apply) -> bool {
        let saved = self.groups.clone();
        let merged = self.apply_set(apply);
        self.apply(apply);
        let at = self.groups.iter().position(|g| *g == merged);
        let held = at.is_some_and(|a| {
            let edges = self.edges();
            let consumers: Vec<usize> = edges.iter().filter(|(x, _)| *x == a).map(|(_, b)| *b).collect();
            consumers.iter().any(|&c| self.heavy(&self.groups[c]).is_some()) && matches!(self.prologue_legal(&edges, a, &consumers), Err(Reason::Live | Reason::Duplicated | Reason::Path))
        });
        self.groups = saved;
        held
    }

    fn apply_set(&self, apply: &Apply) -> BTreeSet<usize> {
        match apply {
            Apply::Prologue { producer, consumers } => std::iter::once(producer).chain(consumers).flat_map(|&g| self.groups[g].iter().copied()).collect(),
            Apply::Pair { producer, consumer } => self.groups[*producer].union(&self.groups[*consumer]).copied().collect(),
        }
    }

    fn touches(&self, apply: &Apply, taken: &BTreeSet<usize>) -> bool {
        !self.apply_set(apply).is_disjoint(taken)
    }

    fn best(candidates: &[Candidate], phase: &[Rule], order: Order) -> Option<usize> {
        let net = |c: &Candidate| c.decision.saving - c.decision.penalty;
        let prologue = |g: usize| candidates.iter().filter(|p| p.decision.verdict.is_ok() && matches!(p.apply, Apply::Prologue { producer, .. } if producer == g)).map(net).max();
        let deferred = |c: &Candidate| match c.apply {
            Apply::Pair { consumer, .. } if order == Order::Best && c.decision.rule == Rule::Epilogue && !phase.contains(&Rule::Prologue) => prologue(consumer).is_some_and(|n| n > net(c)),
            _ => false,
        };
        let legal = candidates.iter().enumerate().filter(|(_, c)| phase.contains(&c.decision.rule) && c.decision.verdict.is_ok() && !deferred(c));
        match order {
            Order::Best => legal.max_by_key(|(i, c)| (net(c), std::cmp::Reverse(*i))).map(|(i, _)| i),
            Order::Worst => legal.min_by_key(|(i, c)| (net(c), *i)).map(|(i, _)| i),
        }
    }

    fn upstream(&self, g: &BTreeSet<usize>, h: usize) -> BTreeSet<usize> {
        let mut out = BTreeSet::new();
        let mut stack = vec![h];
        while let Some(n) = stack.pop() {
            for v in self.values.iter().filter(|v| g.contains(&v.writer) && v.readers.iter().any(|(r, _)| *r == n)) {
                if !self.units[v.writer].anchored() && out.insert(v.writer) {
                    stack.push(v.writer);
                }
            }
        }
        out
    }

    fn group_penalty(&self, g: &BTreeSet<usize>) -> u64 {
        let mut penalty = self.extra(g);
        for &h in g.iter().filter(|&&u| self.units[u].heavy()) {
            let Some(geo) = self.geometry_in(g, h) else { continue };
            let up = self.upstream(g, h);
            if !up.is_empty() {
                penalty += self.reread(h, geo, &up);
            }
        }
        if let Some(a) = self.anchor(g)
            && let Some(serial) = self.units[a].geometry.and_then(|g| g.split())
            && self.values.iter().any(|v| v.writer == a && v.readers.iter().any(|(r, _)| g.contains(r)))
        {
            penalty += (serial as u64 + 1) * self.costs.round_trip_bytes;
        }
        penalty
    }

    pub(crate) fn cost(&self, groups: &[BTreeSet<usize>]) -> u64 {
        let launches: u64 = groups.iter().map(|g| self.launches(g) as u64).sum::<u64>() * self.costs.launch_bytes;
        let mut traffic = 0;
        for v in &self.values {
            let split = self.units[v.writer].geometry.is_some_and(|g| g.split().is_some());
            if split || Self::needs_memory(groups, v) {
                traffic += self.bytes(&v.tensor);
            }
            traffic += v.readers.iter().filter(|(r, _)| split || !Self::served(groups, v, *r)).map(|(_, t)| self.bytes(t)).sum::<u64>();
        }
        launches + traffic + groups.iter().map(|g| self.group_penalty(g)).sum::<u64>()
    }

    fn explore(&mut self, start: Vec<BTreeSet<usize>>, cap: usize) -> (Vec<BTreeSet<usize>>, u64, usize, bool) {
        let mut seen: BTreeSet<Vec<BTreeSet<usize>>> = BTreeSet::from([start.clone()]);
        let mut stack = vec![start.clone()];
        let mut best = (self.cost(&start), start);
        while let Some(state) = stack.pop() {
            if seen.len() >= cap {
                return (best.1, best.0, seen.len(), true);
            }
            self.groups = state.clone();
            let open: Vec<Candidate> = self.candidates().into_iter().filter(|c| matches!(c.decision.verdict, Ok(()) | Err(Reason::Cost))).collect();
            for c in open {
                self.groups = state.clone();
                self.apply(&c.apply);
                let mut next = std::mem::take(&mut self.groups);
                next.sort();
                if next.iter().any(|g| self.budget(g).is_err()) || !seen.insert(next.clone()) {
                    continue;
                }
                let cost = self.cost(&next);
                if cost < best.0 {
                    best = (cost, next.clone());
                }
                stack.push(next);
            }
        }
        (best.1, best.0, seen.len(), false)
    }

    fn search(&mut self, cap: usize) -> (u64, u64, Vec<BTreeSet<usize>>, usize, bool) {
        let saved = std::mem::take(&mut self.groups);
        let start: Vec<BTreeSet<usize>> = (0..self.units.len()).map(|u| BTreeSet::from([u])).collect();
        let base = self.cost(&start);
        let greedy = base.saturating_sub(self.cost(&saved));
        let (groups, cost, states, capped) = self.explore(start, cap);
        self.groups = saved;
        (greedy, base.saturating_sub(cost), groups, states, capped)
    }
}

const PHASES: [&[Rule]; 2] = [&[Rule::Epilogue, Rule::Light, Rule::Fill], &[Rule::Prologue]];

#[allow(clippy::too_many_arguments)]
fn fuse_section(units: Vec<Unit>, internal: &BTreeSet<Place>, costs: &Costs, count: Count, name: String, repeats: usize, emits: Option<Emits>, probe: Option<Probe>) -> SectionFusion {
    fuse_section_with(units, internal, costs, count, name, repeats, emits, false, probe)
}

fn labelled(units: &[Unit], groups: &[BTreeSet<usize>]) -> Vec<Vec<String>> {
    groups.iter().map(|g| g.iter().map(|&u| units[u].label.clone()).collect()).collect()
}

#[allow(clippy::too_many_arguments)]
fn fuse_section_with(
    units: Vec<Unit>,
    internal: &BTreeSet<Place>,
    costs: &Costs,
    count: Count,
    name: String,
    repeats: usize,
    emits: Option<Emits>,
    compute_prologue: bool,
    probe: Option<Probe>,
) -> SectionFusion {
    let (vals, ins, outs) = values(&units, internal);
    let order = probe.map_or(Order::Best, |p| p.order);
    let mut engine = Engine {
        units: &units,
        values: vals,
        ins,
        outs,
        groups: (0..units.len()).map(|u| BTreeSet::from([u])).collect(),
        costs,
        count,
        emits,
        compute_prologue,
        order,
        split: false,
        budgeted: false,
        tilings: RefCell::new(HashMap::new()),
    };
    let launches_before = units.iter().map(|u| u.launches).sum();
    let (fused, seen) = engine.run();
    let search = probe.map(|p| {
        let (greedy_score, best, groups, states, capped) = engine.search(p.cap);
        let mut greedy: Vec<BTreeSet<usize>> = engine.groups.clone();
        greedy.sort();
        let only = |a: &[BTreeSet<usize>], b: &[BTreeSet<usize>]| -> Vec<BTreeSet<usize>> { a.iter().filter(|g| !b.contains(g)).cloned().collect() };
        Search { greedy: greedy_score, best, states, capped, split: engine.split, greedy_only: labelled(&units, &only(&greedy, &groups)), best_only: labelled(&units, &only(&groups, &greedy)) }
    });
    let mut ordered = engine.groups.clone();
    ordered.sort_by_key(|g| (g.iter().copied().find(|&u| units[u].heavy()).unwrap_or(*g.first().unwrap()), g.len()));
    let groups: Vec<Group> = ordered.iter().map(|g| Group { units: engine.labels(g), members: g.iter().copied().collect(), ops: engine.ops(g), launches: engine.launches(g) }).collect();
    let together = |d: &Decision| groups.iter().any(|g| d.producer.iter().chain(d.consumers.iter().flatten()).all(|u| g.units.contains(u)));
    let mut rejected: Vec<Decision> = Vec::new();
    for d in seen.into_iter().filter(|d| d.verdict.is_err() && !together(d)) {
        if !rejected.iter().any(|r| r.rule == d.rule && r.producer == d.producer && r.consumers == d.consumers) {
            rejected.push(d);
        }
    }
    let launches_after = groups.iter().map(|g| g.launches).sum();
    drop(engine);
    SectionFusion { name, repeats, units, groups, fused, rejected, launches_before, launches_after, search }
}

pub struct Section<'a> {
    pub name: String,
    pub repeats: usize,
    pub phase: Phase,
    pub layer: usize,
    pub ops: &'a [Op],
}

#[allow(clippy::too_many_arguments)]
pub fn fuse_ops(spec: &Spec, signer: &Signer, target: &kir::Target, count: Count, costs: &Costs, section: Section, emits: Option<Emits>) -> Result<SectionFusion> {
    fuse_ops_probed(spec, signer, target, count, costs, section, emits, None)
}

#[allow(clippy::too_many_arguments)]
pub fn fuse_ops_probed(spec: &Spec, signer: &Signer, target: &kir::Target, count: Count, costs: &Costs, section: Section, emits: Option<Emits>, probe: Option<Probe>) -> Result<SectionFusion> {
    let mut lower = Lower { spec, signer, target, count, phase: section.phase, layer: section.layer, units: Vec::new(), internal: BTreeSet::new() };
    for (i, op) in section.ops.iter().enumerate() {
        lower.op(i, op)?;
    }
    let Lower { mut units, internal, .. } = lower;
    unique_labels(&mut units);
    Ok(fuse_section(units, &internal, costs, count, section.name, section.repeats, emits, probe))
}

pub fn denoiser_units(graph: &crate::denoiser::DenoiserGraph, dspec: &crate::denoiser::DenoiserSpec, ops: &[Op], count: Count) -> Result<(Vec<Unit>, BTreeSet<Place>)> {
    use crate::plan::DitOp;
    let signer = crate::denoiser::Signer { graph, spec: dspec };
    let mut units = Vec::new();
    let mut internal = BTreeSet::new();
    for (i, op) in ops.iter().enumerate() {
        let Op::Dit(d) = op else { anyhow::bail!("{} is not a denoiser op", op.label()) };
        let sig = signer.sign(d)?;
        let flops = signer.flops(d, &count)?;
        match *d {
            DitOp::Linear { add, .. } => {
                let out = sig.writes[0].clone();
                let n = out.cols;
                let tile = (kir::vision::GEMM_BN as usize).min(n.max(1));
                let geo = Geometry {
                    smem: kir::vision::GEMM_SMEM as u64,
                    regs: acc_regs((kir::vision::GEMM_BM * kir::vision::GEMM_BN) as usize, kir::vision::GEMM_THREADS),
                    ..Geometry::tiled(tile, n.div_ceil(tile), kir::vision::GEMM_BM as usize)
                };
                let mut reads: Vec<Tensor> = sig.reads.clone();
                reads.truncate(2);
                let main_out = if add {
                    let acc = Tensor::new(Place::Local(format!("{} acc {i}", d.label())), out.rows, n, Form::F32);
                    internal.insert(acc.place.clone());
                    acc
                } else {
                    out.clone()
                };
                let mut u = Unit::new(d.label(), i, Class::Gemm, reads, vec![main_out.clone()]).with_geometry(Some(geo)).with_part(Part::Main);
                u.flops = flops;
                units.push(u);
                if add {
                    units.push(Unit::new(format!("{} residual", d.label()), i, Class::Elementwise, vec![main_out, out.clone()], vec![out]).with_part(Part::Residual));
                }
            }
            _ => {
                let row = match d {
                    DitOp::Modulate { .. } => dspec.hidden(),
                    DitOp::AxisRope { .. } => dspec.size("head_dim")?,
                    _ => sig.writes.first().map_or(1, |t| t.cols),
                };
                let mut u = Unit::new(d.label(), i, sig.class, sig.reads, sig.writes).with_row(row);
                u.flops = flops;
                units.push(u);
            }
        }
    }
    unique_labels(&mut units);
    Ok((units, internal))
}

pub fn denoiser_fusion(graph: &crate::denoiser::DenoiserGraph, dspec: &crate::denoiser::DenoiserSpec, plan: &Plan, count: Count, costs: &Costs, compute_prologue: bool) -> Result<Vec<SectionFusion>> {
    denoiser_probed(graph, dspec, plan, count, costs, compute_prologue, None)
}

pub fn denoiser_probed(
    graph: &crate::denoiser::DenoiserGraph,
    dspec: &crate::denoiser::DenoiserSpec,
    plan: &Plan,
    count: Count,
    costs: &Costs,
    compute_prologue: bool,
    probe: Option<Probe>,
) -> Result<Vec<SectionFusion>> {
    let mut out = Vec::new();
    let mut parts: Vec<(String, usize, &[Op])> = vec![("head".into(), 1, &plan.head)];
    for (b, g) in plan.blocks.iter().zip(&graph.block) {
        parts.push((format!("layer {}", g.name), dspec.size(&g.count)?, &b.ops));
    }
    parts.push(("tail".into(), 1, &plan.tail));
    for (name, repeats, ops) in parts {
        let (mut units, mut internal) = denoiser_units(graph, dspec, ops, count)?;
        split_streams(&mut units);
        if name != "head" {
            for u in &units {
                for t in u.reads.iter().chain(&u.writes) {
                    if let Place::Local(n) = &t.place
                        && n != "x"
                        && !n.starts_with("x ")
                    {
                        internal.insert(t.place.clone());
                    }
                }
            }
        }
        out.push(fuse_section_with(units, &internal, costs, count, name, repeats, None, compute_prologue, probe));
    }
    Ok(out)
}

fn split_streams(units: &mut [Unit]) {
    let tag = |t: &mut Tensor| {
        if let (Place::Local(n), Rows::Image | Rows::Text | Rows::Latent) = (&t.place, t.rows) {
            t.place = Place::Local(format!("{n} {}", if t.rows == Rows::Text { "text" } else { "image" }));
        }
    };
    let mut joint: BTreeSet<String> = BTreeSet::new();
    for u in units.iter() {
        for t in u.reads.iter().chain(&u.writes) {
            if let (Place::Local(n), Rows::Joint) = (&t.place, t.rows) {
                joint.insert(n.clone());
            }
        }
    }
    for u in units.iter_mut() {
        for t in u.reads.iter_mut().chain(u.writes.iter_mut()) {
            if !matches!(&t.place, Place::Local(n) if joint.contains(n)) {
                tag(t);
            }
        }
    }
}

pub fn fuse_units(units: Vec<Unit>, internal: &BTreeSet<Place>, costs: &Costs, count: Count, name: String, emits: Option<Emits>) -> SectionFusion {
    let mut units = units;
    unique_labels(&mut units);
    fuse_section(units, internal, costs, count, name, 1, emits, None)
}

pub fn unfused_units(units: Vec<Unit>, count: Count, name: String) -> SectionFusion {
    let mut units = units;
    unique_labels(&mut units);
    let groups: Vec<Group> = units.iter().enumerate().map(|(i, u)| Group { units: vec![u.label.clone()], members: vec![i], ops: vec![u.op], launches: u.launches }).collect();
    let launches = units.iter().map(|u| u.launches).sum();
    let _ = count;
    SectionFusion { name, repeats: 1, units, groups, fused: Vec::new(), rejected: Vec::new(), launches_before: launches, launches_after: launches, search: None }
}

pub fn fusion_report(spec: &Spec, plan: &Plan, count: Count, target: &kir::Target, costs: &Costs) -> Result<FusionReport> {
    probed_report(spec, plan, count, target, costs, None)
}

pub fn probed_report(spec: &Spec, plan: &Plan, count: Count, target: &kir::Target, costs: &Costs, probe: Option<Probe>) -> Result<FusionReport> {
    let signer = Signer::new(spec)?.ranked(ranked(plan));
    let mut out = Vec::new();
    for s in sections(spec, plan).into_iter().filter(|s| !s.ops.is_empty()) {
        let section = Section { name: s.name, repeats: s.repeats, phase: plan.phase, layer: s.layer, ops: s.ops };
        out.push(fuse_ops_probed(spec, &signer, target, count, costs, section, None, probe)?);
    }
    Ok(FusionReport { phase: plan.phase, count, costs: *costs, sections: out, capture: Vec::new() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signature::Layout;

    fn idle(op: usize, label: &str, reads: Vec<Tensor>, writes: Vec<Tensor>) -> Unit {
        let mut unit = Unit::new(label, op, Class::Elementwise, reads, writes);
        unit.launches = 0;
        unit
    }

    #[test]
    fn zero_launch_pair_is_opaque_not_underflow() {
        let tensor = |buf| Tensor { place: Place::Buf(buf), rows: Rows::Tokens, cols: 64, form: Form::F32, layout: Layout::RowMajor };
        let units = vec![idle(0, "a", vec![], vec![tensor(Buf::X)]), idle(1, "b", vec![tensor(Buf::X)], vec![tensor(Buf::Xn)])];
        let costs = Costs::for_target(&kir::Target::sm_120());
        let fused = fuse_section_with(units, &BTreeSet::new(), &costs, Count::new(Phase::Decode, 1, 1), "idle".into(), 1, None, false, None);
        assert!(fused.fused.is_empty());
        let pair = fused.rejected.iter().find(|d| d.producer == ["a"]).unwrap();
        assert_eq!(pair.verdict, Err(Reason::Opaque));
    }

    fn local(name: &str, cols: usize) -> Tensor {
        Tensor::new(Place::Local(name.into()), Rows::Tokens, cols, Form::F32)
    }

    fn gemm(cols: usize, n: usize, alts: Vec<(Geometry, u64)>) -> Unit {
        Unit::new("proj", 0, Class::Gemm, vec![local("x", 64)], vec![local("y", n)]).with_geometry(Some(Geometry::tiled(cols, n.div_ceil(cols), 1))).with_tilings(alts).with_part(Part::Main)
    }

    fn neox(head: usize, n: usize) -> Map {
        let c = Ix::var("c");
        let partner = c.clone().over(head as i64).times(head as i64).plus(c.clone().modulo(head as i64).plus(Ix::lit(head as i64 / 2)).modulo(head as i64));
        Map::new(0, n, vec![c.clone(), partner], 1, c).needing(head)
    }

    fn run(units: Vec<Unit>) -> SectionFusion {
        let internal = BTreeSet::from([Place::Local("y".into())]);
        fuse_section_with(units, &internal, &Costs::for_target(&kir::Target::sm_120()), Count::new(Phase::Decode, 1, 1), "t".into(), 1, None, false, None)
    }

    #[test]
    fn a_head_pair_map_needs_a_block_that_owns_the_head() {
        let rope = |n| Unit::new("rope", 1, Class::Elementwise, vec![local("y", n)], vec![local("z", n)]).with_maps(vec![neox(64, n)]);
        let narrow = run(vec![gemm(16, 256, Vec::new()), rope(256)]);
        let d = narrow.rejected_between("proj", "rope").unwrap();
        assert!(matches!(&d.verdict, Err(Reason::Footprint { dim: Dim::Cols, owned: 16, .. })), "{}", d.describe());
        let negotiated = run(vec![gemm(16, 256, vec![(Geometry::tiled(32, 8, 1), 10), (Geometry::tiled(64, 4, 1), 20), (Geometry::tiled(128, 2, 1), 5)]), rope(256)]);
        let d = negotiated.fused.iter().find(|d| d.producer == ["proj"]).unwrap();
        assert_eq!(d.penalty, 5, "the cheapest tiling whose blocks own whole heads: {}", d.describe());
        let aligned = run(vec![gemm(64, 256, Vec::new()), rope(256)]);
        assert_eq!(aligned.fused[0].penalty, 0);
        assert_eq!(aligned.fused[0].edges, [("proj".to_string(), "rope".to_string(), Edge::InTile)]);
    }

    #[test]
    fn a_cache_write_scatters_and_its_readers_wait_for_the_grid() {
        let cache = Tensor::new(Place::Cache("k".into()), Rows::Tokens, 64, Form::F32);
        let write = Unit::new("kv write", 1, Class::Elementwise, vec![local("y", 128)], vec![cache.clone()])
            .with_maps(vec![Map::new(64, 128, vec![Ix::var("c")], 1, Ix::var("c").plus(Ix::lit(-64))).into(0, Ix::var("c").plus(Ix::lit(-64)), Ix::var("slot"))]);
        let reader = Unit::new("read", 2, Class::Elementwise, vec![cache], vec![local("w", 64)]);
        let s = run(vec![gemm(32, 128, Vec::new()), write, reader]);
        assert!(s.group_of("kv write").iter().any(|g| g.units.iter().any(|u| u == "proj")), "{:?}", s.groups);
        assert!(s.group_of("read").iter().all(|g| !g.units.iter().any(|u| u == "kv write")), "{:?}", s.groups);
    }

    #[test]
    fn a_split_producer_feeds_its_reduce_through_a_grid_barrier() {
        let split = Unit::new("proj", 0, Class::Gemm, vec![local("x", 64)], vec![local("parts", 256)]).with_geometry(Some(Geometry { serial: 2, ..Geometry::tiled(64, 4, 1) })).with_part(Part::Main);
        let norm = Unit::new("norm", 1, Class::RowReduce, vec![local("parts", 256)], vec![local("z", 256)]).with_row(256);
        let s = run(vec![split, norm]);
        let d = s.rejected_between("proj", "norm").unwrap();
        assert!(matches!(&d.verdict, Err(Reason::Footprint { dim: Dim::Cols, owned: 0, .. })), "{}", d.describe());
    }

    #[test]
    fn owner_is_derived_from_the_binding() {
        assert_eq!(Geometry::tiled(8, 4, 1).owner(), Owner::Tile { cols: 8 });
        assert_eq!(Geometry { flat: true, ..Geometry::tiled(256, 4, 1) }.owner(), Owner::Flat { cols: 256 });
        assert_eq!(Geometry { serial: 3, ..Geometry::tiled(64, 4, 1) }.owner(), Owner::Split { serial: 3 });
    }
}
