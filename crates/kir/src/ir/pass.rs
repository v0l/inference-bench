use super::gemm::{self as rule, SPLITS, TOKENS};
use super::gemv::W;
use super::{Access, Atom, Buffer, Form, Grid, Ix, Kernel, Owner, ReduceOp, Region, Role, Schedule, Scope, Space, Stage, Swizzle, Via};
use crate::expr::Expr;
use crate::layout::{Layout, Nest, leaf, tuple};
use crate::{Feature, Target};

pub const COPY: &str = "q";
pub const PART: &str = "part";
pub const RED: &str = "red";
pub const FULL: &str = "full";
pub const EMPTY: &str = "empty";
pub const SCALE_FULL: &str = "sfull";
pub const SCALE_EMPTY: &str = "sempty";
const TMA_ALIGN: u64 = 1024;
const TMA_MIN_BOX_BITS: u64 = crate::gemm::F4A_TMA_SCALE_BOX as u64 * 8;
const CHUNK_BITS: u64 = 128;
const PAD_BITS: u64 = 128;

#[derive(Clone, Debug, PartialEq)]
pub struct Lowered {
    pub main: Kernel,
    pub reduce: Option<Kernel>,
}

pub fn run(k: Kernel, t: &Target) -> Result<Lowered, String> {
    reduce(fragment(pipeline(stage(k, t)?, t)?, t)?, t)
}

fn k_loop(body: &[Stage]) -> Option<usize> {
    body.iter().position(|s| matches!(s, Stage::Loop { owner: Owner::Block, axis, schedule, .. } if axis == "k" && !matches!(schedule, Schedule::Unroll(_))))
}

pub fn k_tile(k: &Kernel) -> Option<u64> {
    let i = k_loop(&k.body)?;
    match &k.body[i] {
        Stage::Loop { step, .. } => step.lit_value().map(|v| v as u64),
        _ => None,
    }
}

pub fn fold(k: &Kernel) -> Option<u64> {
    let mut out = None;
    Stage::walk(&k.body, &mut |s| {
        if let Stage::Loop { var, step, .. } = s
            && var == "kf"
        {
            out = step.lit_value().map(|v| v as u64);
        }
    });
    out
}

pub fn depth(k: &Kernel) -> u32 {
    let Some(i) = k_loop(&k.body) else { return 1 };
    match &k.body[i] {
        Stage::Loop { schedule: Schedule::Pipelined { depth }, .. } => *depth,
        _ => 1,
    }
}

pub fn ldmatrix_ready(t: &Target, form: Form, atom: Atom) -> bool {
    t.has(Feature::Mma16816) && matches!((form, atom), (Form::Bf16 | Form::Planes { .. } | Form::F16, Atom::Mma16816) | (Form::Fp8 { .. }, Atom::MmaE4m3) | (Form::Fp4 { .. }, Atom::BlockScaledFp4))
}

pub fn swizzle_for(row_bytes: u64) -> Swizzle {
    let chunks = (row_bytes / 16).max(1);
    let log = |v: u64| 63 - v.leading_zeros();
    Swizzle { bits: log(chunks).min(3), base: 4, shift: log(row_bytes).max(7) - 4 }
}

fn with_planes(per: Layout, planes: u64) -> Result<Layout, String> {
    if planes == 1 {
        return Ok(per);
    }
    let span = per.leaves().iter().map(|(s, d)| s * d).max().unwrap_or(1).max(per.cosize());
    let modes = |n: Nest| match n {
        Nest::Tuple(v) => v,
        l => vec![l],
    };
    let shape: Vec<Nest> = std::iter::once(leaf(planes)).chain(modes(per.shape)).collect();
    let stride: Vec<Nest> = std::iter::once(leaf(span)).chain(modes(per.stride)).collect();
    Layout::new(tuple(shape), tuple(stride))
}

struct Staged {
    region: Region,
    name: String,
    base: Ix,
    form: Form,
}

pub fn stage(mut k: Kernel, t: &Target) -> Result<Kernel, String> {
    let Some(h) = k.hints else { return Ok(k) };
    let globals: Vec<Region> = k.regions.iter().filter(|r| k.buffer(&r.bufs[0]).is_some_and(|b| b.space == Space::Global)).cloned().collect();
    if globals.is_empty() || k.buffers.iter().any(|b| b.space == Space::Staged && b.name.ends_with("_s")) {
        return Ok(k);
    }
    let kl = k_loop(&k.body).ok_or_else(|| format!("pass stage: {} has no k loop", k.name))?;
    let Stage::Loop { var: kt, .. } = &k.body[kl] else { unreachable!() };
    let kt = kt.clone();
    let atom = rule::atom_for(t, rule::weight_form(&k), rule::act_form(&k));
    let tma = h.tma && t.has(Feature::Tma);
    let threads_copy = t.has(Feature::CpAsync);
    let mut staged: Vec<Staged> = Vec::new();
    let mut padded: Vec<(String, u64)> = Vec::new();
    let mut copies = Vec::new();
    for region in globals {
        let src = k.buffer(&region.bufs[0]).ok_or_else(|| format!("pass stage: {} has no buffer {}", k.name, region.bufs[0]))?.clone();
        let operand = region.role == Role::Operand;
        let decode = operand && region.bufs[0] == W && h.decode_in_load;
        let form = match h.staged_form {
            Some(f) => f,
            None if decode => Form::Bf16,
            None => src.form,
        };
        let row_bits = region.width * form.bits();
        let box_bits = if tma && !operand { row_bits.max(TMA_MIN_BOX_BITS) } else { row_bits };
        let width = box_bits / form.bits();
        let ld = operand && region.layout.is_none() && ldmatrix_ready(t, form, atom);
        let pad = operand && region.layout.is_none() && atom != Atom::Fma && !ld;
        let pitch = if pad { (box_bits + PAD_BITS) / form.bits() } else { width };
        let per = match &region.layout {
            Some(l) => l.clone(),
            None => Layout::flat(&[region.rows, width], &[pitch, 1])?,
        };
        let name = Region::staged(&region.bufs[0]);
        let mut dims = vec![region.rows, width];
        if region.planes > 1 {
            dims.insert(0, region.planes);
        }
        let mut b = Buffer::new(&name, Space::Staged, &dims, with_planes(per, region.planes)?, form)?;
        if ld {
            b.swizzle = Some(swizzle_for(row_bits / 8));
        }
        if pad {
            padded.push((name.clone(), region.rows));
        } else if !operand
            && let Some((host, _)) = padded.iter().find(|(_, rows)| *rows == region.rows)
            && box_bits <= PAD_BITS
        {
            b.inside = Some(host.clone());
        }
        k.buffers.push(b);
        let base = if width > region.width { Ix::var(&kt).over(region.per_k as i64).over(width as i64).times(width as i64) } else { Ix::var(&kt).over(region.per_k as i64) };
        let run = match &region.layout {
            Some(l) => l.mode(1).and_then(|m| m.leaves().first().copied()).filter(|(_, d)| *d == 1).map_or(1, |(s, _)| s),
            None => width,
        };
        let vec = if threads_copy || tma { (CHUNK_BITS.min(box_bits) / form.bits()).max(1).min(run) } else { 1 };
        let via = if tma {
            Via::Tma
        } else if decode {
            Via::Plain
        } else if threads_copy {
            Via::CpAsync { bytes: (vec * form.bits() / 8) as u32 }
        } else {
            Via::Plain
        };
        let chunks = width / vec;
        for (p, buf) in region.bufs.iter().enumerate() {
            let col = base.clone().plus(Ix::var("ch").times(vec as i64));
            let at = vec![region.at.clone(), col.clone()];
            let mut dst = vec![Ix::var("r"), Ix::var("ch").times(vec as i64)];
            if region.planes > 1 {
                dst.insert(0, Ix::lit(p as i64));
            }
            let read = if decode {
                let scales = weight_scales(&k.body, &region.at, &col)?;
                Stage::Decode { dst: "v".into(), src: Access::wide(buf, at, vec as u32), scales, format: src.form, via }
            } else {
                Stage::Load { dst: "v".into(), src: Access::wide(buf, at, vec as u32), via }
            };
            let body = vec![
                Stage::Let { var: "r".into(), value: Ix::var(COPY).over(chunks as i64) },
                Stage::Let { var: "ch".into(), value: Ix::var(COPY).modulo(chunks as i64) },
                read,
                Stage::Store { dst: Access::wide(&name, dst, vec as u32), value: "v".into(), form, by: super::By::All },
            ];
            let copy = Stage::Loop {
                var: COPY.into(),
                axis: "k".into(),
                start: Ix::var("thread"),
                end: Ix::lit((region.rows * chunks) as i64),
                step: Ix::var("threads"),
                schedule: Schedule::Thread,
                owner: Owner::Thread,
                body,
            };
            copies.push(if width > region.width { Stage::When { lhs: Ix::var(&kt).modulo(span_k(width, &region)), rhs: Ix::lit(1), body: vec![copy] } } else { copy });
        }
        staged.push(Staged { region, name, base, form });
    }
    if tma {
        for b in [FULL, EMPTY] {
            k.buffers.push(Buffer::flat(b, Space::Staged, &[1], Form::Mbarrier)?);
        }
        if staged.iter().any(|s| s.region.role == Role::Scales) {
            for b in [SCALE_FULL, SCALE_EMPTY] {
                k.buffers.push(Buffer::flat(b, Space::Staged, &[1], Form::Mbarrier)?);
            }
        }
        k.align = TMA_ALIGN;
    }
    let Stage::Loop { var, axis, start, end, step, schedule, owner, body } = k.body.remove(kl) else { unreachable!() };
    let decoded = h.decode_in_load;
    let compute = restage(body, &staged, decoded)?;
    let mut inner = copies;
    inner.push(Stage::Barrier { scope: Scope::Block });
    inner.extend(compute);
    inner.push(Stage::Barrier { scope: Scope::Block });
    k.body.insert(kl, Stage::Loop { var, axis, start, end, step, schedule, owner, body: inner });
    Ok(k)
}

fn weight_scales(body: &[Stage], at: &Ix, col: &Ix) -> Result<Vec<Access>, String> {
    let mut found = None;
    Stage::walk(body, &mut |s| {
        if let Stage::Decode { src, scales, .. } = s
            && src.buf == W
            && found.is_none()
        {
            found = Some((src.clone(), scales.clone()));
        }
    });
    let (src, scales) = found.ok_or("pass stage: no weight decode to move into the load")?;
    let (row, kk) = (src.map[0].clone(), src.map[1].clone());
    Ok(scales.into_iter().map(|a| a.map_ix(&|i| i.replace(&row, at).replace(&kk, col))).collect())
}

fn restage(stages: Vec<Stage>, staged: &[Staged], decoded: bool) -> Result<Vec<Stage>, String> {
    let err = std::cell::RefCell::new(None);
    let map = |a: Access| -> Access {
        for s in staged {
            if let Some(p) = s.region.bufs.iter().position(|b| *b == a.buf) {
                let Some(Some(local)) = s.region.at.unify(&a.map[0], "r") else {
                    err.borrow_mut().get_or_insert(format!("pass stage: {} at {} is not a row of its region {}", a.buf, a.map[0], s.region.at));
                    return a;
                };
                let mut map = vec![local, a.map[1].clone().minus(s.base.clone())];
                if s.region.planes > 1 {
                    map.insert(0, Ix::lit(p as i64));
                }
                return Access { buf: s.name.clone(), map, width: a.width };
            }
        }
        a
    };
    let out = Stage::map_access(stages, &map);
    if let Some(e) = err.into_inner() {
        return Err(e);
    }
    let staged_form = |buf: &str| staged.iter().find(|s| s.name == buf).map(|s| s.form);
    Ok(Stage::map(out, &mut |s| match s {
        Stage::Decode { dst, src, format, via, .. } if decoded && src.map.len() >= 2 && staged_form(&src.buf).is_some() && staged.iter().any(|x| x.name == src.buf && x.region.bufs[0] == W) => {
            vec![Stage::Decode { dst, format: staged_form(&src.buf).unwrap_or(format), src, scales: Vec::new(), via }]
        }
        s => vec![s],
    }))
}

fn ring(stages: Vec<Stage>, names: &[String], slot: &Ix) -> Vec<Stage> {
    Stage::map_access(stages, &|a| if names.contains(&a.buf) { Access { map: std::iter::once(slot.clone()).chain(a.map).collect(), ..a } } else { a })
}

fn span_k(width: u64, region: &Region) -> i64 {
    (width * region.per_k) as i64
}

fn tma_on(k: &Kernel, t: &Target) -> bool {
    k.hints.is_some_and(|h| h.tma) && t.has(Feature::Tma)
}

pub fn scale_slots(depth: u32, bk: i64, span: i64) -> u64 {
    ((depth as i64 - 1) * bk + span - 1).div_euclid(span) as u64 + 1
}

fn ring_bytes(k: &Kernel, names: &[String], scales: Option<&(Vec<String>, i64)>, d: u32, bk: i64) -> u64 {
    let slots = scales.map_or(1, |s| scale_slots(d, bk, s.1));
    k.buffers
        .iter()
        .filter(|b| b.space == Space::Staged && b.inside.is_none())
        .map(|b| {
            let ring = if names.contains(&b.name) {
                d as u64
            } else if scales.is_some_and(|s| s.0.contains(&b.name)) {
                slots
            } else {
                1
            };
            Buffer { ring, ..b.clone() }.bytes()
        })
        .sum::<u64>()
        + k.align
}

fn scale_ring(k: &Kernel) -> Option<(Vec<String>, i64)> {
    let wide: Vec<(String, i64)> = k
        .regions
        .iter()
        .filter(|r| r.role == Role::Scales)
        .filter_map(|r| k.buffer(&Region::staged(&r.bufs[0])).filter(|b| b.dims[b.dims.len() - 1] > r.width).map(|b| (b.name.clone(), span_k(b.dims[b.dims.len() - 1], r))))
        .collect();
    let span = wide.first()?.1;
    if wide.iter().any(|(_, s)| *s != span) || k.buffer(SCALE_FULL).is_none() {
        return None;
    }
    Some((wide.into_iter().map(|(n, _)| n).chain([SCALE_FULL.to_string(), SCALE_EMPTY.to_string()]).collect(), span))
}

fn subst_all(stages: Vec<Stage>, var: &str, with: &Ix) -> Vec<Stage> {
    Stage::map_ix(stages, &|i| i.subst(var, with))
}

pub fn pipeline(mut k: Kernel, t: &Target) -> Result<Kernel, String> {
    let Some(h) = k.hints else { return Ok(k) };
    let Some(kl) = k_loop(&k.body) else { return Ok(k) };
    if depth(&k) > 1 {
        return Ok(k);
    }
    let mut names: Vec<String> = Vec::new();
    if let Stage::Loop { body, .. } = &k.body[kl] {
        Stage::walk(body, &mut |s| {
            if let Stage::Loop { var, body, .. } = s
                && var == COPY
            {
                for st in body {
                    if let Stage::Store { dst, .. } = st
                        && !names.contains(&dst.buf)
                    {
                        names.push(dst.buf.clone());
                    }
                }
            }
        });
    }
    for b in &k.buffers {
        if b.form == Form::Mbarrier && !names.contains(&b.name) {
            names.push(b.name.clone());
        }
    }
    let scales = if tma_on(&k, t) { scale_ring(&k) } else { None };
    if let Some((wide, _)) = &scales {
        names.retain(|n| !wide.contains(n));
    }
    if names.is_empty() {
        if let Stage::Loop { schedule, .. } = &mut k.body[kl]
            && h.want > 1
        {
            *schedule = Schedule::Pipelined { depth: h.want };
        }
        return Ok(k);
    }
    let Stage::Loop { step, .. } = &k.body[kl] else { unreachable!() };
    let bk = step.lit_value().unwrap_or(1);
    let d = (h.floor.max(1)..=h.want).rev().find(|&d| ring_bytes(&k, &names, scales.as_ref(), d, bk) <= t.smem_limit as u64).unwrap_or(h.floor);
    if d <= 1 {
        return Ok(k);
    }
    let Stage::Loop { var: kt, axis, start, end, step, owner, body, .. } = k.body.remove(kl) else { unreachable!() };
    let split = body.iter().position(|s| matches!(s, Stage::Barrier { .. })).ok_or_else(|| format!("pass pipeline: {} has no staged loads in its k loop", k.name))?;
    let copies: Vec<Stage> = body[..split].to_vec();
    let compute: Vec<Stage> = body[split + 1..].iter().filter(|s| !matches!(s, Stage::Barrier { .. })).cloned().collect();
    let scale_slot = |at: Ix, s: &(Vec<String>, i64)| at.over(s.1).modulo(scale_slots(d, bk, s.1) as i64);
    let rings = |v: Vec<Stage>, at: Ix, slot: Ix| {
        let v = ring(v, &names, &slot);
        match &scales {
            Some(s) => ring(v, &s.0, &scale_slot(at, s)),
            None => v,
        }
    };
    let copies_at = |at: Ix, slot: Ix| rings(subst_all(copies.clone(), &kt, &at), at, slot);
    let tma = tma_on(&k, t);
    let consumers = k.grid.threads() as i64;
    let producer = |s: Vec<Stage>| -> Vec<Stage> {
        if !tma {
            return s;
        }
        let elected = Stage::map(s, &mut |s| match s {
            Stage::Loop { var, axis, end, owner, body, .. } if var == COPY => vec![Stage::Loop { var, axis, start: Ix::lit(0), end, step: Ix::lit(1), schedule: Schedule::Serial, owner, body }],
            s => vec![s],
        });
        vec![Stage::When { lhs: Ix::lit(consumers - 1), rhs: Ix::var("thread"), body: vec![Stage::When { lhs: Ix::var("thread"), rhs: Ix::lit(consumers + 1), body: elected }] }]
    };
    let consumer = |s: Vec<Stage>| -> Vec<Stage> {
        if !tma {
            return s;
        }
        vec![Stage::When { lhs: Ix::var("thread"), rhs: Ix::lit(consumers), body: subst_all(s, "threads", &Ix::lit(consumers)) }]
    };
    let kp = Ix::var("kp");
    let mut fill = vec![Stage::Let { var: "kp".into(), value: start.clone().plus(Ix::var("ps").times(step.lit_value().unwrap_or(1))) }];
    fill.push(Stage::When { lhs: kp.clone(), rhs: end.clone(), body: producer(copies_at(kp, Ix::var("ps"))) });
    let prologue =
        Stage::Loop { var: "ps".into(), axis: axis.clone(), start: Ix::lit(0), end: Ix::lit(d as i64 - 1), step: Ix::lit(1), schedule: Schedule::Unroll(d - 1), owner: Owner::Block, body: fill };
    let it = Ix::var("it");
    let kn = Ix::var("kn");
    let mut inner = vec![
        Stage::Barrier { scope: Scope::Block },
        Stage::Let { var: "it".into(), value: Ix::var(&kt).minus(start.clone()).over(step.lit_value().unwrap_or(1)) },
        Stage::Let { var: "kn".into(), value: Ix::var(&kt).plus(Ix::lit((d as i64 - 1) * step.lit_value().unwrap_or(1))) },
        Stage::When { lhs: kn.clone(), rhs: end.clone(), body: producer(copies_at(kn, it.clone().plus(Ix::lit(d as i64 - 1)).modulo(d as i64))) },
    ];
    inner.extend(consumer(rings(compute, Ix::var(&kt), it.modulo(d as i64))));
    let main = Stage::Loop { var: kt, axis, start, end, step, schedule: Schedule::Pipelined { depth: d }, owner, body: inner };
    let before: Vec<Stage> = k.body.drain(..kl).collect();
    let after: Vec<Stage> = std::mem::take(&mut k.body);
    let wrap = |v: Vec<Stage>| -> Vec<Stage> { v.into_iter().flat_map(|s| if matches!(s, Stage::Loop { .. }) { consumer(vec![s]) } else { vec![s] }).collect() };
    k.body = wrap(before);
    k.body.push(prologue);
    k.body.push(main);
    k.body.extend(wrap(after));
    for b in k.buffers.iter_mut().filter(|b| names.contains(&b.name)) {
        b.ring = d as u64;
    }
    if let Some((wide, span)) = &scales {
        let slots = scale_slots(d, bk, *span);
        for b in k.buffers.iter_mut().filter(|b| wide.contains(&b.name)) {
            b.ring = slots;
        }
    }
    if tma {
        k.grid.warps += rule::producer_warps();
    }
    Ok(k)
}

pub fn fragment(mut k: Kernel, t: &Target) -> Result<Kernel, String> {
    if k.hints.is_none() {
        return Ok(k);
    }
    let atom = rule::atom_for(t, rule::weight_form(&k), rule::act_form(&k));
    let ready: Vec<String> = k.buffers.iter().filter(|b| b.space == Space::Staged && b.swizzle.is_some()).map(|b| b.name.clone()).collect();
    k.body = Stage::map(std::mem::take(&mut k.body), &mut |s| match s {
        Stage::Dot { acc, a, b, .. } => vec![Stage::Dot { acc, a, b, atom }],
        Stage::Load { dst, src, .. } if ready.contains(&src.buf) => vec![Stage::Load { dst, src, via: Via::Ldmatrix }],
        Stage::Decode { dst, src, scales, format, .. } if ready.contains(&src.buf) => vec![Stage::Decode { dst, src, scales, format, via: Via::Ldmatrix }],
        s => vec![s],
    });
    let threads = k.grid.threads() as u64;
    if atom == Atom::Fma
        && let Some(acc) = k.buffer_mut(crate::heavy::ACC)
        && acc.dims.iter().product::<u64>() == threads
    {
        acc.space = Space::Staged;
    }
    Ok(k)
}

fn epilogue_at(body: &[Stage]) -> Option<usize> {
    body.iter().rposition(|s| matches!(s, Stage::Loop { axis, .. } if axis == "out"))
}

fn grid_reduce(body: &[Stage]) -> Option<usize> {
    body.iter().position(|s| matches!(s, Stage::Reduce { scope: Scope::Grid, .. }))
}

pub fn reduce(mut k: Kernel, _t: &Target) -> Result<Lowered, String> {
    if Stage::any(&k.body, &|s| matches!(s, Stage::Reduce { scope: Scope::Block, .. })) && k.buffer(RED).is_none() {
        k.buffers.push(Buffer::flat(RED, Space::Staged, &[k.grid.warps as u64], Form::F32)?);
    }
    let Some(gr) = grid_reduce(&k.body) else { return Ok(Lowered { main: k, reduce: None }) };
    k.body.remove(gr);
    let ei = epilogue_at(&k.body).ok_or_else(|| format!("pass reduce: {} has no epilogue after its grid reduce", k.name))?;
    let acc = k.buffer(crate::heavy::ACC).ok_or_else(|| format!("pass reduce: {} has no accumulator", k.name))?.clone();
    let (rows, cols) = (acc.dims[0], acc.dims[1]);
    let tokens = k.extent(TOKENS)?;
    let (n, out) = (k.extent("n")?, k.extent("out")?);
    let pair = n / out;
    k.buffers.push(Buffer::flat(PART, Space::Global, &[k.extent(SPLITS)?.max(1), tokens, n], Form::F32)?);
    let e = Ix::var("e");
    let store_part = vec![
        Stage::Let { var: "m".into(), value: Ix::var("m0").plus(e.clone().over(cols as i64)) },
        Stage::Let { var: "col".into(), value: Ix::var("n0").plus(e.clone().modulo(cols as i64)) },
        Stage::When {
            lhs: Ix::var("m"),
            rhs: Ix::var(TOKENS),
            body: vec![Stage::When {
                lhs: Ix::var("col"),
                rhs: Ix::var("n"),
                body: vec![
                    Stage::Load { dst: "a".into(), src: Access::new(crate::heavy::ACC, vec![e.clone().over(cols as i64), e.clone().modulo(cols as i64)]), via: Via::Plain },
                    Stage::Store { dst: Access::new(PART, vec![Ix::var("split"), Ix::var("m"), Ix::var("col")]), value: "a".into(), form: Form::F32, by: super::By::All },
                ],
            }],
        },
    ];
    let partial = Stage::Loop {
        var: "e".into(),
        axis: "n".into(),
        start: Ix::var("thread"),
        end: Ix::lit((rows * cols) as i64),
        step: Ix::var("threads"),
        schedule: Schedule::Thread,
        owner: Owner::Thread,
        body: store_part,
    };
    let epilogue = k.body.remove(ei);
    let Stage::Loop { body: epi_body, .. } = &epilogue else { unreachable!() };
    let guarded = epi_body.iter().find(|s| matches!(s, Stage::When { .. })).cloned().ok_or_else(|| format!("pass reduce: {} epilogue has no row guard", k.name))?;
    k.body.insert(ei, Stage::When { lhs: Ix::lit(1), rhs: Ix::var(SPLITS), body: vec![partial] });
    k.body.insert(ei + 1, Stage::When { lhs: Ix::var(SPLITS), rhs: Ix::lit(2), body: vec![epilogue.clone()] });
    let cells = tokens * out;
    let block = crate::gemm::BATCH_REDUCE_BLOCK as u64;
    let mut buffers: Vec<Buffer> = k.buffers.iter().filter(|b| b.space == Space::Global && b.name != PART && k_reads_in(&guarded, &b.name)).cloned().collect();
    buffers.push(k.buffer(PART).cloned().expect("pushed above"));
    buffers.push(Buffer::flat(crate::heavy::ACC, Space::Fragment, &[tokens, n], Form::F32)?);
    let sum = vec![
        Stage::Let { var: "col".into(), value: Ix::var("c").times(pair as i64).plus(Ix::var("h")) },
        Stage::Map { dst: "s".into(), expr: Expr::Lit("0".into()) },
        Stage::Loop {
            var: "sp".into(),
            axis: SPLITS.into(),
            start: Ix::lit(0),
            end: Ix::var(SPLITS),
            step: Ix::lit(1),
            schedule: Schedule::Serial,
            owner: Owner::Thread,
            body: vec![
                Stage::Load { dst: "p".into(), src: Access::new(PART, vec![Ix::var("sp"), Ix::var("m"), Ix::var("col")]), via: Via::Plain },
                Stage::Map { dst: "s".into(), expr: Expr::parse("s + p").expect("sum parses") },
            ],
        },
        Stage::Store { dst: Access::new(crate::heavy::ACC, vec![Ix::var("m"), Ix::var("col")]), value: "s".into(), form: Form::F32, by: super::By::All },
    ];
    let Stage::When { body: rest, .. } = guarded else { unreachable!() };
    let mut inner = vec![Stage::Loop {
        var: "h".into(),
        axis: "n".into(),
        start: Ix::lit(0),
        end: Ix::lit(pair as i64),
        step: Ix::lit(1),
        schedule: Schedule::Unroll(pair as u32),
        owner: Owner::Thread,
        body: sum,
    }];
    inner.extend(rest);
    let body = vec![
        Stage::Let { var: "ix".into(), value: Ix::var("blk").times(block as i64).plus(Ix::var("thread")) },
        Stage::Let { var: "m".into(), value: Ix::var("ix").over(out as i64) },
        Stage::Let { var: "c".into(), value: Ix::var("ix").modulo(out as i64) },
        Stage::Let { var: "m0".into(), value: Ix::lit(0) },
        Stage::Let { var: "n0".into(), value: Ix::lit(0) },
        Stage::When { lhs: Ix::var("ix"), rhs: Ix::lit(cells as i64), body: vec![Stage::When { lhs: Ix::var("m"), rhs: Ix::var(TOKENS), body: inner }] },
    ];
    let mut axes = k.axes.clone();
    axes.push(super::lift::axis("cells", cells));
    let red = Kernel {
        name: format!("{}_reduce", k.name),
        axes,
        consts: k.consts.clone(),
        buffers,
        grid: Grid::new("cells", block, (block / 32) as u32, 32),
        body,
        align: 0,
        regions: Vec::new(),
        hints: None,
        functions: Vec::new(),
    };
    Ok(Lowered { main: k, reduce: Some(red) })
}

fn k_reads_in(s: &Stage, buf: &str) -> bool {
    let mut hit = false;
    Stage::walk(std::slice::from_ref(s), &mut |st| {
        hit |= match st {
            Stage::Load { src, .. } => src.buf == buf,
            Stage::Store { dst, .. } => dst.buf == buf,
            _ => false,
        }
    });
    hit
}

pub fn reduce_of(k: &Kernel) -> Option<ReduceOp> {
    let mut op = None;
    Stage::walk(&k.body, &mut |s| {
        if let Stage::Reduce { op: o, .. } = s {
            op = Some(*o);
        }
    });
    op
}
