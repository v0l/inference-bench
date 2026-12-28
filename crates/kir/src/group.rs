use crate::expr::{Const, Expr};
use crate::layout::Dialect;
use crate::{Access, Kernel, Language, Param, Role, Scalar, Target};

#[derive(Clone, Debug, PartialEq)]
pub enum GroupStage {
    Load { dst: String, src: String, row: u32, group: u32, offset: u32, index: Option<String>, shift: Option<String>, by_row: bool, step: u32, limit: Option<u32> },
    Pick { dst: String, src: String, row: u32, group: u32, offset: u32 },
    Value { dst: String, expr: Expr },
    Sum { dst: String, expr: Expr },
    Max { dst: String, expr: Expr },
    Scalar { dst: String, expr: Expr },
    Store { dst: String, value: Expr, row: u32, group: u32, offset: u32, step: u32 },
    Planes { value: Expr, row: u32, group: u32, offset: u32, step: u32 },
    Put { dst: String, value: Expr, row: u32, group: u32, offset: u32 },
    PlanesLoad { dst: String, hi: String, lo: String, row: u32, group: u32, offset: u32, step: u32 },
    Conv { dst: String, src: String, weight: String, state: String, slot: String, taps: u32, channels: u32, row: u32, group: u32, offset: u32, act: Expr },
    E4m3 { dst: String, first: Expr, second: Expr, row: u32, group: u32, offset: u32, step: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Frame<'a> {
    flat: bool,
    header: bool,
    group_sum: Option<u32>,
    through: &'a [String],
    reps: u32,
}

impl Frame<'_> {
    fn plain(flat: bool) -> Frame<'static> {
        Frame { flat, header: flat, group_sum: None, through: &[], reps: 0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupScale {
    E4m3,
    F16,
    Q6k,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GroupMap {
    pub width: u32,
    pub consts: Vec<Const>,
    pub stages: Vec<GroupStage>,
    pub scales: Vec<(String, f32)>,
    pub scale_params: Vec<String>,
    pub group_scales: Vec<(String, String, u32)>,
    pub scale_kind: Vec<(String, GroupScale)>,
}

const RESERVED: [&str; 8] = ["i", "row", "grp", "scratch", "WIDTH", "width", "hi", "lo"];

const PLANES: [&str; 2] = ["out_hi", "out_lo"];

fn paired_second(stages: &[GroupStage], k: usize) -> bool {
    match (k.checked_sub(1).and_then(|j| stages.get(j)), stages.get(k)) {
        (Some(GroupStage::Planes { row, group, offset, step: 2, .. }), Some(GroupStage::Planes { row: r, group: g, offset: o, step: 2, .. })) => {
            row.is_multiple_of(2) && group.is_multiple_of(2) && row == r && group == g && offset.is_multiple_of(2) && *o == offset + 1 && !paired_second(stages, k - 1)
        }
        _ => false,
    }
}

fn stepped(row: u32, group: u32, offset: u32, step: u32) -> String {
    let mut terms = Vec::new();
    if row != 0 {
        terms.push(format!("(size_t)row * {row}"));
    }
    if group != 0 {
        terms.push(format!("(size_t)grp * {group}"));
    }
    if offset != 0 {
        terms.push(offset.to_string());
    }
    terms.push(if step == 1 { "i".into() } else { format!("(size_t)i * {step}") });
    terms.join(" + ")
}

fn fixed(row: u32, group: u32, offset: u32) -> String {
    let mut terms = vec![format!("(size_t)row * {row}"), format!("(size_t)grp * {group}")];
    if offset != 0 {
        terms.push(offset.to_string());
    }
    terms.join(" + ")
}

impl GroupMap {
    pub fn has_sum(&self) -> bool {
        self.stages.iter().any(|s| matches!(s, GroupStage::Sum { .. } | GroupStage::Max { .. }))
    }

    pub fn has_max(&self) -> bool {
        self.stages.iter().any(|s| matches!(s, GroupStage::Max { .. }))
    }

    fn has_reduce(&self, max: bool) -> bool {
        self.stages.iter().any(|s| if max { matches!(s, GroupStage::Max { .. }) } else { matches!(s, GroupStage::Sum { .. }) })
    }

    fn stored(&self, p: &Param) -> bool {
        self.scales.iter().any(|(n, _)| n == p.name)
    }

    fn element(&self, p: &Param, at: &str) -> String {
        let scale = self.scales.iter().find(|(n, _)| n == p.name).map_or(1.0, |(_, s)| *s);
        if self.scale_kind.iter().any(|(n, k)| n == p.name && *k == crate::group::GroupScale::Q6k) {
            return format!("kir_q6k({}, {at})", p.name);
        }
        if let Some((_, s, g)) = self.group_scales.iter().find(|(n, _, _)| n == p.name) {
            return match self.scale_kind.iter().find(|(n, _)| n == p.name) {
                Some((_, crate::group::GroupScale::F16)) => format!("(kir_f16({s}[({at}) / {g}]) * {})", self.element_value(p, at)),
                _ => format!("(kir_e4m3({}[{at}]) * kir_e8m0({s}[({at}) / {g}]))", p.name),
            };
        }
        match p.ty {
            Scalar::Bf16 => format!("__uint_as_float(((unsigned){}[{at}]) << 16)", p.name),
            Scalar::F16 => format!("kir_f16({}[{at}])", p.name),
            Scalar::U8 if scale == 1.0 => format!("kir_e4m3({}[{at}])", p.name),
            Scalar::U8 => format!("(kir_e4m3({}[{at}]) * {}f)", p.name, crate::lit(scale)),
            _ => format!("{}[{at}]", p.name),
        }
    }

    fn element_value(&self, p: &Param, at: &str) -> String {
        match p.ty {
            Scalar::U8 => format!("((({}[{at}]) & 0xfu) - 8.0f)", p.name),
            _ => format!("{}[{at}]", p.name),
        }
    }

    pub fn check(&self, t: &Target, threads: u32, params: &[Param]) -> Result<(), String> {
        if t.language != Language::Cuda {
            return Err("a group_map body has only a CUDA lowering".into());
        }
        if self.width == 0 {
            return Err("group_map needs a positive width".into());
        }
        for (i, p) in params.iter().enumerate() {
            let index = self.stages.iter().any(|s| matches!(s, GroupStage::Load { index: Some(n), .. } if n == p.name));
            let shift = self.stages.iter().any(|s| matches!(s, GroupStage::Load { shift: Some(n), .. } if n == p.name) || matches!(s, GroupStage::Conv { slot, .. } if slot == p.name));
            let plane = PLANES.contains(&p.name);
            let paired = self.stages.iter().any(|s| matches!(s, GroupStage::PlanesLoad { hi, lo, .. } if hi == p.name || lo == p.name));
            let bytes = self.stages.iter().any(|s| matches!(s, GroupStage::E4m3 { dst, .. } if dst == p.name));
            let ty_ok = if paired {
                p.ty == Scalar::Bf16 && p.role == Role::Activation && p.access == Access::Read
            } else if bytes {
                p.ty == Scalar::U8 && p.role == Role::Activation && p.access == Access::Write
            } else if index {
                p.ty == Scalar::I32 && p.role == Role::Activation && p.access == Access::Read
            } else if plane {
                p.ty == Scalar::Bf16 && p.role == Role::Activation && p.access == Access::Write
            } else if shift {
                p.ty == Scalar::I32 && p.role == Role::Value
            } else if self.scale_params.iter().any(|n| n == p.name) {
                p.ty == Scalar::U8 && p.role == Role::Weight && p.access == Access::Read
            } else if self.stored(p) {
                matches!(p.ty, Scalar::F32 | Scalar::Bf16 | Scalar::U8 | Scalar::F16) && p.role == Role::Weight
            } else if p.ty == Scalar::F16 {
                p.role == Role::Activation && p.access == Access::Read
            } else {
                p.ty == Scalar::F32
            };
            if params[..i].iter().any(|q| q.name == p.name) || RESERVED.contains(&p.name) || !ty_ok {
                return Err(format!("group_map param {:?} is not usable", p.name));
            }
        }
        let planes = self.stages.iter().any(|s| matches!(s, GroupStage::Planes { .. }));
        if planes != PLANES.iter().all(|n| params.iter().any(|p| p.name == *n)) || PLANES.iter().filter(|n| params.iter().any(|p| p.name == **n)).count() == 1 {
            return Err("group_map stores to planes through a planes stage with both out_hi and out_lo params".into());
        }
        if !self.stages.iter().any(|s| matches!(s, GroupStage::Store { .. } | GroupStage::Planes { .. } | GroupStage::Put { .. } | GroupStage::E4m3 { .. })) {
            return Err("group_map has no store".into());
        }
        self.body(params, threads)?;
        Ok(())
    }

    fn body(&self, params: &[Param], threads: u32) -> Result<String, String> {
        self.framed(params, Frame::plain(threads >= self.width))
    }

    fn framed(&self, params: &[Param], frame: Frame) -> Result<String, String> {
        let flat = frame.flat;
        let mut elements: Vec<(String, Expr)> = Vec::new();
        let mut scalars: Vec<String> = Vec::new();
        let mut defined: Vec<String> = Vec::new();
        let mut out = String::new();
        if frame.header {
            out.push_str("    const int i = threadIdx.x;\n    const bool live = i < WIDTH;\n");
        }
        let sum_of = |text: String| match frame.group_sum {
            Some(w) => format!("kir_group_sum({text}, scratch, {w})"),
            None => format!("kir_block_sum({text}, scratch)"),
        };
        let through = |p: &Param| frame.through.iter().any(|t| t == p.name);
        let value_param = |n: &str| params.iter().find(|p| p.name == n && p.role == Role::Value).map(|p| Expr::Raw(p.name.to_string()));
        let ok = |n: &str, defined: &[String]| {
            !n.is_empty()
                && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                && !n.starts_with(|c: char| c.is_ascii_digit())
                && !RESERVED.contains(&n)
                && !n.starts_with("ss_")
                && !params.iter().any(|p| p.name == n)
                && !self.consts.iter().any(|c| c.name == n)
                && !defined.iter().any(|d| d == n)
        };
        let readable = |src: &str| matches!(params.iter().find(|p| p.name == src), Some(p) if p.role != Role::Value && p.access == Access::Read && p.ty == Scalar::F32);
        let loop_head = if frame.reps > 0 {
            format!("#pragma unroll\n    for (int r = 0, i = threadIdx.x; r < {}; r++, i += blockDim.x)", frame.reps)
        } else {
            "    for (int i = threadIdx.x; i < WIDTH; i += blockDim.x)".to_string()
        };
        let cached = |dst: &str, text: &str| format!("    float {dst}[{}];\n{loop_head} {dst}[r] = {text};\n", frame.reps);
        for (k, s) in self.stages.iter().enumerate() {
            if flat && paired_second(&self.stages, k) {
                continue;
            }
            let element = |e: &Expr, elements: &[(String, Expr)], scalars: &[String]| -> Result<String, String> {
                let env = |n: &str| elements.iter().find(|(k, _)| k == n).map(|(_, x)| x.clone()).or_else(|| scalars.iter().find(|k| *k == n).map(|k| Expr::Raw(k.clone()))).or_else(|| value_param(n));
                e.clone().bind(&self.consts).subst(&env)?.lower(Dialect::Cuda, &[])
            };
            match s {
                GroupStage::Load { dst, src, row, group, offset, index, shift, by_row, step, limit } => {
                    if !ok(dst, &defined) {
                        return Err(format!("group_map name {dst:?} is not usable or is defined twice"));
                    }
                    let source = match params.iter().find(|p| p.name == src) {
                        Some(p)
                            if p.role != Role::Value && (p.access == Access::Read || through(p)) && (p.ty == Scalar::F32 || self.stored(p) || (p.ty == Scalar::F16 && p.role == Role::Activation)) =>
                        {
                            p
                        }
                        _ => return Err(format!("group_map load from {src:?}, which is not a read f32 or stored weight param")),
                    };
                    if *step == 0 || (*step != 1 && index.is_some()) || (limit.is_some() && index.is_none()) {
                        return Err(format!("group_map load {dst:?}: a step is positive and only on plain loads, a limit only on gathers"));
                    }
                    let at = match index {
                        None => match shift {
                            None => stepped(*row, *group, *offset, *step),
                            Some(s) => {
                                if !params.iter().any(|p| p.name == s && p.role == Role::Value) {
                                    return Err(format!("group_map shift {s:?} is not a value param"));
                                }
                                format!("{} + (size_t){s} * WIDTH", stepped(*row, *group, *offset, *step))
                            }
                        },
                        Some(ix) => {
                            if !params.iter().any(|p| p.name == ix) {
                                return Err(format!("group_map gather index {ix:?} is not a param"));
                            }
                            let at = if *by_row { format!("{ix}[row]") } else { format!("{ix}[(size_t)row * {row} + grp]") };
                            let at = match limit {
                                Some(l) => format!("({at} < {l} ? {at} : 0)"),
                                None => at,
                            };
                            if *by_row { format!("(size_t){at} * {row} + (size_t)grp * {group} + {offset} + i") } else { format!("(size_t){at} * {group} + {offset} + i") }
                        }
                    };
                    let text = self.element(source, &at);
                    if flat {
                        out.push_str(&format!("    const float {dst} = live ? {text} : 0.0f;\n"));
                        elements.push((dst.clone(), Expr::Raw(dst.clone())));
                    } else if frame.reps > 0 {
                        out.push_str(&cached(dst, &text));
                        elements.push((dst.clone(), Expr::Raw(format!("{dst}[r]"))));
                    } else {
                        elements.push((dst.clone(), Expr::Raw(text)));
                    }
                    defined.push(dst.clone());
                }
                GroupStage::Pick { dst, src, row, group, offset } => {
                    if !ok(dst, &defined) {
                        return Err(format!("group_map name {dst:?} is not usable or is defined twice"));
                    }
                    if !readable(src) {
                        return Err(format!("group_map pick from {src:?}, which is not a read f32 buffer param"));
                    }
                    out.push_str(&format!("    const float {dst} = {src}[{}];\n", fixed(*row, *group, *offset)));
                    scalars.push(dst.clone());
                    defined.push(dst.clone());
                }
                GroupStage::Value { dst, expr } => {
                    if !ok(dst, &defined) {
                        return Err(format!("group_map name {dst:?} is not usable or is defined twice"));
                    }
                    let text = element(expr, &elements, &scalars)?;
                    elements.push((dst.clone(), Expr::Raw(format!("({text})"))));
                    defined.push(dst.clone());
                }
                GroupStage::Sum { dst, expr } if flat => {
                    if !ok(dst, &defined) {
                        return Err(format!("group_map name {dst:?} is not usable or is defined twice"));
                    }
                    let text = element(expr, &elements, &scalars)?;
                    out.push_str(&format!("    const float {dst} = {};\n", sum_of(format!("live ? {text} : 0.0f"))));
                    scalars.push(dst.clone());
                    defined.push(dst.clone());
                }
                GroupStage::Max { .. } if frame.group_sum.is_some() => return Err("group_map max over a group inside a joined block has no lowering".into()),
                GroupStage::Sum { .. } if frame.group_sum.is_some() => return Err("group_map sum over a group needs one element per thread".into()),
                GroupStage::Max { dst, expr } if flat => {
                    if !ok(dst, &defined) {
                        return Err(format!("group_map name {dst:?} is not usable or is defined twice"));
                    }
                    let text = element(expr, &elements, &scalars)?;
                    out.push_str(&format!("    const float {dst} = kir_block_max(live ? {text} : -3.0e38f, scratch);\n"));
                    scalars.push(dst.clone());
                    defined.push(dst.clone());
                }
                GroupStage::Sum { dst, expr } => {
                    if !ok(dst, &defined) {
                        return Err(format!("group_map name {dst:?} is not usable or is defined twice"));
                    }
                    let text = element(expr, &elements, &scalars)?;
                    out.push_str(&format!("    float ss_{dst} = 0.0f;\n{loop_head} ss_{dst} += {text};\n    const float {dst} = kir_block_sum(ss_{dst}, scratch);\n"));
                    scalars.push(dst.clone());
                    defined.push(dst.clone());
                }
                GroupStage::Max { dst, expr } => {
                    if !ok(dst, &defined) {
                        return Err(format!("group_map name {dst:?} is not usable or is defined twice"));
                    }
                    let text = element(expr, &elements, &scalars)?;
                    out.push_str(&format!("    float mx_{dst} = -3.0e38f;\n{loop_head} mx_{dst} = fmaxf(mx_{dst}, {text});\n    const float {dst} = kir_block_max(mx_{dst}, scratch);\n"));
                    scalars.push(dst.clone());
                    defined.push(dst.clone());
                }
                GroupStage::Scalar { dst, expr } => {
                    if !ok(dst, &defined) {
                        return Err(format!("group_map name {dst:?} is not usable or is defined twice"));
                    }
                    let text = element(expr, &[], &scalars).map_err(|e| format!("group_map scalar {dst:?}: {e}"))?;
                    out.push_str(&format!("    const float {dst} = {text};\n"));
                    scalars.push(dst.clone());
                    defined.push(dst.clone());
                }
                GroupStage::Put { dst, value, row, group, offset } => {
                    match params.iter().find(|p| p.name == dst) {
                        Some(p) if p.role == Role::Activation && p.access == Access::Write && p.ty == Scalar::F32 => {}
                        _ => return Err(format!("group_map put to {dst:?}, which is not a written f32 activation param")),
                    }
                    let text = element(value, &[], &scalars).map_err(|e| format!("group_map put {dst:?}: {e}"))?;
                    out.push_str(&format!("    if (threadIdx.x == 0) {dst}[{}] = {text};\n", fixed(*row, *group, *offset)));
                }
                GroupStage::Store { dst, value, row, group, offset, step } => {
                    match params.iter().find(|p| p.name == dst) {
                        Some(p) if p.role == Role::Activation && p.access == Access::Write => {}
                        _ => return Err(format!("group_map store to {dst:?}, which is not a written activation param")),
                    }
                    let text = element(value, &elements, &scalars)?;
                    let at = stepped(*row, *group, *offset, *step);
                    if flat {
                        out.push_str(&format!("    if (live) {dst}[{at}] = {text};\n"));
                    } else {
                        out.push_str(&format!("{loop_head} {dst}[{at}] = {text};\n"));
                    }
                }
                GroupStage::Planes { value, row, group, offset, step } => {
                    let text = element(value, &elements, &scalars)?;
                    let at = stepped(*row, *group, *offset, *step);
                    if flat && let Some(GroupStage::Planes { value: next, .. }) = self.stages.get(k + 1).filter(|_| paired_second(&self.stages, k + 1)) {
                        let second = element(next, &elements, &scalars)?;
                        out.push_str(&format!("    if (live) split_store2(out_hi, out_lo, {at}, {text}, {second});\n"));
                        continue;
                    }
                    let split = format!("{{\n        unsigned hi, lo;\n        split_hi_lo({text}, hi, lo);\n        out_hi[{at}] = (bf16_t)hi;\n        out_lo[{at}] = (bf16_t)lo;\n    }}\n");
                    if flat {
                        out.push_str(&format!("    if (live) {split}"));
                    } else {
                        out.push_str(&format!("{loop_head} {split}"));
                    }
                }
                GroupStage::PlanesLoad { dst, hi, lo, row, group, offset, step } => {
                    if !ok(dst, &defined) {
                        return Err(format!("group_map name {dst:?} is not usable or is defined twice"));
                    }
                    for n in [hi, lo] {
                        match params.iter().find(|p| p.name == n) {
                            Some(p) if p.ty == Scalar::Bf16 && p.role == Role::Activation && (p.access == Access::Read || through(p)) => {}
                            _ => return Err(format!("group_map planes load from {n:?}, which is not a read bf16 activation param")),
                        }
                    }
                    let at = stepped(*row, *group, *offset, *step);
                    let text = format!("(__uint_as_float(((unsigned){hi}[{at}]) << 16) + __uint_as_float(((unsigned){lo}[{at}]) << 16))");
                    if flat {
                        out.push_str(&format!("    const float {dst} = live ? {text} : 0.0f;\n"));
                        elements.push((dst.clone(), Expr::Raw(dst.clone())));
                    } else if frame.reps > 0 {
                        out.push_str(&cached(dst, &text));
                        elements.push((dst.clone(), Expr::Raw(format!("{dst}[r]"))));
                    } else {
                        elements.push((dst.clone(), Expr::Raw(text)));
                    }
                    defined.push(dst.clone());
                }
                GroupStage::Conv { dst, src, weight, state, slot, taps, channels, row, group, offset, act } => {
                    if !ok(dst, &defined) {
                        return Err(format!("group_map name {dst:?} is not usable or is defined twice"));
                    }
                    if !flat || *taps < 2 || *channels == 0 {
                        return Err(format!("group_map conv {dst:?} needs one element per thread, two or more taps and a channel count"));
                    }
                    for n in [src, weight, state] {
                        if !readable(n) {
                            return Err(format!("group_map conv {dst:?} reads {n:?}, which is not a read f32 buffer param"));
                        }
                    }
                    if !params.iter().any(|p| p.name == slot && p.role == Role::Value && p.ty == Scalar::I32) {
                        return Err(format!("group_map conv slot {slot:?} is not an i32 value param"));
                    }
                    let col = stepped(0, *group, 0, 1);
                    let keep = taps - 1;
                    let (j, t, acc) = (format!("{dst}_j"), format!("{dst}_t"), format!("{dst}_acc"));
                    let off = if *offset == 0 { String::new() } else { format!(" + {offset}") };
                    out.push_str(&format!(
                        "    float {acc} = 0.0f;\n    if (live) {{\n#pragma unroll\n        for (int {j} = 0; {j} < {taps}; {j}++) {{\n            const int {t} = row - {keep} + {j};\n            {acc} += {weight}[(size_t)({col}) * {taps} + {j}] * ({t} >= 0 ? {src}[(size_t){t} * {row}{off} + {col}] : {state}[((size_t){slot} * {channels} + {col}) * {keep} + {keep} + {t}]);\n        }}\n    }}\n"
                    ));
                    let x = Expr::Raw(acc.clone());
                    let text = act.clone().bind(&self.consts).subst(&|n| if n == "x" { Some(x.clone()) } else { value_param(n) })?.lower(Dialect::Cuda, &[])?;
                    out.push_str(&format!("    const float {dst} = live ? {text} : 0.0f;\n"));
                    elements.push((dst.clone(), Expr::Raw(dst.clone())));
                    defined.push(dst.clone());
                }
                GroupStage::E4m3 { dst, first, second, row, group, offset, step } => {
                    match params.iter().find(|p| p.name == dst) {
                        Some(p) if p.ty == Scalar::U8 && p.role == Role::Activation && p.access == Access::Write => {}
                        _ => return Err(format!("group_map e4m3 store to {dst:?}, which is not a written u8 activation param")),
                    }
                    let (a, b) = (element(first, &elements, &scalars)?, element(second, &elements, &scalars)?);
                    let at = stepped(*row, *group, *offset, *step);
                    let store = format!("*(unsigned short*)({dst} + {at}) = (unsigned short)f32x2_to_e4m3x2({a}, {b});\n");
                    if flat {
                        out.push_str(&format!("    if (live) {store}"));
                    } else {
                        out.push_str(&format!("{loop_head} {store}"));
                    }
                }
            }
        }
        Ok(out)
    }

    fn writes(&self, name: &str) -> Vec<(u32, u32, u32, u32)> {
        self.stages
            .iter()
            .filter_map(|s| match s {
                GroupStage::Store { dst, row, group, offset, step, .. } if dst == name => Some((*row, *group, *offset, *step)),
                GroupStage::Planes { row, group, offset, step, .. } if PLANES.contains(&name) => Some((*row, *group, *offset, *step)),
                _ => None,
            })
            .collect()
    }

    fn reads_of(&self, name: &str) -> Vec<(usize, u32, u32, u32, u32)> {
        self.stages
            .iter()
            .enumerate()
            .filter_map(|(k, s)| match s {
                GroupStage::Load { src, row, group, offset, step, index: None, shift: None, .. } if src == name => Some((k, *row, *group, *offset, *step)),
                GroupStage::PlanesLoad { hi, lo, row, group, offset, step, .. } if hi == name || lo == name => Some((k, *row, *group, *offset, *step)),
                _ => None,
            })
            .collect()
    }

    fn renamed(&self, through: &[(String, String)]) -> GroupMap {
        let to = |n: &String| through.iter().find(|(c, _)| c == n).map_or_else(|| n.clone(), |(_, p)| p.clone());
        let stages = self
            .stages
            .iter()
            .map(|s| match s.clone() {
                GroupStage::Load { dst, src, row, group, offset, index, shift, by_row, step, limit } => GroupStage::Load { dst, src: to(&src), row, group, offset, index, shift, by_row, step, limit },
                GroupStage::PlanesLoad { dst, hi, lo, row, group, offset, step } => GroupStage::PlanesLoad { dst, hi: to(&hi), lo: to(&lo), row, group, offset, step },
                s => s,
            })
            .collect();
        GroupMap { stages, ..self.clone() }
    }
}

fn expr_names(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Name(n) => out.push(n.clone()),
        Expr::Neg(a) => expr_names(a, out),
        Expr::Bin(_, a, b) => {
            expr_names(a, out);
            expr_names(b, out);
        }
        Expr::Call(_, args) => args.iter().for_each(|a| expr_names(a, out)),
        _ => {}
    }
}

fn stage_names(s: &GroupStage) -> (Option<&str>, Vec<String>) {
    let mut uses = Vec::new();
    let dst = match s {
        GroupStage::Load { dst, .. } | GroupStage::Pick { dst, .. } | GroupStage::PlanesLoad { dst, .. } => Some(dst.as_str()),
        GroupStage::Value { dst, expr } | GroupStage::Sum { dst, expr } | GroupStage::Max { dst, expr } | GroupStage::Scalar { dst, expr } => {
            expr_names(expr, &mut uses);
            Some(dst.as_str())
        }
        GroupStage::Conv { dst, act, .. } => {
            expr_names(act, &mut uses);
            uses.retain(|n| n != "x");
            Some(dst.as_str())
        }
        GroupStage::Store { value, .. } | GroupStage::Planes { value, .. } | GroupStage::Put { value, .. } => {
            expr_names(value, &mut uses);
            None
        }
        GroupStage::E4m3 { first, second, .. } => {
            expr_names(first, &mut uses);
            expr_names(second, &mut uses);
            None
        }
    };
    (dst, uses)
}

fn indent(text: &str) -> String {
    text.lines().map(|l| if l.is_empty() || l.starts_with('#') { format!("{l}\n") } else { format!("    {l}\n") }).collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Chain {
    pub map: GroupMap,
    pub first: u32,
    pub blocks: u32,
    pub per: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum JoinShape {
    Rows { passes: u32, per_pass: u32, consumer: GroupMap },
    Groups { chains: Vec<Chain> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct GroupJoin {
    pub producer: GroupMap,
    pub producer_params: usize,
    pub through: Vec<String>,
    pub shape: JoinShape,
}

fn group_map_of(k: &Kernel) -> Result<&GroupMap, String> {
    match &k.body {
        crate::Body::Seq(crate::recur::SeqBody::GroupMap(g)) => Ok(g),
        _ => Err(format!("pass join: {} is not a group_map kernel", k.name)),
    }
}

fn joined_params(producer: &Kernel, consumer: &Kernel, through: &[(String, String)]) -> Result<Vec<Param>, String> {
    let mut params = producer.params.clone();
    for p in consumer.params.iter().filter(|p| !through.iter().any(|(c, _)| c == p.name)) {
        if params.iter().any(|q| q.name == p.name) {
            return Err(format!("pass join: {} and {} both name a param {:?}", producer.name, consumer.name, p.name));
        }
        params.push(p.clone());
    }
    Ok(params)
}

fn owned(through: &[(&str, &str)]) -> Vec<(String, String)> {
    through.iter().map(|(c, p)| (c.to_string(), p.to_string())).collect()
}

fn flat_producer(p: &Kernel) -> Result<&GroupMap, String> {
    let pm = group_map_of(p)?;
    if p.threads != pm.width || !pm.width.is_multiple_of(32) {
        return Err(format!("pass join: {} does not run one element per thread in whole warps", p.name));
    }
    Ok(pm)
}

pub fn join_rows(t: &Target, name: &'static str, producer: &Kernel, consumer: &Kernel, through: &[(&str, &str)], groups: u32) -> Result<Kernel, String> {
    let pm = flat_producer(producer)?;
    let cm = group_map_of(consumer)?;
    let through = owned(through);
    if cm.has_reduce(false) {
        return Err(format!("pass join: {} sums over the row; a whole row block would add in another order", consumer.name));
    }
    let row_elems = groups * pm.width;
    if cm.width != row_elems {
        return Err(format!("pass join: {} spans {} elements, the {groups} groups of {} write {row_elems}", consumer.name, cm.width, producer.name));
    }
    for (c, p) in &through {
        let writes = pm.writes(p);
        let reads = cm.reads_of(c);
        if writes.is_empty() || reads.is_empty() {
            return Err(format!("pass join: {} writes no {p} that {} reads as {c}", producer.name, consumer.name));
        }
        for (_, row, group, offset, step) in reads {
            let matched = group == 0 && writes.iter().any(|&(r, g, o, s)| r == row && o == offset && s == step && g == pm.width * step);
            if !matched {
                return Err(format!("pass join: {} reads {c} at row {row} offset {offset} step {step}, which no thread of {} wrote at the same element", consumer.name, producer.name));
            }
        }
    }
    let mut threads = pm.width;
    while threads * 2 <= t.max_threads && row_elems.is_multiple_of(threads * 2) {
        threads *= 2;
    }
    if !row_elems.is_multiple_of(threads) {
        return Err(format!("pass join: no power of two block of whole {} groups tiles a row of {row_elems}", producer.name));
    }
    let shape = JoinShape::Rows { passes: row_elems / threads, per_pass: threads / pm.width, consumer: cm.renamed(&through) };
    let params = joined_params(producer, consumer, &through)?;
    let body = GroupJoin { producer: pm.clone(), producer_params: producer.params.len(), through: through.into_iter().map(|(_, p)| p).collect(), shape };
    Kernel::seq(t, name, threads, params, crate::recur::SeqBody::GroupJoin(Box::new(body)))
}

pub fn join_groups(t: &Target, name: &'static str, producer: &Kernel, consumer: &Kernel, through: &[(&str, &str)], groups: u32) -> Result<Kernel, String> {
    let pm = flat_producer(producer)?;
    let cm = group_map_of(consumer)?;
    let through = owned(through);
    if consumer.threads != cm.width || !cm.width.is_multiple_of(32) || !pm.width.is_multiple_of(cm.width) {
        return Err(format!("pass join: {} groups of {} do not tile the {} wide blocks of {}", consumer.name, cm.width, pm.width, producer.name));
    }
    let per = pm.width / cm.width;
    if !groups.is_multiple_of(per) || cm.has_reduce(true) {
        return Err(format!("pass join: {} has {groups} groups or a max, which blocks of {per} groups cannot hold", consumer.name));
    }
    let mut seeds: Vec<(usize, u32)> = Vec::new();
    for (c, p) in &through {
        let writes = pm.writes(p);
        let [(row, group, offset, 1)] = writes[..] else { return Err(format!("pass join: {} writes {p} more than once or strided", producer.name)) };
        if group != pm.width {
            return Err(format!("pass join: {} writes {p} in groups of {group}, its blocks hold {}", producer.name, pm.width));
        }
        for (k, r, g, o, s) in cm.reads_of(c) {
            if r != row || g != cm.width || s != 1 || o < offset || !(o - offset).is_multiple_of(pm.width) {
                return Err(format!("pass join: {} reads {c} at row {r} group {g} offset {o}, which does not line up with the blocks of {}", consumer.name, producer.name));
            }
            seeds.push((k, (o - offset) / pm.width));
        }
    }
    let mut owner: Vec<Option<usize>> = vec![None; cm.stages.len()];
    let mut names: Vec<(String, usize)> = Vec::new();
    for (k, s) in cm.stages.iter().enumerate() {
        let (dst, uses) = stage_names(s);
        let mut from: Vec<usize> = seeds.iter().position(|(at, _)| *at == k).into_iter().collect();
        from.extend(uses.iter().filter_map(|n| names.iter().find(|(m, _)| m == n).map(|(_, c)| *c)));
        from.sort_unstable();
        from.dedup();
        match from[..] {
            [c] => owner[k] = Some(c),
            [] => return Err(format!("pass join: stage {k} of {} reads no value of {}", consumer.name, producer.name)),
            _ => return Err(format!("pass join: stage {k} of {} mixes values from different blocks of {}", consumer.name, producer.name)),
        }
        if let (Some(d), Some(c)) = (dst, owner[k]) {
            names.push((d.to_string(), c));
        }
    }
    let renamed = cm.renamed(&through);
    let chains = seeds
        .iter()
        .enumerate()
        .map(|(c, (_, first))| {
            let stages = renamed.stages.iter().zip(&owner).filter(|(_, o)| **o == Some(c)).map(|(s, _)| s.clone()).collect();
            Chain { map: GroupMap { stages, ..renamed.clone() }, first: *first, blocks: groups / per, per }
        })
        .collect();
    let params = joined_params(producer, consumer, &through)?;
    let body = GroupJoin { producer: pm.clone(), producer_params: producer.params.len(), through: through.into_iter().map(|(_, p)| p).collect(), shape: JoinShape::Groups { chains } };
    Kernel::seq(t, name, pm.width, params, crate::recur::SeqBody::GroupJoin(Box::new(body)))
}

impl GroupJoin {
    pub fn has_max(&self) -> bool {
        self.producer.has_max() || matches!(&self.shape, JoinShape::Rows { consumer, .. } if consumer.has_max())
    }

    pub fn check(&self, t: &Target, threads: u32, params: &[Param]) -> Result<(), String> {
        let own = &params[..self.producer_params.min(params.len())];
        self.producer.check(t, self.producer.width, own)?;
        self.text(params, threads).map(|_| ())
    }

    fn text(&self, params: &[Param], threads: u32) -> Result<String, String> {
        let p = &self.producer;
        let mut out = String::from("    __shared__ float scratch[32];\n    const int row = blockIdx.y;\n");
        match &self.shape {
            JoinShape::Rows { passes, per_pass, consumer } => {
                let body = p.framed(params, Frame { flat: true, header: false, group_sum: Some(p.width), through: &[], reps: 0 })?;
                out.push_str(&format!("#pragma unroll\n    for (int pass = 0; pass < {passes}; pass++) {{\n        constexpr int WIDTH = {};\n        const int grp = pass * {per_pass} + (int)threadIdx.x / WIDTH;\n        const int i = (int)threadIdx.x % WIDTH;\n        const bool live = true;\n{}    }}\n    __syncthreads();\n", p.width, indent(&body)));
                let flat = threads >= consumer.width;
                let reps = if !flat && consumer.width.is_multiple_of(threads) && consumer.width / threads <= 8 { consumer.width / threads } else { 0 };
                let body = consumer.framed(params, Frame { flat, header: flat, group_sum: None, through: &self.through, reps })?;
                out.push_str(&format!("    {{\n        constexpr int WIDTH = {};\n        const int grp = 0;\n{}    }}\n", consumer.width, indent(&body)));
            }
            JoinShape::Groups { chains } => {
                let body = p.framed(params, Frame::plain(true))?;
                out.push_str(&format!("    {{\n        constexpr int WIDTH = {};\n        const int grp = blockIdx.x;\n{}    }}\n    __syncthreads();\n", p.width, indent(&body)));
                for c in chains {
                    let body = c.map.framed(params, Frame { flat: true, header: false, group_sum: Some(c.map.width), through: &self.through, reps: 0 })?;
                    out.push_str(&format!(
                        "    if (blockIdx.x >= {} && blockIdx.x < {}) {{\n        constexpr int WIDTH = {};\n        const int grp = ((int)blockIdx.x - {}) * {} + (int)threadIdx.x / WIDTH;\n        const int i = (int)threadIdx.x % WIDTH;\n        const bool live = true;\n{}    }}\n",
                        c.first,
                        c.first + c.blocks,
                        c.map.width,
                        c.first,
                        c.per,
                        indent(&body)
                    ));
                }
            }
        }
        Ok(out)
    }

    pub fn emit(&self, k: &Kernel, head: &str) -> Result<String, String> {
        Ok(format!("{head}{}}}\n\n", self.text(&k.params, k.threads)?))
    }
}

impl GroupMap {
    pub fn emit(&self, k: &Kernel, head: &str) -> Result<String, String> {
        let scratch = if self.has_sum() { "    __shared__ float scratch[32];\n" } else { "" };
        Ok(format!("{head}    constexpr int WIDTH = {};\n{scratch}    const int grp = blockIdx.x;\n    const int row = blockIdx.y;\n{}}}\n\n", self.width, self.body(&k.params, k.threads)?))
    }

    pub fn eval(&self, params: &[Param], grid: (usize, usize), bufs: &mut [&mut [f32]]) -> Result<(), String> {
        if params.len() != bufs.len() {
            return Err(format!("group_map eval takes one buffer per param, {} for {}", bufs.len(), params.len()));
        }
        if self.stages.iter().any(|s| {
            matches!(
                s,
                GroupStage::Load { index: Some(_), .. }
                    | GroupStage::Load { shift: Some(_), .. }
                    | GroupStage::Planes { .. }
                    | GroupStage::PlanesLoad { .. }
                    | GroupStage::Conv { .. }
                    | GroupStage::E4m3 { .. }
            )
        }) || !self.scales.is_empty()
        {
            return Err("group_map eval runs plain loads, picks, sums, values, scalars, stores and puts".into());
        }
        let at = |name: &str| params.iter().position(|p| p.name == name).ok_or_else(|| format!("group_map names unknown param {name:?}"));
        let width = self.width as usize;
        let consts = self.consts.clone();
        for row in 0..grid.1 {
            for grp in 0..grid.0 {
                let mut elements: Vec<(String, Vec<f64>)> = Vec::new();
                let mut scalars: Vec<(String, f64)> = Vec::new();
                let element = |e: &Expr, elements: &[(String, Vec<f64>)], scalars: &[(String, f64)], i: usize| -> Result<f64, String> {
                    e.clone()
                        .bind(&consts)
                        .eval(&|n| elements.iter().find(|(k, _)| k == n).map(|(_, v)| v[i]).or_else(|| scalars.iter().find(|(k, _)| k == n).map(|(_, v)| *v)))
                        .ok_or_else(|| format!("group_map expression {e} does not evaluate"))
                };
                for s in &self.stages {
                    match s {
                        GroupStage::Load { dst, src, row: r, group: g, offset: o, step, .. } => {
                            let b = &bufs[at(src)?];
                            let v = (0..width)
                                .map(|i| {
                                    b.get(row * *r as usize + grp * *g as usize + *o as usize + i * *step as usize)
                                        .copied()
                                        .map(f64::from)
                                        .ok_or_else(|| format!("group_map load {dst} reads past {src}"))
                                })
                                .collect::<Result<Vec<_>, _>>()?;
                            elements.push((dst.clone(), v));
                        }
                        GroupStage::Pick { dst, src, row: r, group: g, offset: o } => {
                            let b = &bufs[at(src)?];
                            let v = *b.get(row * *r as usize + grp * *g as usize + *o as usize).ok_or_else(|| format!("group_map pick {dst} reads past {src}"))?;
                            scalars.push((dst.clone(), f64::from(v)));
                        }
                        GroupStage::Value { dst, expr } => {
                            let v = (0..width).map(|i| element(expr, &elements, &scalars, i)).collect::<Result<Vec<_>, _>>()?;
                            elements.push((dst.clone(), v));
                        }
                        GroupStage::Sum { dst, expr } => {
                            let v = (0..width).map(|i| element(expr, &elements, &scalars, i).map(|x| x as f32)).sum::<Result<f32, _>>()?;
                            scalars.push((dst.clone(), f64::from(v)));
                        }
                        GroupStage::Max { dst, expr } => {
                            let v = (0..width).map(|i| element(expr, &elements, &scalars, i)).collect::<Result<Vec<f64>, _>>()?.into_iter().fold(-3.0e38, f64::max);
                            scalars.push((dst.clone(), v));
                        }
                        GroupStage::Scalar { dst, expr } => {
                            let v = element(expr, &[], &scalars, 0)?;
                            scalars.push((dst.clone(), v));
                        }
                        GroupStage::Store { dst, value, row: r, group: g, offset: o, step } => {
                            let v = (0..width).map(|i| element(value, &elements, &scalars, i)).collect::<Result<Vec<_>, _>>()?;
                            let b = &mut bufs[at(dst)?];
                            for (i, x) in v.into_iter().enumerate() {
                                let p = row * *r as usize + grp * *g as usize + *o as usize + i * *step as usize;
                                *b.get_mut(p).ok_or_else(|| format!("group_map store writes past {dst}"))? = x as f32;
                            }
                        }
                        GroupStage::Put { dst, value, row: r, group: g, offset: o } => {
                            let v = element(value, &[], &scalars, 0)?;
                            let p = row * *r as usize + grp * *g as usize + *o as usize;
                            *bufs[at(dst)?].get_mut(p).ok_or_else(|| format!("group_map put writes past {dst}"))? = v as f32;
                        }
                        GroupStage::Planes { .. } | GroupStage::PlanesLoad { .. } | GroupStage::Conv { .. } | GroupStage::E4m3 { .. } => unreachable!("refused above"),
                    }
                }
            }
        }
        Ok(())
    }
}
