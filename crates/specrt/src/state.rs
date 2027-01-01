use crate::spec::Spec;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Per {
    Token,
    Sequence,
    Layer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layers {
    Attention,
    Linear,
    Prelude,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Dtype {
    Bf16,
    F32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rollback {
    Positional,
    Checkpoint,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub name: String,
    pub per: Per,
    pub layers: Layers,
    pub shape: Vec<String>,
    pub dtype: Dtype,
    #[serde(default = "yes")]
    pub snapshot: bool,
    #[serde(default = "yes")]
    pub prefix_share: bool,
    pub rollback: Rollback,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocks: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub only: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fp8: bool,
}

fn yes() -> bool {
    true
}

fn declared(name: &str, per: Per, layers: Layers, shape: &[&str], dtype: Dtype, rollback: Rollback) -> State {
    State {
        name: name.into(),
        per,
        layers,
        shape: shape.iter().map(|s| s.to_string()).collect(),
        dtype,
        snapshot: true,
        prefix_share: true,
        rollback,
        owner: None,
        blocks: Vec::new(),
        only: None,
        fp8: false,
    }
}

pub fn stock() -> Vec<State> {
    vec![
        declared("k", Per::Token, Layers::Attention, &["kv_heads", "head_dim"], Dtype::Bf16, Rollback::Positional),
        declared("v", Per::Token, Layers::Attention, &["kv_heads", "head_dim"], Dtype::Bf16, Rollback::Positional),
        declared("conv", Per::Sequence, Layers::Linear, &["conv_dim", "conv_taps"], Dtype::F32, Rollback::Checkpoint),
        declared("ssm", Per::Sequence, Layers::Linear, &["value_heads", "key_head_dim", "key_head_dim"], Dtype::F32, Rollback::Checkpoint),
    ]
}

pub fn is_stock(states: &[State]) -> bool {
    states == stock().as_slice()
}

pub fn takes_fp8(spec: &Spec) -> bool {
    is_stock(&spec.state) || positional(spec).any(|s| s.fp8)
}

fn symbol(spec: &Spec, name: &str) -> Option<usize> {
    let a = &spec.attention;
    let la = spec.linear_attention.as_ref();
    Some(match name {
        "heads" => a.heads,
        "kv_heads" => a.kv_heads,
        "head_dim" => a.head_dim,
        "q_dim" => spec.q_dim(),
        "kv_dim" => spec.kv_dim(),
        "hidden" => spec.dims.hidden,
        "conv_dim" => la?.conv_dim(),
        "conv_taps" => la?.conv_kernel.checked_sub(1)?,
        "value_heads" => la?.value_heads,
        "key_heads" => la?.key_heads,
        "key_head_dim" => la?.key_head_dim,
        "value_head_dim" => la?.value_head_dim,
        "hc_streams" => spec.gated_residual().map(|g| g.streams).or(spec.hyper.as_ref().map(|h| h.streams))?,
        "hc_width" => spec.gated_residual().map(|g| g.width(spec.dims.hidden)).or(spec.hyper.as_ref().map(|h| h.streams * spec.dims.hidden))?,
        "cross_rows" => spec.cross.as_ref()?.rows,
        other => match other.parse::<usize>() {
            Ok(n) => n,
            Err(_) => {
                if let Some(v) = spec.prelude.as_ref().and_then(|p| p.lists.get(other)).and_then(|rows| rows.first()).filter(|r| r.len() == 1).map(|r| r[0]) {
                    return (v >= 0.0 && v.fract() == 0.0).then_some(v as usize);
                }
                if let Some(v) = spec
                    .mixer
                    .as_ref()
                    .and_then(|m| m.params.get(other))
                    .or_else(|| spec.gated_residual().and_then(|h| h.params.get(other)))
                    .or_else(|| spec.per_layer().and_then(|p| p.params.get(other)))
                    .or_else(|| spec.inputs.as_ref().and_then(|p| p.params.get(other)))
                    .or_else(|| spec.prelude.as_ref().and_then(|p| p.params.get(other)))
                {
                    return (*v >= 0.0 && v.fract() == 0.0).then_some(*v as usize);
                }
                let v = *a.params.get(other)?;
                (v >= 0.0 && v.fract() == 0.0).then_some(v as usize)?
            }
        },
    })
}

pub fn dim(spec: &Spec, text: &str) -> Result<usize> {
    sized(spec, text, None, &[])
}

pub fn dim_with(spec: &Spec, text: &str, extra: &[(&str, usize)]) -> Result<usize> {
    sized(spec, text, None, extra)
}

pub fn dim_at(spec: &Spec, text: &str, max_context: usize) -> Result<usize> {
    sized(spec, text, Some(max_context), &[])
}

fn size_expr(text: &str) -> Result<std::sync::Arc<kir::expr::Expr>> {
    thread_local! {
        static PARSED: std::cell::RefCell<std::collections::HashMap<String, std::sync::Arc<kir::expr::Expr>>> = Default::default();
    }
    if let Some(e) = PARSED.with_borrow(|p| p.get(text).cloned()) {
        return Ok(e);
    }
    let e = std::sync::Arc::new(kir::expr::Expr::parse(text).map_err(anyhow::Error::msg).with_context(|| format!("size {text:?}"))?);
    PARSED.with_borrow_mut(|p| p.insert(text.to_string(), e.clone()));
    Ok(e)
}

fn sized(spec: &Spec, text: &str, max_context: Option<usize>, extra: &[(&str, usize)]) -> Result<usize> {
    let e = size_expr(text)?;
    let lookup = |n: &str| if n == "max_context" { max_context } else { extra.iter().find(|(k, _)| *k == n).map(|(_, v)| *v).or_else(|| symbol(spec, n)) };
    let env = |n: &str| lookup(n).map(|v| v as f64);
    match e.eval(&env) {
        Some(v) if v >= 0.0 && v.fract() == 0.0 => Ok(v as usize),
        Some(v) => bail!("size {text:?} is {v}, not a whole number"),
        None => {
            let mut names = Vec::new();
            e.names(&mut names);
            let missing: Vec<String> = names.into_iter().filter(|n| lookup(n).is_none()).collect();
            bail!("size {text:?} names {missing:?}, which this model does not provide")
        }
    }
}

impl State {
    pub fn layer_count(&self, spec: &Spec) -> usize {
        match self.layers {
            Layers::Attention if !self.blocks.is_empty() || self.only.is_some() => (0..spec.layers.count).filter(|&i| spec.owns_kv(i) && self.keeps(spec, Some(i))).count(),
            Layers::Attention => spec.kv_layers(),
            Layers::Linear => spec.linear_layers(),
            Layers::Prelude => spec.prelude.as_ref().map_or(0, |p| p.layers.len()),
        }
    }

    pub fn slot(&self, spec: &Spec, layer: usize) -> Option<usize> {
        (self.layers == Layers::Attention && self.keeps(spec, Some(layer))).then(|| (0..layer).filter(|&i| spec.owns_kv(i) && self.keeps(spec, Some(i))).count())
    }

    pub fn dims(&self, spec: &Spec) -> Result<Vec<usize>> {
        self.shape.iter().map(|s| dim(spec, s)).collect()
    }

    pub fn elements(&self, spec: &Spec) -> Result<usize> {
        Ok(self.dims(spec)?.iter().product())
    }

    pub fn rows_and_width(&self, spec: &Spec) -> Result<(usize, usize)> {
        let d = self.dims(spec)?;
        let (width, rows) = d.split_last().context("a state needs a shape")?;
        Ok((rows.iter().product(), *width))
    }

    pub fn positional(&self) -> bool {
        self.per == Per::Token
    }

    pub fn keeps(&self, spec: &Spec, layer: Option<usize>) -> bool {
        let by_block = self.blocks.is_empty() || layer.is_some_and(|l| self.blocks.iter().any(|b| b == spec.block(l).name()));
        let by_value = self.only.is_none() || layer.is_some_and(|l| spec.layer_on(self.only.as_deref(), Some(l)));
        by_block && by_value
    }

    pub fn stored_fp8(&self, spec: &Spec) -> bool {
        spec.runtime.kv_dtype.is_fp8() && self.positional() && (self.fp8 || is_stock(&spec.state))
    }

    fn attention_indices(&self, spec: &Spec) -> Vec<usize> {
        if self.layers == Layers::Attention && (!self.blocks.is_empty() || self.only.is_some()) {
            return (0..spec.layers.count).filter(|&i| spec.owns_kv(i) && self.keeps(spec, Some(i))).map(|i| spec.attention_before(i)).collect();
        }
        (0..self.layer_count(spec)).collect()
    }

    pub fn f16_slots(&self, spec: &Spec) -> usize {
        self.attention_indices(spec).into_iter().filter(|&i| i < spec.kv_f16_layers()).count()
    }

    pub fn token_layer_bytes(&self, spec: &Spec, attention_index: usize, planes: usize) -> usize {
        let Ok((rows, width)) = self.rows_and_width(spec) else { return 0 };
        if self.stored_fp8(spec) {
            return if attention_index < spec.kv_f16_layers() { rows * width * 2 } else { rows * (width + 4) };
        }
        rows * width * planes * 2
    }

    pub fn block_bytes(&self, spec: &Spec, planes: usize) -> usize {
        self.attention_indices(spec).into_iter().map(|i| self.token_layer_bytes(spec, i, planes)).sum::<usize>() * crate::codegen::PAGE
    }

    pub fn element_bytes(&self, spec: &Spec) -> usize {
        if self.name == "ssm" && self.layers == Layers::Linear && spec.linear_attention.is_some() && spec.mixer.is_none() {
            return spec.runtime.ssm_dtype.bytes();
        }
        match self.dtype {
            Dtype::Bf16 => 2,
            Dtype::F32 => 4,
        }
    }

    pub fn sequence_bytes(&self, spec: &Spec) -> usize {
        self.layer_count(spec) * self.elements(spec).unwrap_or(0) * self.element_bytes(spec)
    }
}

pub fn positional(spec: &Spec) -> impl Iterator<Item = &State> {
    spec.state.iter().filter(|s| s.positional())
}

pub fn windowed(state: &State) -> bool {
    state.per == Per::Sequence && state.layers == Layers::Attention
}

pub fn keeps_windows(spec: &Spec) -> bool {
    let cross = spec.cross.as_ref().map(|c| c.state.as_str());
    spec.state.iter().any(|s| windowed(s) && Some(s.name.as_str()) != cross)
}

pub fn sequence(spec: &Spec) -> impl Iterator<Item = &State> {
    spec.state.iter().filter(|s| s.per == Per::Sequence)
}

pub fn named<'a>(spec: &'a Spec, name: &str) -> Option<&'a State> {
    spec.state.iter().find(|s| s.name == name)
}

pub fn kv_block_bytes(spec: &Spec, planes: usize) -> usize {
    positional(spec).map(|s| s.block_bytes(spec, planes)).sum()
}

pub fn kv_bytes_per_token_at(spec: &Spec, attention_index: usize) -> u64 {
    let layer = (0..spec.layers.count).filter(|&i| spec.owns_kv(i)).nth(attention_index);
    positional(spec).filter(|s| s.layers == Layers::Attention && s.keeps(spec, layer)).map(|s| s.token_layer_bytes(spec, attention_index, 1) as u64).sum()
}

pub fn sequence_bytes(spec: &Spec) -> u64 {
    sequence(spec).map(|s| s.sequence_bytes(spec) as u64).sum()
}

pub fn sequence_bytes_at(spec: &Spec, attention_index: usize) -> u64 {
    let layer = (0..spec.layers.count).filter(|&i| spec.owns_kv(i)).nth(attention_index);
    sequence(spec).filter(|s| windowed(s) && s.keeps(spec, layer)).map(|s| (s.elements(spec).unwrap_or(0) * s.element_bytes(spec)) as u64).sum()
}

pub fn sequence_bytes_per_layer(spec: &Spec, layers: Layers) -> u64 {
    sequence(spec).filter(|s| s.layers == layers).map(|s| (s.elements(spec).unwrap_or(0) * s.element_bytes(spec)) as u64).sum()
}

pub fn validate(spec: &Spec) -> Result<()> {
    if spec.attention.node.is_empty() && spec.attention_layers() > 0 {
        for want in ["k", "v"] {
            ensure!(named(spec, want).is_some_and(|s| s.positional() && s.layers == Layers::Attention), "stock attention needs a per token [[state]] named {want:?}");
        }
    }
    if spec.linear_layers() > 0 && spec.mixer.is_none() {
        for want in ["conv", "ssm"] {
            ensure!(named(spec, want).is_some_and(|s| s.per == Per::Sequence && s.layers == Layers::Linear), "delta-net layers need a per sequence [[state]] named {want:?}");
        }
    }
    ensure!(!keeps_windows(spec) || spec.linear_attention.is_some(), "a per sequence attention [[state]] is saved with the delta-net state, and this model has no delta-net layers");
    ensure!(positional(spec).count() <= 8, "at most eight per token [[state]] caches are supported");
    ensure!(!spec.runtime.kv_dtype.is_fp8() || takes_fp8(spec), "fp8 KV needs the stock k and v states or a per token [[state]] with fp8 = true");
    ensure!(spec.runtime.ssm_dtype.is_f32() || (spec.linear_attention.is_some() && spec.mixer.is_none()), "[runtime] ssm_dtype applies to delta-net layers only, and this model has none");
    for (i, s) in spec.state.iter().enumerate() {
        let at = format!("[[state]] {:?}", s.name);
        ensure!(!s.name.is_empty() && spec.state[..i].iter().all(|o| o.name != s.name), "{at} has an empty or repeated name");
        ensure!(!s.shape.is_empty(), "{at} has no shape");
        match (s.per, s.rollback) {
            (Per::Token, Rollback::Positional) | (Per::Sequence | Per::Layer, Rollback::Checkpoint) => {}
            (Per::Token, _) => bail!("{at} is per token, so its rollback is positional"),
            _ => bail!("{at} is not per token, so its rollback is checkpoint"),
        }
        ensure!(s.per != Per::Token || s.dtype == Dtype::Bf16, "{at} is per token, which the paged cache stores as bf16");
        ensure!(!s.fp8 || (s.positional() && s.layers == Layers::Attention), "{at} sets fp8, which only a per token attention state takes");
        if let Some(owner) = &s.owner {
            let layer = owner.strip_prefix("layer:").and_then(|n| n.parse::<usize>().ok());
            ensure!(layer.is_some_and(|l| l < spec.layers.count), "{at} owner {owner:?} is not layer:N inside the model");
        }
        for b in &s.blocks {
            let kind = crate::spec::Block::parse(b).with_context(|| at.clone())?;
            ensure!(s.layers == Layers::Attention && kind.is_attention(), "{at} blocks {b:?} must name attention layer kinds of an attention state");
        }
        ensure!((s.blocks.is_empty() && s.only.is_none()) || spec.speculative().is_none(), "{at} is kept for some layers only, which [mtp] does not support yet");
        if let Some(o) = &s.only {
            ensure!(
                s.layers == Layers::Attention && spec.attention.layer_values.contains_key(o.strip_prefix('!').unwrap_or(o)),
                "{at} only {o:?} must name an [attention.layer_values] entry of an attention state"
            );
        }
        if s.layer_count(spec) > 0 {
            let d = s.dims(spec).with_context(|| at.clone())?;
            ensure!(d.iter().all(|&x| x > 0), "{at} has a zero sized axis");
        }
    }
    Ok(())
}
