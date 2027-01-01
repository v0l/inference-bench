use crate::vae::expr::{self, Env, Value};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::BTreeMap;

pub const GRAPH: &str = include_str!("../../../graphs/transducer.kir");

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphFile {
    name: String,
    kind: String,
    transducer: Vec<TransducerGraph>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransducerGraph {
    pub name: String,
    pub architecture: String,
    pub formats: Vec<String>,
    pub front: Front,
    pub embed: Vec<Node>,
    pub language: String,
    pub stack: StackGraph,
    pub layer: Vec<Node>,
    pub output_down: String,
    pub decoder: DecoderGraph,
    pub joiner: JoinerGraph,
    pub vad: VadGraph,
    pub segment: SegmentRules,
    pub text: TextRules,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Front {
    pub rate: usize,
    pub length: usize,
    pub hop: usize,
    pub n_fft: usize,
    pub bins: usize,
    pub fmin: f64,
    pub fmax: f64,
    pub preemphasis: f32,
    pub window_power: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Node {
    pub op: String,
    #[serde(rename = "in")]
    pub input: Option<String>,
    pub out: Option<String>,
    pub with: Option<String>,
    pub weight: Option<String>,
    pub act: Option<String>,
    pub add: bool,
    pub parts: Option<usize>,
    pub by: usize,
    pub of: usize,
    pub heads: Option<String>,
    pub query_head: Option<String>,
    pub pos_head: Option<String>,
    pub pos_dim: Option<String>,
    pub kernel: Option<String>,
    pub stride_time: Option<usize>,
    pub stride_freq: Option<usize>,
    pub pad_freq: usize,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StackGraph {
    count: String,
    width: String,
    layers: String,
    factor: String,
    layer: String,
    layer_down: String,
    down: String,
    combine: String,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecoderGraph {
    pub embedding: String,
    pub conv: String,
    pub lstm: String,
    pub project: String,
    pub gate: String,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JoinerGraph {
    pub encoder: String,
    pub decoder: String,
    pub output: String,
    pub duration: String,
    pub max_symbols: usize,
    pub max_zero_run: usize,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VadGraph {
    pub file: String,
    pub on: f32,
    pub off: f32,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SegmentRules {
    pub frame: usize,
    pub cap: usize,
    pub quiet: usize,
    pub lead: usize,
    pub lead_min: usize,
    pub pause_max: usize,
    pub pause_keep: usize,
    pub tail: usize,
    pub min_features: usize,
    pub context_sentence: usize,
    pub context_pause: usize,
    pub lag: f64,
    pub touch: i64,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextRules {
    pub vocab: String,
    pub silent: Vec<u32>,
    pub ends: String,
    pub trim: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Language {
    pub code: String,
    pub own: String,
    pub full_stop: char,
    pub quotes: Option<(char, char)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StackPlan {
    pub width: usize,
    pub factor: usize,
    pub layers: Vec<Env>,
    pub down: String,
    pub combine: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TransducerPlan {
    pub graph: TransducerGraph,
    pub stacks: Vec<StackPlan>,
    pub languages: Vec<Language>,
    pub vocab: usize,
    pub shared: usize,
    pub block: usize,
    pub context: usize,
    pub blank: u32,
}

impl TransducerPlan {
    pub fn language(&self, asked: Option<&str>) -> Result<usize> {
        let Some(asked) = asked.map(|l| l.trim().to_lowercase()).filter(|l| !l.is_empty()) else { return Ok(0) };
        let known = || self.languages.iter().map(|l| l.code.as_str()).collect::<Vec<_>>().join(", ");
        self.languages.iter().position(|l| l.code.to_lowercase() == asked).with_context(|| format!("language {asked} is not one this model knows ({})", known()))
    }

    pub fn window_seconds(&self) -> f64 {
        (self.graph.segment.cap * self.graph.segment.frame) as f64 / self.graph.front.rate as f64
    }

    pub fn frame_seconds(&self) -> f64 {
        self.graph.segment.frame as f64 / self.graph.front.rate as f64
    }
}

fn graphs() -> Result<Vec<TransducerGraph>> {
    let g: GraphFile = toml::from_str(&crate::spec::normalize(GRAPH)?).context("graphs/transducer.kir")?;
    ensure!(g.kind == "graph" && g.name == "transducer", "graphs/transducer.kir is not the transducer graph");
    Ok(g.transducer)
}

pub fn claims(config: &serde_json::Value) -> bool {
    config["model_type"].is_null() && config["format"].is_string() && config["architecture"].is_string() && config["runtime_config"].is_object()
}

fn runtime_env(config: &serde_json::Value) -> Result<Env> {
    let mut env = Env::new();
    let mut lists: BTreeMap<&str, BTreeMap<usize, f64>> = BTreeMap::new();
    for (k, v) in config["runtime_config"].as_object().context("the config has no runtime_config")? {
        match k.rsplit_once('.').and_then(|(head, i)| Some((head, i.parse::<usize>().ok()?))) {
            Some((head, i)) => {
                lists.entry(head).or_default().insert(i, v.as_f64().with_context(|| format!("runtime_config {k} is not a number"))?);
            }
            None => {
                env.extend(Value::from_json(v).map(|v| (k.clone(), v)));
            }
        }
    }
    for (k, items) in lists {
        ensure!(items.keys().copied().eq(0..items.len()), "runtime_config {k} skips an index");
        env.insert(k.to_string(), Value::List(items.into_values().collect()));
    }
    Ok(env)
}

fn languages(config: &serde_json::Value, count: usize) -> Result<Vec<Language>> {
    let text = |k: String| config["text_config"][k].as_str();
    (0..count)
        .map(|i| {
            let code = text(format!("lang.{i}")).filter(|c| !c.is_empty()).with_context(|| format!("text_config names no lang.{i}"))?.to_string();
            let syllables = &config["runtime_config"][format!("lang.{i}.syllables")];
            ensure!(syllables.as_u64().unwrap_or(0) == 0, "language {code} is written without spaces between words, which the transducer text rules do not cut yet");
            let mut quotes = text(format!("lang.{i}.quotes")).unwrap_or("").chars();
            Ok(Language {
                own: text(format!("lang.{i}.own")).unwrap_or("").to_string(),
                full_stop: text(format!("lang.{i}.full_stop")).and_then(|s| s.chars().next()).unwrap_or('.'),
                quotes: quotes.next().zip(quotes.next()),
                code,
            })
        })
        .collect()
}

pub fn plan(config: &serde_json::Value) -> Result<TransducerPlan> {
    ensure!(claims(config), "the config names no transducer format and architecture");
    let (format, architecture) = (config["format"].as_str().unwrap_or(""), config["architecture"].as_str().unwrap_or(""));
    let graph = graphs()?
        .into_iter()
        .find(|g| g.architecture == architecture && g.formats.iter().any(|f| f == format))
        .with_context(|| format!("speech transducer {architecture} in format {format} is not supported"))?;
    let env = runtime_env(config)?;
    let count = |k: &str| expr::count(k, &env);
    let mut stacks = Vec::new();
    for s in 0..count(&graph.stack.count)? {
        let mut env = env.clone();
        env.insert("s".into(), Value::Num(s as f64));
        let factor = expr::count(&graph.stack.factor, &env)?;
        let width = expr::count(&graph.stack.width, &env)?;
        ensure!(factor > 0 && width > 0, "encoder stack {s} has width {width} and downsampling {factor}");
        let mut layers = Vec::new();
        for l in 0..expr::count(&graph.stack.layers, &env)? {
            let mut env = env.clone();
            env.insert("l".into(), Value::Num(l as f64));
            let name = expr::interpolate(if factor == 1 { &graph.stack.layer } else { &graph.stack.layer_down }, &env)?;
            env.insert("layer".into(), Value::Text(name));
            layers.push(env);
        }
        stacks.push(StackPlan { width, factor, layers, down: expr::interpolate(&graph.stack.down, &env)?, combine: expr::interpolate(&graph.stack.combine, &env)? });
    }
    ensure!(!stacks.is_empty(), "the encoder has no stacks");
    let languages = languages(config, count("n_langs")?)?;
    ensure!(!languages.is_empty(), "the config names no languages");
    let (shared, block, vocab) = (count("shared")?, count("lang_size")?, count("vocab")?);
    ensure!(shared + languages.len() * block <= vocab, "{} languages of {block} tokens after {shared} shared ones do not fit a vocab of {vocab}", languages.len());
    let context = count("context")?;
    ensure!(context > 0, "the decoder reads no tokens");
    Ok(TransducerPlan { stacks, languages, vocab, shared, block, context, blank: count("blank")? as u32, graph })
}
