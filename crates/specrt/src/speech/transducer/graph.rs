use crate::nest_program::{Numbers, Tables};
use crate::vae::expr::{self, Env, Value};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransducerSpec {
    pub name: String,
    pub rate: usize,
    pub greedy: GreedyRules,
    pub vad: VadRules,
    pub segment: SegmentRules,
    pub text: TextRules,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GreedyRules {
    pub max_symbols: usize,
    pub max_zero_run: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VadRules {
    pub file: String,
    pub prefixes: Vec<String>,
    pub chunk: usize,
    pub on: f32,
    pub off: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
pub struct TransducerPlan {
    pub spec: TransducerSpec,
    pub family: String,
    pub numbers: Numbers,
    pub tables: Tables,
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
        self.spec.segment.cap as f64 * self.frame_seconds()
    }

    pub fn frame_seconds(&self) -> f64 {
        self.spec.segment.frame as f64 / self.spec.rate as f64
    }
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
    let registry = crate::family::active();
    let (family, spec) = registry
        .for_values(config)
        .and_then(|f| Some((f.name.clone(), f.transducer.clone()?)))
        .with_context(|| format!("speech transducer {} in format {} is not supported", config["architecture"].as_str().unwrap_or(""), config["format"].as_str().unwrap_or("")))?;
    let env = runtime_env(config)?;
    let count = |k: &str| expr::count(k, &env);
    let languages = languages(config, count("n_langs")?)?;
    ensure!(!languages.is_empty(), "the config names no languages");
    let (shared, block, vocab) = (count("shared")?, count("lang_size")?, count("vocab")?);
    ensure!(shared + languages.len() * block <= vocab, "{} languages of {block} tokens after {shared} shared ones do not fit a vocab of {vocab}", languages.len());
    let context = count("context")?;
    ensure!(context > 0, "the decoder reads no tokens");
    let numbers = env.iter().filter_map(|(k, v)| if let Value::Num(n) = v { Some((k.clone(), *n)) } else { None }).collect();
    let tables = env.iter().filter_map(|(k, v)| if let Value::List(l) = v { Some((k.clone(), l.clone())) } else { None }).collect();
    Ok(TransducerPlan { languages, vocab, shared, block, context, blank: count("blank")? as u32, numbers, tables, family, spec })
}
