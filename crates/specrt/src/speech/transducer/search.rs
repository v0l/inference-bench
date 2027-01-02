use super::graph::TransducerPlan;
use crate::nest_program::{Numbers, Program, Tensors, checkpoint_tensors, tensor};
use crate::weights::Checkpoint;
use anyhow::{Context, Result, ensure};
use kir::nest::Tensor;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Token {
    pub id: u32,
    pub frame: usize,
    pub logprob: f32,
}

pub struct Transducer {
    pub plan: TransducerPlan,
    pub pieces: Vec<String>,
    pub weights: Tensors,
    pub program: Arc<Program>,
    ids: Vec<Arc<Tensor>>,
}

fn output_ids(plan: &TransducerPlan, pieces: &[String], language: usize) -> Result<Arc<Tensor>> {
    let (shared, block) = (plan.shared, plan.block);
    let mine: BTreeSet<char> = plan.languages[language].own.chars().collect();
    let theirs: BTreeSet<char> = plan.languages.iter().flat_map(|l| l.own.chars()).filter(|c| !mine.contains(c)).collect();
    let own = shared + language * block;
    let extra = if language == 0 { 0..0 } else { own..own + block };
    let ids: Vec<f32> = (0..shared + block).chain(extra).filter(|i| !pieces[*i].chars().any(|c| theirs.contains(&c))).map(|i| i as f32).collect();
    tensor(&[ids.len()], ids)
}

fn take(state: &Tensors, name: &str) -> Result<Arc<Tensor>> {
    state.get(name).cloned().with_context(|| format!("the block writes no {name}"))
}

fn one(state: &Tensors, name: &str) -> Result<f32> {
    take(state, name)?.v.first().copied().with_context(|| format!("{name} is empty"))
}

impl Transducer {
    pub fn open(source: &Path) -> Result<Transducer> {
        let dir = if super::pack::is_pack(source) { super::pack::materialize(source)? } else { source.to_path_buf() };
        let plan = super::plan(&crate::speech::graph::read_json(&dir.join("config.json"))?)?;
        let pieces: Vec<String> = serde_json::from_value(crate::speech::graph::read_json(&dir.join(&plan.spec.text.vocab))?).context("the token list")?;
        ensure!(pieces.len() == plan.vocab, "{} token pieces for a vocab of {}", pieces.len(), plan.vocab);
        let program = Arc::new(Program::open(&format!("specs/family-{}.kir", plan.family))?);
        let weights = checkpoint_tensors(&Checkpoint::open(&dir)?)?;
        let ids = (0..plan.languages.len()).map(|l| output_ids(&plan, &pieces, l)).collect::<Result<_>>()?;
        Ok(Transducer { pieces, weights, program, ids, plan })
    }

    fn run(&self, block: &str, given: &Tensors, numbers: &Numbers) -> Result<Tensors> {
        self.program.run(block, &self.weights, given, numbers, &self.plan.tables)
    }

    pub fn features(&self, pcm: &[f32]) -> Result<Arc<Tensor>> {
        let given = Tensors::from([("pcm".to_string(), tensor(&[pcm.len()], pcm.to_vec())?)]);
        take(&self.run("front", &given, &self.plan.numbers)?, "fbank")
    }

    pub fn encoder_inputs(&self, features: Arc<Tensor>, language: usize) -> (Tensors, Numbers) {
        let mut numbers = self.plan.numbers.clone();
        numbers.insert("language".into(), language as f64);
        (Tensors::from([("fbank".to_string(), features), ("ids".to_string(), self.ids[language].clone())]), numbers)
    }

    pub fn encoded(&self, features: Arc<Tensor>, language: usize) -> Result<Tensors> {
        let (given, numbers) = self.encoder_inputs(features, language);
        self.run("encode", &given, &numbers)
    }

    pub fn recognize(&self, pcm: &[f32], language: usize) -> Result<Vec<Token>> {
        let features = self.features(pcm)?;
        if features.dims[0] < self.plan.spec.segment.min_features {
            return Ok(Vec::new());
        }
        self.greedy(&self.encoded(features, language)?)
    }

    pub fn greedy(&self, heard: &Tensors) -> Result<Vec<Token>> {
        let (rules, blank) = (&self.plan.spec.greedy, self.plan.blank);
        let recurrent = self.weights.contains_key("decoder.lstm_proj.weight");
        let limit = if self.weights.contains_key("joiner.duration_linear.weight") { rules.max_zero_run } else { rules.max_symbols };
        let mut state: Tensors = ["sound", "rows", "base", "ids"].into_iter().map(|n| Ok((n.to_string(), take(heard, n)?))).collect::<Result<_>>()?;
        let frames = state["sound"].dims[0];
        let mut numbers = self.plan.numbers.clone();
        if recurrent {
            state.extend(self.run("decode_start", &Tensors::new(), &numbers)?);
        }
        let mut said = vec![-1.0; self.plan.context];
        let mut say = |state: &mut Tensors, id: u32| -> Result<()> {
            said.remove(0);
            said.push(id as f32);
            state.insert("tokens".into(), tensor(&[said.len()], said.clone())?);
            let made = self.run(if recurrent { "decode_recurrent" } else { "decode_stateless" }, state, &self.plan.numbers)?;
            state.extend(made.into_iter().filter(|(n, _)| matches!(n.as_str(), "h" | "c" | "joined")));
            Ok(())
        };
        say(&mut state, blank)?;
        let (mut out, mut at, mut stayed) = (Vec::new(), 0, 0);
        while at < frames {
            numbers.insert("at".into(), at as f64);
            let step = self.run("join_step", &state, &numbers)?;
            let (id, mut moved) = (one(&step, "id")? as u32, one(&step, "move")? as usize);
            if id != blank {
                out.push(Token { id, frame: at, logprob: one(&step, "logprob")? });
                say(&mut state, id)?;
            }
            stayed = if moved == 0 { stayed + 1 } else { 0 };
            if stayed >= limit {
                (moved, stayed) = (1, 0);
            }
            at += moved;
        }
        Ok(out)
    }
}
