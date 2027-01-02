use super::graph::TransducerPlan;
use crate::nest_program::{Program, Symbols, Tensors};
use crate::weights::Checkpoint;
use anyhow::{Context, Result, anyhow, ensure};
use kir::nest::Tensor;
use std::collections::{BTreeMap, BTreeSet};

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
    pub fbank: Program,
    pub encode: Program,
    start: Program,
    decode: Program,
    join: Program,
    ids: Vec<Vec<u32>>,
}

pub fn tensor(dims: &[usize], v: Vec<f32>) -> Result<Tensor> {
    Tensor::new(dims, v).map_err(|e| anyhow!(e))
}

fn output_ids(plan: &TransducerPlan, pieces: &[String], language: usize) -> Vec<u32> {
    let (shared, block) = (plan.shared as u32, plan.block as u32);
    let mine: BTreeSet<char> = plan.languages[language].own.chars().collect();
    let theirs: BTreeSet<char> = plan.languages.iter().flat_map(|l| l.own.chars()).filter(|c| !mine.contains(c)).collect();
    let own = shared + language as u32 * block;
    let extra = if language == 0 { 0..0 } else { own..own + block };
    (0..shared + block).chain(extra).filter(|i| !pieces[*i as usize].chars().any(|c| theirs.contains(&c))).collect()
}

fn top(v: &[f32], from: usize) -> usize {
    (from..v.len()).fold(from, |a, i| if v[i] > v[a] { i } else { a })
}

impl Transducer {
    pub fn open(dir: &std::path::Path) -> Result<Transducer> {
        let plan = super::plan(&crate::speech::graph::read_json(&dir.join("config.json"))?)?;
        let pieces: Vec<String> = serde_json::from_value(crate::speech::graph::read_json(&dir.join(&plan.spec.text.vocab))?).context("the token list")?;
        ensure!(pieces.len() == plan.vocab, "{} token pieces for a vocab of {}", pieces.len(), plan.vocab);
        let ck = Checkpoint::open(dir)?;
        let has = |n: &str| ck.shape_of(n).is_ok();
        let program = |block: &str, inputs: &[&str]| -> Result<Program> {
            let p = plan.program(block, &has)?;
            p.check(&|b| has(b) || inputs.contains(&b))?;
            Ok(p)
        };
        let fbank = program("fbank", &["pcm"])?;
        let encode = program("encode", &["fbank", "ids"])?;
        let start = program("decode_start", &[])?;
        let decode = program("decode", &["tokens", "h", "c"])?;
        let join = program("join", &["sound", "joined", "rows", "base"])?;
        let used: BTreeSet<String> = [&encode, &start, &decode, &join].iter().flat_map(|p| p.reads()).filter(|b| has(b)).collect();
        let weights = used
            .into_iter()
            .map(|name| {
                let shape = ck.shape_of(&name)?;
                Ok((name.clone(), tensor(&shape, ck.f32_values(&name, &shape)?)?))
            })
            .collect::<Result<_>>()?;
        let ids = (0..plan.languages.len()).map(|l| output_ids(&plan, &pieces, l)).collect();
        Ok(Transducer { pieces, weights, fbank, encode, start, decode, join, ids, plan })
    }

    pub fn features(&self, pcm: &[f32]) -> Result<Tensor> {
        let mut state = Tensors::from([("pcm".to_string(), tensor(&[pcm.len()], pcm.to_vec())?)]);
        self.fbank.run(&self.weights, &mut state, &Symbols::new())?;
        state.remove("fbank").context("the fbank block writes no fbank")
    }

    pub fn encoder_inputs(&self, features: Tensor, language: usize) -> Result<(Tensors, Symbols)> {
        let ids = &self.ids[language];
        let ids = tensor(&[ids.len()], ids.iter().map(|i| *i as f32).collect())?;
        Ok((Tensors::from([("fbank".to_string(), features), ("ids".to_string(), ids)]), Symbols::from([("language".to_string(), language as f64)])))
    }

    pub fn encoded(&self, features: Tensor, language: usize) -> Result<Tensors> {
        let (mut state, symbols) = self.encoder_inputs(features, language)?;
        self.encode.run(&self.weights, &mut state, &symbols)?;
        state.retain(|k, _| matches!(k.as_str(), "encoded" | "sound" | "rows" | "base"));
        Ok(state)
    }

    pub fn recognize(&self, pcm: &[f32], language: usize) -> Result<Vec<Token>> {
        let features = self.features(pcm)?;
        if features.dims[0] < self.plan.spec.segment.min_features {
            return Ok(Vec::new());
        }
        self.greedy(self.encoded(features, language)?, language)
    }

    pub fn greedy(&self, mut state: Tensors, language: usize) -> Result<Vec<Token>> {
        let (rules, blank, ids) = (&self.plan.spec.greedy, self.plan.blank, &self.ids[language]);
        let frames = state.get("sound").context("the encoder wrote no sound")?.dims[0];
        let none = Symbols::new();
        self.start.run(&self.weights, &mut state, &none)?;
        let mut said = vec![-1.0; self.plan.context];
        let say = |state: &mut Tensors, said: &mut Vec<f32>, id: u32| -> Result<()> {
            said.remove(0);
            said.push(id as f32);
            state.insert("tokens".into(), tensor(&[said.len()], said.clone())?);
            self.decode.run(&self.weights, state, &none)
        };
        say(&mut state, &mut said, blank)?;
        let (mut out, mut at, mut stayed) = (Vec::new(), 0, 0);
        while at < frames {
            self.join.run(&self.weights, &mut state, &BTreeMap::from([("at".to_string(), at as f64)]))?;
            let logits = &state["logits"].v;
            let best = top(logits, 0);
            let id = ids[best];
            let sum: f32 = logits.iter().map(|l| (l - logits[best]).exp()).sum();
            let (mut step, limit) = match state.get("durations") {
                Some(d) => (top(&d.v, usize::from(id == blank)), rules.max_zero_run),
                None => (usize::from(id == blank), rules.max_symbols),
            };
            if id != blank {
                out.push(Token { id, frame: at, logprob: -sum.ln() });
                say(&mut state, &mut said, id)?;
            }
            stayed = if step == 0 { stayed + 1 } else { 0 };
            if stayed >= limit {
                (step, stayed) = (1, 0);
            }
            at += step;
        }
        Ok(out)
    }
}
