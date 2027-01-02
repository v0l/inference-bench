use super::graph::{TransducerPlan, VadRules};
use super::search::tensor;
use crate::nest_program::{Program, Symbols, Tensors};
use anyhow::{Context, Result};
use kir::nest::Tensor;
use prost::Message;
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Clone, PartialEq, Message)]
struct OnnxModel {
    #[prost(message, optional, tag = "7")]
    graph: Option<OnnxGraph>,
}

#[derive(Clone, PartialEq, Message)]
struct OnnxGraph {
    #[prost(message, repeated, tag = "1")]
    node: Vec<OnnxNode>,
    #[prost(message, repeated, tag = "5")]
    initializer: Vec<OnnxTensor>,
}

#[derive(Clone, PartialEq, Message)]
struct OnnxNode {
    #[prost(string, repeated, tag = "2")]
    output: Vec<String>,
    #[prost(message, repeated, tag = "5")]
    attribute: Vec<OnnxAttribute>,
}

#[derive(Clone, PartialEq, Message)]
struct OnnxAttribute {
    #[prost(message, optional, tag = "5")]
    t: Option<OnnxTensor>,
    #[prost(message, optional, tag = "6")]
    g: Option<OnnxGraph>,
}

#[derive(Clone, PartialEq, Message)]
struct OnnxTensor {
    #[prost(int64, repeated, tag = "1")]
    dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    data_type: i32,
    #[prost(float, repeated, tag = "4")]
    float_data: Vec<f32>,
    #[prost(string, tag = "8")]
    name: String,
    #[prost(bytes = "vec", tag = "9")]
    raw_data: Vec<u8>,
}

const ONNX_FLOAT: i32 = 1;

impl OnnxTensor {
    fn floats(self) -> Result<Tensor> {
        let dims: Vec<usize> = self.dims.iter().map(|d| *d as usize).collect();
        let v = if self.raw_data.is_empty() { self.float_data } else { self.raw_data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect() };
        tensor(&dims, v)
    }
}

fn collect(graph: OnnxGraph, prefixes: &[String], out: &mut Tensors) -> Result<()> {
    let constants = graph.node.into_iter().flat_map(|n| {
        let name = n.output.into_iter().next().unwrap_or_default();
        n.attribute.into_iter().map(move |a| (name.clone(), a))
    });
    let mut found: Vec<(String, OnnxTensor)> = graph.initializer.into_iter().map(|t| (t.name.clone(), t)).collect();
    let mut inner = Vec::new();
    for (name, a) in constants {
        found.extend(a.t.map(|t| (name, t)));
        inner.extend(a.g);
    }
    for (name, t) in found.into_iter().filter(|(_, t)| t.data_type == ONNX_FLOAT) {
        if let Some(short) = prefixes.iter().find_map(|p| name.strip_prefix(p.as_str())) {
            out.insert(short.to_string(), t.floats().with_context(|| name.clone())?);
        }
    }
    inner.into_iter().try_for_each(|g| collect(g, prefixes, out))
}

pub struct Vad {
    rules: VadRules,
    weights: Tensors,
    start: Program,
    step: Program,
}

pub fn find(dir: &Path, file: &str) -> Result<PathBuf> {
    let names = [file.to_string(), format!("{file}.gz")];
    let folders = std::iter::once(dir.to_path_buf()).chain(dir.ancestors().take(4).map(|d| d.join("models")));
    folders
        .flat_map(|d| names.iter().map(move |n| d.join(n)).collect::<Vec<_>>())
        .find(|p| p.is_file())
        .with_context(|| format!("the speech detector {file} (or {file}.gz) is not in {} or the models folder of its repository", dir.display()))
}

impl Vad {
    pub fn open(path: &Path, plan: &TransducerPlan) -> Result<Vad> {
        let mut bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
        if path.extension().is_some_and(|e| e == "gz") {
            let mut plain = Vec::new();
            flate2::read::GzDecoder::new(&bytes[..]).read_to_end(&mut plain).with_context(|| path.display().to_string())?;
            bytes = plain;
        }
        let rules = plan.spec.vad.clone();
        let mut weights = Tensors::new();
        collect(OnnxModel::decode(&bytes[..])?.graph.context("the file holds no ONNX graph")?, &rules.prefixes, &mut weights).with_context(|| path.display().to_string())?;
        let program = |block: &str, inputs: &[&str]| -> Result<Program> {
            let p = plan.program(block, &|n| weights.contains_key(n))?;
            p.check(&|b| weights.contains_key(b) || inputs.contains(&b)).with_context(|| path.display().to_string())?;
            Ok(p)
        };
        let (start, step) = (program("vad_start", &[])?, program("vad", &["chunk", "before", "h", "c"])?);
        Ok(Vad { rules, weights, start, step })
    }

    pub fn flags(&self, pcm: &[f32], frame: usize) -> Result<Vec<bool>> {
        let (none, chunk, on, off) = (Symbols::new(), self.rules.chunk, self.rules.on, self.rules.off);
        let (mut state, mut speaking, mut done) = (Tensors::new(), false, 0);
        self.start.run(&self.weights, &mut state, &none)?;
        (1..=pcm.len() / frame)
            .map(|f| {
                while done + chunk <= f * frame {
                    state.insert("chunk".into(), tensor(&[chunk], pcm[done..done + chunk].to_vec())?);
                    self.step.run(&self.weights, &mut state, &none)?;
                    let p = state.get("speech").context("the vad block writes no speech")?.v[0];
                    speaking = p > on || (speaking && p > off);
                    done += chunk;
                }
                Ok(speaking)
            })
            .collect()
    }
}
