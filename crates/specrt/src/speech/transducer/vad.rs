use super::graph::VadRules;
use super::search::Transducer;
use crate::nest_program::{Numbers, Program, Tables, Tensors, tensor};
use anyhow::{Context, Result};
use rten_onnx::onnx::{DataType, GraphProto, ModelProto, TensorProto};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn floats(t: TensorProto) -> Result<Arc<kir::nest::Tensor>> {
    let dims: Vec<usize> = t.dims.iter().map(|d| *d as usize).collect();
    let v = match t.raw_data {
        Some(raw) => raw.into_inner().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        None => t.float_data,
    };
    tensor(&dims, v)
}

fn collect(graph: GraphProto, prefixes: &[String], out: &mut Tensors) -> Result<()> {
    let mut found: Vec<(String, TensorProto)> = graph.initializer.into_iter().map(|t| (t.name.clone().unwrap_or_default(), t)).collect();
    let mut inner = Vec::new();
    for n in graph.node {
        let name = n.output.into_iter().next().unwrap_or_default();
        for a in n.attribute {
            found.extend(a.t.map(|t| (name.clone(), t)));
            inner.extend(a.g);
        }
    }
    for (name, t) in found.into_iter().filter(|(_, t)| t.data_type == Some(DataType::FLOAT)) {
        if let Some(short) = prefixes.iter().find_map(|p| name.strip_prefix(p.as_str())) {
            out.insert(short.to_string(), floats(t).with_context(|| name.clone())?);
        }
    }
    inner.into_iter().try_for_each(|g| collect(g, prefixes, out))
}

pub struct Vad {
    rules: VadRules,
    weights: Tensors,
    program: Arc<Program>,
}

pub fn find(dir: &Path, file: &str) -> Result<PathBuf> {
    let names = [file.to_string(), format!("{file}.gz")];
    let ancestors: Vec<PathBuf> = dir.ancestors().skip(1).take(3).map(|d| d.join("models")).collect();
    let folders = std::iter::once(dir.to_path_buf()).chain(ancestors);
    folders
        .flat_map(|d| names.iter().map(move |n| d.join(n)).collect::<Vec<_>>())
        .find(|p| p.is_file())
        .with_context(|| format!("the speech detector {file} (or {file}.gz) is not in {} or the models folder of its repository", dir.display()))
}

impl Vad {
    pub fn open(path: &Path, model: &Transducer) -> Result<Vad> {
        let mut bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
        if path.extension().is_some_and(|e| e == "gz") {
            let mut plain = Vec::new();
            flate2::read::GzDecoder::new(&bytes[..]).read_to_end(&mut plain).with_context(|| path.display().to_string())?;
            bytes = plain;
        }
        let rules = model.plan.spec.vad.clone();
        let mut weights = Tensors::new();
        let file = ModelProto::parse_buf(&bytes).with_context(|| path.display().to_string())?;
        collect(file.graph.context("the file holds no ONNX graph")?, &rules.prefixes, &mut weights).with_context(|| path.display().to_string())?;
        Ok(Vad { rules, weights, program: model.program.clone() })
    }

    pub fn flags(&self, pcm: &[f32], frame: usize) -> Result<Vec<bool>> {
        let (chunk, on, off) = (self.rules.chunk, self.rules.on, self.rules.off);
        let run = |block: &str, given: &Tensors| self.program.run(block, &self.weights, given, &Numbers::new(), &Tables::new());
        let (mut state, mut speaking, mut done) = (run("vad_start", &Tensors::new())?, false, 0);
        (1..=pcm.len() / frame)
            .map(|f| {
                while done + chunk <= f * frame {
                    state.insert("chunk".into(), tensor(&[chunk], pcm[done..done + chunk].to_vec())?);
                    let made = run("vad", &state)?;
                    let p = made.get("speech").context("the vad block writes no speech")?.v[0];
                    speaking = p > on || (speaking && p > off);
                    state = made.into_iter().filter(|(n, _)| matches!(n.as_str(), "before" | "h" | "c")).collect();
                    done += chunk;
                }
                Ok(speaking)
            })
            .collect()
    }
}
