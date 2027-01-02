use super::host::{Linear, Lstm, sigmoid};
use anyhow::{Context, Result, ensure};
use prost::Message;
use std::collections::BTreeMap;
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

fn collect(graph: OnnxGraph, out: &mut BTreeMap<String, Vec<f32>>) {
    let mut keep = |name: String, t: OnnxTensor| {
        if t.data_type == ONNX_FLOAT {
            let v = if t.raw_data.is_empty() { t.float_data } else { t.raw_data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect() };
            out.insert(name, v);
        }
    };
    graph.initializer.into_iter().for_each(|t| keep(t.name.clone(), t));
    let mut inner = Vec::new();
    for node in graph.node {
        let name = node.output.into_iter().next().unwrap_or_default();
        for a in node.attribute {
            if let Some(t) = a.t {
                keep(name.clone(), t);
            }
            inner.extend(a.g);
        }
    }
    inner.into_iter().for_each(|g| collect(g, out));
}

pub const CHUNK: usize = 512;
const CONTEXT: usize = 64;
const WINDOW: usize = 256;
const HOP: usize = 128;
const BINS: usize = 129;
const HIDDEN: usize = 128;
const CONVS: [(usize, usize, usize); 4] = [(BINS, 128, 1), (128, 64, 2), (64, 64, 2), (64, HIDDEN, 1)];
const PREFIXES: [&str; 2] = ["16k/", "If_0_then_branch__Inline_0__"];

pub struct Vad {
    basis: Linear,
    convs: Vec<(Linear, usize)>,
    lstm: Lstm,
    out: Linear,
}

#[derive(Clone)]
pub struct VadState {
    h: Vec<f32>,
    c: Vec<f32>,
    context: Vec<f32>,
}

impl Default for VadState {
    fn default() -> VadState {
        VadState { h: vec![0.0; HIDDEN], c: vec![0.0; HIDDEN], context: vec![0.0; CONTEXT] }
    }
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
    pub fn open(path: &Path) -> Result<Vad> {
        let mut bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
        if path.extension().is_some_and(|e| e == "gz") {
            let mut plain = Vec::new();
            flate2::read::GzDecoder::new(&bytes[..]).read_to_end(&mut plain).with_context(|| path.display().to_string())?;
            bytes = plain;
        }
        Vad::from_onnx(&bytes).with_context(|| path.display().to_string())
    }

    pub fn from_onnx(bytes: &[u8]) -> Result<Vad> {
        let mut tensors = BTreeMap::new();
        collect(OnnxModel::decode(bytes)?.graph.context("the file holds no ONNX graph")?, &mut tensors);
        let prefix = PREFIXES.iter().find(|p| tensors.contains_key(&format!("{p}stft.forward_basis_buffer"))).context("not a Silero VAD v5 or v6 model")?;
        let get = |name: &str, n: usize| -> Result<Vec<f32>> {
            let v = tensors.get(&format!("{prefix}{name}")).with_context(|| format!("the speech detector has no {name}"))?;
            ensure!(v.len() == n, "{name} has {} values, not {n}", v.len());
            Ok(v.clone())
        };
        let mut convs = Vec::new();
        for (i, (cin, cout, stride)) in CONVS.into_iter().enumerate() {
            let w = get(&format!("encoder.{i}.reparam_conv.weight"), cout * cin * 3)?;
            convs.push((Linear::new(w, get(&format!("encoder.{i}.reparam_conv.bias"), cout)?, cin * 3), stride));
        }
        Ok(Vad {
            basis: Linear::new(get("stft.forward_basis_buffer", 2 * BINS * WINDOW)?, Vec::new(), WINDOW),
            convs,
            lstm: Lstm {
                input: Linear::new(get("decoder.rnn.weight_ih", 4 * HIDDEN * HIDDEN)?, get("decoder.rnn.bias_ih", 4 * HIDDEN)?, HIDDEN),
                hidden: Linear::new(get("decoder.rnn.weight_hh", 4 * HIDDEN * HIDDEN)?, get("decoder.rnn.bias_hh", 4 * HIDDEN)?, HIDDEN),
            },
            out: Linear::new(get("decoder.decoder.2.weight", HIDDEN)?, get("decoder.decoder.2.bias", 1)?, HIDDEN),
        })
    }

    pub fn probability(&self, state: &mut VadState, chunk: &[f32]) -> f32 {
        let mut x = [state.context.as_slice(), chunk].concat();
        let n = x.len();
        x.extend((0..CONTEXT).map(|i| chunk[n - CONTEXT - 2 - i]));
        state.context.copy_from_slice(&chunk[chunk.len() - CONTEXT..]);
        let mut frames = (x.len() - WINDOW) / HOP + 1;
        let windows: Vec<f32> = (0..frames).flat_map(|i| x[i * HOP..i * HOP + WINDOW].iter().copied()).collect();
        let spectrum = self.basis.apply(&windows);
        let mut h: Vec<f32> = spectrum.chunks_exact(2 * BINS).flat_map(|r| (0..BINS).map(|k| r[k].hypot(r[BINS + k]))).collect();
        for (conv, stride) in &self.convs {
            let cin = conv.cin / 3;
            let t_out = (frames - 1) / stride + 1;
            let mut columns = vec![0f32; t_out * conv.cin];
            for (t, row) in columns.chunks_exact_mut(conv.cin).enumerate() {
                for tap in 0..3 {
                    if let Some(from) = (t * stride + tap).checked_sub(1).filter(|f| *f < frames) {
                        (0..cin).for_each(|c| row[c * 3 + tap] = h[from * cin + c]);
                    }
                }
            }
            h = conv.apply(&columns);
            h.iter_mut().for_each(|v| *v = v.max(0.0));
            frames = t_out;
        }
        self.lstm.step(&h[..HIDDEN], &mut state.h, &mut state.c);
        let last: Vec<f32> = state.h.iter().map(|v| v.max(0.0)).collect();
        sigmoid(self.out.apply(&last)[0])
    }

    pub fn flags(&self, pcm: &[f32], frame: usize, on: f32, off: f32) -> Vec<bool> {
        let (mut state, mut speaking, mut done) = (VadState::default(), false, 0);
        (1..=pcm.len() / frame)
            .map(|f| {
                while done + CHUNK <= f * frame {
                    let p = self.probability(&mut state, &pcm[done..done + CHUNK]);
                    speaking = p > on || (speaking && p > off);
                    done += CHUNK;
                }
                speaking
            })
            .collect()
    }
}
