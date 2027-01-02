use anyhow::{Result, anyhow, ensure};
use kir::nest::{Scope, Tensor};
use kirlang::block::{Ints, Machine, Runner};
use kirlang::link::{Linked, link};
use std::collections::BTreeMap;
use std::sync::Arc;

pub const KERNEL_FILES: &[(&str, &str)] = include!(concat!(env!("OUT_DIR"), "/embedded_kernels.rs"));

pub type Numbers = Ints;
pub type Tables = BTreeMap<String, Vec<f64>>;
pub type Tensors = BTreeMap<String, Arc<Tensor>>;

pub struct Program {
    pub linked: Linked,
    pub kernels: BTreeMap<String, kir::Kernel>,
}

pub fn tensor(dims: &[usize], v: Vec<f32>) -> Result<Arc<Tensor>> {
    Tensor::new(dims, v).map(Arc::new).map_err(|e| anyhow!(e))
}

fn embedded(path: &str) -> Option<String> {
    let spec = path.strip_prefix("specs/").and_then(|name| crate::spec::EMBEDDED.iter().find(|(n, _)| *n == name));
    spec.or_else(|| KERNEL_FILES.iter().find(|(n, _)| *n == path)).map(|(_, t)| t.to_string())
}

impl Program {
    pub fn open(path: &str) -> Result<Program> {
        Program::link(path, &embedded)
    }

    pub fn link(path: &str, lookup: kirlang::link::Lookup) -> Result<Program> {
        let linked = link(path, lookup).map_err(|e| anyhow!(e))?;
        let build = |d: kirlang::Description| d.build(&kir::Target::sm_120(), &kirlang::Shape::new()).map(|k| (k.name.to_string(), k));
        let kernels = linked.kernels().and_then(|k| k.into_iter().map(build).collect()).map_err(|e| anyhow!("{path}: {e}"))?;
        Ok(Program { linked, kernels })
    }

    pub fn nest(&self, kernel: &str) -> Result<(&kir::Kernel, &kir::nest::Nest), String> {
        match self.kernels.get(kernel) {
            Some(k) => match &k.body {
                kir::Body::Nest(n) => Ok((k, n)),
                _ => Err(format!("kernel {kernel} is not a nest")),
            },
            None => Err(format!("kernel {kernel} was not built")),
        }
    }

    pub fn run(&self, block: &str, weights: &Tensors, given: &Tensors, numbers: &Numbers, tables: &Tables) -> Result<Tensors> {
        let mut host = Host { program: self, weights };
        Runner { linked: &self.linked, machine: &mut host }.run(block, given, numbers, tables).map_err(|e| anyhow!(e))
    }
}

struct Host<'a> {
    program: &'a Program,
    weights: &'a Tensors,
}

pub struct World<'a> {
    pub reads: &'a [(String, Arc<Tensor>)],
    pub symbols: &'a Numbers,
}

impl Scope for World<'_> {
    fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.reads.iter().find(|t| t.0 == name).map(|t| t.1.as_ref())
    }

    fn symbol(&self, name: &str) -> Option<f64> {
        self.symbols.get(name).copied()
    }
}

impl Machine for Host<'_> {
    type Buffer = Arc<Tensor>;

    fn weight(&self, name: &str) -> Option<Arc<Tensor>> {
        self.weights.get(name).cloned()
    }

    fn dims(&self, b: &Arc<Tensor>) -> Vec<usize> {
        b.dims.clone()
    }

    fn launch(&mut self, kernel: &str, reads: &[(String, Arc<Tensor>)], symbols: &Numbers) -> Result<Arc<Tensor>, String> {
        self.program.nest(kernel)?.1.run(&World { reads, symbols }).map(Arc::new)
    }
}

pub fn checkpoint_tensors(ck: &crate::weights::Checkpoint) -> Result<Tensors> {
    let names = ck.names_under("");
    ensure!(!names.is_empty(), "the checkpoint holds no tensors");
    names
        .into_iter()
        .map(|name| {
            let shape = ck.shape_of(&name)?;
            let t = tensor(&shape, ck.f32_values(&name, &shape)?)?;
            Ok((name, t))
        })
        .collect()
}
