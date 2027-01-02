use crate::codegen::Module;
use crate::jit::Jit;
use crate::nest_program::{Program, Symbols, Tensors, World};
use anyhow::{Context, Result, anyhow};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use kir::cuda::{NEST_THREADS, NestSource, emit_nest};
use kir::nest::Tensor;
use std::collections::BTreeMap;
use std::sync::Arc;

pub struct CudaProgram {
    stream: Arc<CudaStream>,
    program: Program,
    kernels: Vec<(NestSource, CudaFunction)>,
    shapes: Tensors,
    weights: BTreeMap<String, CudaSlice<f32>>,
}

fn shape(t: &Tensor) -> Tensor {
    Tensor { dims: t.dims.clone(), v: Vec::new() }
}

pub fn module(program: &Program) -> Result<(Module, Vec<NestSource>)> {
    let sources: Vec<NestSource> = program.launches.iter().map(|l| emit_nest(&l.nest).map_err(|e| anyhow!("{:?}: {e}", l.nest.text))).collect::<Result<_>>()?;
    let unique: BTreeMap<&str, &NestSource> = sources.iter().map(|s| (s.name.as_str(), s)).collect();
    let source = kir::KirSource::join(unique.values().map(|s| &s.text), "\n");
    let kernels: Vec<&'static str> = unique.keys().map(|n| &*Box::leak(n.to_string().into_boxed_str())).collect();
    let kir_hash = kir::fnv_hash(&kernels.join(" "));
    Ok((Module { source, kernels, smem: BTreeMap::new(), arch_features: false, kir_hash }, sources))
}

impl CudaProgram {
    pub fn load(stream: &Arc<CudaStream>, jit: &Jit, program: &Program, weights: &Tensors) -> Result<CudaProgram> {
        let (module, sources) = module(program)?;
        let loaded = jit.load(&module)?;
        let kernels = sources.into_iter().map(|s| loaded.function(&s.name).map(|f| (s, f))).collect::<Result<_>>()?;
        let used: Vec<String> = program.reads().into_iter().filter(|b| weights.contains_key(b)).collect();
        Ok(CudaProgram {
            stream: stream.clone(),
            program: program.clone(),
            kernels,
            shapes: used.iter().map(|b| (b.clone(), shape(&weights[b]))).collect(),
            weights: used.iter().map(|b| Ok((b.clone(), stream.clone_htod(&weights[b].v)?))).collect::<Result<_>>()?,
        })
    }

    pub fn run(&self, inputs: &Tensors, symbols: &Symbols, want: &str) -> Result<Tensor> {
        let s = &self.stream;
        let mut shapes: Tensors = inputs.iter().map(|(k, t)| (k.clone(), shape(t))).collect();
        let mut live: BTreeMap<String, CudaSlice<f32>> = inputs.iter().map(|(k, t)| Ok((k.clone(), s.clone_htod(&t.v)?))).collect::<Result<_>>()?;
        for (l, (source, f)) in self.program.launches.iter().zip(&self.kernels) {
            let world = World { tensors: [&shapes, &self.shapes], symbols: [&l.symbols, symbols] };
            let bound = l.nest.bind(&world).map_err(|e| anyhow!(e))?;
            let (mut ints, mut floats) = source.arguments(&bound).map_err(|e| anyhow!(e))?;
            ints.push(0);
            floats.push(0.0);
            let dims = bound.out_dims.clone();
            let points = bound.points();
            drop(bound);
            let out = s.alloc_zeros::<f32>(dims.iter().product::<usize>().max(1))?;
            let (qi, gf) = (s.clone_htod(&ints)?, s.clone_htod(&floats)?);
            let buffers: Vec<u64> = source
                .buffers
                .iter()
                .map(|b| live.get(b).or_else(|| self.weights.get(b)).map(|d| d.device_ptr(s).0).with_context(|| format!("{b} is not on the device")))
                .collect::<Result<_>>()?;
            let (op, qp, gp) = (out.device_ptr(s).0, qi.device_ptr(s).0, gf.device_ptr(s).0);
            let mut b = s.launch_builder(f);
            buffers.iter().for_each(|p| {
                b.arg(p);
            });
            b.arg(&op).arg(&qp).arg(&gp);
            let grid = points.div_ceil(NEST_THREADS as usize).max(1) as u32;
            unsafe { b.launch(LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (NEST_THREADS, 1, 1), shared_mem_bytes: 0 }) }?;
            shapes.insert(l.nest.out.buf.clone(), Tensor { dims, v: Vec::new() });
            live.insert(l.nest.out.buf.clone(), out);
        }
        let v = s.clone_dtoh(live.get(want).with_context(|| format!("the program writes no {want}"))?)?;
        Tensor::new(&shapes[want].dims, v).map_err(|e| anyhow!(e))
    }
}
