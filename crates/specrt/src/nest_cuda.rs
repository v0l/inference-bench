use crate::codegen::Module;
use crate::jit::Jit;
use crate::nest_program::{Numbers, Program, Tables, Tensors, World};
use anyhow::{Result, anyhow};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use kir::nest::Tensor;
use kirlang::block::{Machine, Runner};
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Clone)]
pub struct Held {
    shape: Arc<Tensor>,
    data: Arc<CudaSlice<f32>>,
}

pub struct CudaProgram {
    stream: Arc<CudaStream>,
    functions: BTreeMap<String, CudaFunction>,
    weights: BTreeMap<String, Held>,
}

struct Device<'a> {
    program: &'a Program,
    on: &'a CudaProgram,
}

pub fn module(program: &Program) -> Result<Module> {
    let sources: Vec<kir::KirSource> = program.kernels.values().map(|k| kir::cuda::emit_module(std::slice::from_ref(k))).collect::<Result<_, _>>().map_err(|e| anyhow!(e))?;
    let kernels: Vec<&'static str> = program.kernels.values().map(|k| k.name).collect();
    Ok(Module { source: kir::KirSource::join(&sources, "\n"), kernels, smem: BTreeMap::new(), arch_features: false, kir_hash: program.linked.hash() })
}

fn held(stream: &Arc<CudaStream>, t: &Tensor) -> Result<Held> {
    Ok(Held { shape: Arc::new(Tensor { dims: t.dims.clone(), v: Vec::new() }), data: Arc::new(stream.clone_htod(&t.v)?) })
}

impl CudaProgram {
    pub fn load(stream: &Arc<CudaStream>, jit: &Jit, program: &Program, weights: &Tensors) -> Result<CudaProgram> {
        let loaded = jit.load(&module(program)?)?;
        let functions = program.kernels.keys().map(|n| Ok((n.clone(), loaded.function(n)?))).collect::<Result<_>>()?;
        let weights = weights.iter().map(|(n, t)| Ok((n.clone(), held(stream, t)?))).collect::<Result<_>>()?;
        Ok(CudaProgram { stream: stream.clone(), functions, weights })
    }

    pub fn run(&self, program: &Program, block: &str, given: &Tensors, numbers: &Numbers, tables: &Tables) -> Result<BTreeMap<String, Held>> {
        let given = given.iter().map(|(n, t)| Ok((n.clone(), held(&self.stream, t)?))).collect::<Result<_>>()?;
        let mut device = Device { program, on: self };
        Runner { linked: &program.linked, machine: &mut device }.run(block, &given, numbers, tables).map_err(|e| anyhow!(e))
    }

    pub fn read(&self, b: &Held) -> Result<Tensor> {
        Tensor::new(&b.shape.dims, self.stream.clone_dtoh(b.data.as_ref())?).map_err(|e| anyhow!(e))
    }
}

impl Device<'_> {
    fn start(&self, kernel: &str, reads: &[(String, Held)], symbols: &Numbers) -> Result<Held> {
        let s = &self.on.stream;
        let (k, nest) = self.program.nest(kernel).map_err(|e| anyhow!(e))?;
        let shapes: Vec<(String, Arc<Tensor>)> = reads.iter().map(|(n, b)| (n.clone(), b.shape.clone())).collect();
        let world = World { reads: &shapes, symbols };
        let bound = nest.bind(&world).map_err(|e| anyhow!(e))?;
        let (mut ints, mut floats) = nest.launch_values(&k.params, &bound).map_err(|e| anyhow!(e))?;
        ints.push(0);
        floats.push(0.0);
        let (dims, points) = (bound.out_dims.clone(), bound.points());
        let out = s.alloc_zeros::<f32>(dims.iter().product::<usize>().max(1))?;
        let (qi, gf) = (s.clone_htod(&ints)?, s.clone_htod(&floats)?);
        let inputs: Vec<u64> = reads.iter().map(|(_, b)| b.data.device_ptr(s).0).collect();
        let (op, qp, gp) = (out.device_ptr(s).0, qi.device_ptr(s).0, gf.device_ptr(s).0);
        let mut b = s.launch_builder(&self.on.functions[kernel]);
        inputs.iter().for_each(|p| {
            b.arg(p);
        });
        b.arg(&op).arg(&qp).arg(&gp);
        let grid = points.div_ceil(k.threads as usize).max(1) as u32;
        unsafe { b.launch(LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (k.threads, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(Held { shape: Arc::new(Tensor { dims, v: Vec::new() }), data: Arc::new(out) })
    }
}

impl Machine for Device<'_> {
    type Buffer = Held;

    fn weight(&self, name: &str) -> Option<Held> {
        self.on.weights.get(name).cloned()
    }

    fn dims(&self, b: &Held) -> Vec<usize> {
        b.shape.dims.clone()
    }

    fn launch(&mut self, kernel: &str, reads: &[(String, Held)], symbols: &Numbers) -> Result<Held, String> {
        self.start(kernel, reads, symbols).map_err(|e| format!("{kernel}: {e:#}"))
    }
}
