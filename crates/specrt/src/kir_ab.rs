use crate::{jit, kir_build};
use anyhow::{Context, Result, anyhow, bail};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, LaunchConfig, PushKernelArg, sys};
use cudarc::nvrtc::Ptx;
use half::{bf16, f16};
use std::fmt;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Type {
    F32,
    Bf16,
    F16,
    U8,
    I32,
    U32,
    I8,
    U64,
    F64,
}

impl Type {
    fn parse(s: &str) -> Result<Type> {
        Ok(match s {
            "f32" => Type::F32,
            "bf16" => Type::Bf16,
            "f16" => Type::F16,
            "u8" => Type::U8,
            "i32" => Type::I32,
            "u32" => Type::U32,
            "i8" => Type::I8,
            "u64" => Type::U64,
            "f64" => Type::F64,
            _ => bail!("unknown type {s}: f32, bf16, f16, f64, u8, i8, i32, u32 or u64"),
        })
    }

    pub fn bytes(self) -> usize {
        match self {
            Type::U8 | Type::I8 => 1,
            Type::Bf16 | Type::F16 => 2,
            Type::F32 | Type::I32 | Type::U32 => 4,
            Type::U64 | Type::F64 => 8,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Arg {
    Buffer { ty: Type, len: usize, random: Option<u32>, compare: bool },
    File { bytes: Vec<u8> },
    F32(f32),
    I32(i32),
    U32(u32),
    U64(u64),
}

pub fn parse_arg(s: &str) -> Result<Arg> {
    let usage = || anyhow!("--arg {s:?} is not in:TYPE:LEN[:MOD], out:TYPE:LEN, inout:TYPE:LEN[:MOD], file:TYPE:PATH or val:TYPE:NUMBER");
    if let Some((ty, path)) = s.strip_prefix("file:").and_then(|r| r.split_once(':')) {
        let bytes = std::fs::read(path).with_context(|| path.to_string())?;
        let each = Type::parse(ty)?.bytes();
        if bytes.is_empty() || !bytes.len().is_multiple_of(each) {
            bail!("--arg {s:?}: {} bytes are not whole {ty} values", bytes.len());
        }
        return Ok(Arg::File { bytes });
    }
    let parts: Vec<&str> = s.split(':').collect();
    let (kind, ty) = (parts.first().ok_or_else(usage)?, Type::parse(parts.get(1).ok_or_else(usage)?)?);
    let third = parts.get(2).ok_or_else(usage)?;
    if *kind == "val" {
        let value = match ty {
            Type::F32 => Arg::F32(third.parse()?),
            Type::I32 => Arg::I32(third.parse()?),
            Type::U32 => Arg::U32(third.parse()?),
            Type::U64 => Arg::U64(third.parse()?),
            _ => bail!("--arg {s:?}: a value is f32, i32, u32 or u64"),
        };
        return if parts.len() == 3 { Ok(value) } else { Err(usage()) };
    }
    let len: usize = third.parse().map_err(|_| usage())?;
    let bound = match parts.get(3) {
        Some(m) => m.parse::<u32>().ok().filter(|m| *m > 0).ok_or_else(usage)?,
        None => 256,
    };
    let (random, compare, most) = match *kind {
        "in" => (Some(bound), false, 4),
        "inout" => (Some(bound), true, 4),
        "out" => (None, true, 3),
        _ => return Err(usage()),
    };
    if len == 0 || parts.len() > most {
        return Err(usage());
    }
    Ok(Arg::Buffer { ty, len, random, compare })
}

pub fn random_bytes(ty: Type, len: usize, bound: u32, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut next = move || {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    };
    let mut out = Vec::with_capacity(len * ty.bytes());
    for _ in 0..len {
        let r = next();
        let unit = (r >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        let int = (r % u64::from(bound)) as u32;
        match ty {
            Type::F32 => out.extend(unit.to_le_bytes()),
            Type::Bf16 => out.extend(bf16::from_f32(unit).to_le_bytes()),
            Type::F16 => out.extend(f16::from_f32(unit).to_le_bytes()),
            Type::U8 | Type::I8 => out.push(int as u8),
            Type::I32 | Type::U32 => out.extend(int.to_le_bytes()),
            Type::U64 => out.extend(u64::from(int).to_le_bytes()),
            Type::F64 => out.extend(f64::from(unit).to_le_bytes()),
        }
    }
    out
}

fn quantile(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let at = q * (v.len() - 1) as f64;
    let (low, high) = (v[at.floor() as usize], v[at.ceil() as usize]);
    low + (high - low) * at.fract()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Timing {
    pub old_us: f64,
    pub new_us: f64,
    pub again_us: f64,
    pub control_low: f64,
    pub control_high: f64,
    pub change: f64,
}

impl Timing {
    pub fn of(old: &[f64], new: &[f64], again: &[f64]) -> Timing {
        let ratio = |a: &[f64]| a.iter().zip(old).map(|(a, o)| a / o - 1.0).collect::<Vec<_>>();
        let control = ratio(again);
        Timing {
            old_us: quantile(old, 0.5),
            new_us: quantile(new, 0.5),
            again_us: quantile(again, 0.5),
            control_low: quantile(&control, 0.1),
            control_high: quantile(&control, 0.9),
            change: quantile(&ratio(new), 0.5),
        }
    }

    pub fn slower(&self) -> bool {
        self.change > self.control_high.max(0.0)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub kernel: String,
    pub compared: usize,
    pub differing: Vec<(usize, usize)>,
    pub unstable: Vec<(usize, usize)>,
    pub timing: Timing,
}

pub const SAME: i32 = 0;
pub const OUTPUTS_DIFFER: i32 = 3;
pub const SLOWER: i32 = 4;

impl Report {
    pub fn exit_code(&self) -> i32 {
        if !self.differing.is_empty() || !self.unstable.is_empty() {
            OUTPUTS_DIFFER
        } else if self.timing.slower() {
            SLOWER
        } else {
            SAME
        }
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let t = &self.timing;
        writeln!(f, "kernel   {}", self.kernel)?;
        for (arg, bytes) in &self.unstable {
            writeln!(f, "outputs  old differs from itself in argument {arg}: {bytes} bytes")?;
        }
        for (arg, bytes) in &self.differing {
            writeln!(f, "outputs  differ in argument {arg}: {bytes} bytes")?;
        }
        if self.differing.is_empty() && self.unstable.is_empty() {
            writeln!(f, "outputs  the same bits in {} argument(s)", self.compared)?;
        }
        writeln!(f, "old      {:.3} us", t.old_us)?;
        writeln!(f, "new      {:.3} us  ({:+.2}% paired)", t.new_us, t.change * 100.0)?;
        writeln!(f, "old/old  {:.3} us  (spread {:+.2}% to {:+.2}%, 10th to 90th percentile)", t.again_us, t.control_low * 100.0, t.control_high * 100.0)?;
        writeln!(f, "verdict  {}", if t.slower() { "new is slower than the old against old spread" } else { "new is not slower than the old against old spread" })
    }
}

#[derive(Clone, Debug)]
pub struct Request {
    pub old: String,
    pub new: String,
    pub kernel: Option<String>,
    pub target: Option<String>,
    pub sets: Vec<String>,
    pub args: Vec<Arg>,
    pub grid: [u32; 3],
    pub block: Option<[u32; 3]>,
    pub smem: Option<u32>,
    pub rounds: usize,
    pub reps: usize,
    pub seed: u64,
    pub device: usize,
}

struct Side {
    binary: Vec<u8>,
    built: Vec<kir::Kernel>,
}

fn side(path: &str, target: &str, sets: &[String]) -> Result<Side> {
    if path.ends_with(".kir") {
        let built = kir_build::source(path, target, sets)?;
        let binary = built.output(kir_build::Emit::Cubin, jit::default_compile_jobs())?;
        return Ok(Side { binary, built: built.kernels });
    }
    if !path.ends_with(".cubin") && !path.ends_with(".ptx") {
        bail!("{path}: give a .kir file, or a .cubin or .ptx made with `kir compile`");
    }
    Ok(Side { binary: std::fs::read(path).with_context(|| path.to_string())?, built: Vec::new() })
}

fn load(ctx: &Arc<CudaContext>, path: &str, binary: &[u8], kernel: &str, smem: u32) -> Result<CudaFunction> {
    let image = if path.ends_with(".ptx") { Ptx::from_src(std::str::from_utf8(binary)?) } else { Ptx::from_binary(binary.to_vec()) };
    let f = ctx.load_module(image)?.load_function(kernel).with_context(|| format!("{path} has no kernel {kernel}"))?;
    jit::set_smem(&f, smem)?;
    Ok(f)
}

pub fn run(request: &Request) -> Result<Report> {
    if request.rounds == 0 || request.reps == 0 {
        bail!("--rounds and --reps are at least 1");
    }
    let ctx = CudaContext::new(request.device)?;
    let target = match &request.target {
        Some(t) => t.clone(),
        None => {
            let (major, minor) = ctx.compute_capability()?;
            format!("sm_{major}{minor}")
        }
    };
    let old = side(&request.old, &target, &request.sets)?;
    let new = side(&request.new, &target, &request.sets)?;
    let described: Vec<&kir::Kernel> = new.built.iter().chain(&old.built).collect();
    let name = match (&request.kernel, described.first()) {
        (Some(n), _) => n.clone(),
        (None, Some(k)) if new.built.len() <= 1 && old.built.len() <= 1 => k.name.to_string(),
        _ => bail!("name the kernel with --kernel"),
    };
    let kernel = described.iter().find(|k| k.name == name);
    let block = match request.block.or_else(|| kernel.map(|k| [k.threads, 1, 1])) {
        Some(b) => b,
        None => bail!("neither file says how many threads {name} takes: give --block"),
    };
    let smem = request.smem.or_else(|| kernel.map(|k| k.smem_bytes)).unwrap_or(0);
    let functions = [load(&ctx, &request.old, &old.binary, &name, smem)?, load(&ctx, &request.new, &new.binary, &name, smem)?];

    let stream = ctx.default_stream();
    let inputs: Vec<Vec<u8>> = request
        .args
        .iter()
        .enumerate()
        .map(|(i, a)| match a {
            Arg::Buffer { ty, len, random: Some(bound), .. } => random_bytes(*ty, *len, *bound, request.seed.wrapping_add(i as u64)),
            Arg::Buffer { ty, len, .. } => vec![0u8; ty.bytes() * len],
            Arg::File { bytes } => bytes.clone(),
            Arg::F32(_) | Arg::I32(_) | Arg::U32(_) | Arg::U64(_) => Vec::new(),
        })
        .collect();
    let mut buffers: Vec<Option<CudaSlice<u8>>> =
        request.args.iter().zip(&inputs).map(|(a, bytes)| matches!(a, Arg::Buffer { .. } | Arg::File { .. }).then(|| stream.clone_htod(bytes)).transpose()).collect::<Result<_, _>>()?;
    let config = LaunchConfig { grid_dim: (request.grid[0], request.grid[1], request.grid[2]), block_dim: (block[0], block[1], block[2]), shared_mem_bytes: smem };
    let launch = |f: &CudaFunction, buffers: &[Option<CudaSlice<u8>>]| -> Result<()> {
        let mut builder = stream.launch_builder(f);
        for (arg, buffer) in request.args.iter().zip(buffers) {
            match (arg, buffer) {
                (Arg::Buffer { .. } | Arg::File { .. }, Some(slice)) => _ = builder.arg(slice),
                (Arg::F32(v), _) => _ = builder.arg(v),
                (Arg::I32(v), _) => _ = builder.arg(v),
                (Arg::U32(v), _) => _ = builder.arg(v),
                (Arg::U64(v), _) => _ = builder.arg(v),
                (Arg::Buffer { .. } | Arg::File { .. }, None) => bail!("a buffer argument has no buffer"),
            }
        }
        unsafe { builder.launch(config) }?;
        Ok(())
    };

    let compared: Vec<usize> = (0..request.args.len()).filter(|&i| matches!(request.args[i], Arg::Buffer { compare: true, .. })).collect();
    if compared.is_empty() {
        bail!("no --arg is out or inout, so there is nothing to compare");
    }
    let mut outputs = |f: &CudaFunction| -> Result<Vec<Vec<u8>>> {
        for (bytes, buffer) in inputs.iter().zip(buffers.iter_mut()) {
            if let Some(buffer) = buffer {
                stream.memcpy_htod(bytes, buffer)?;
            }
        }
        launch(f, &buffers)?;
        stream.synchronize()?;
        compared.iter().map(|&i| Ok(stream.clone_dtoh(buffers[i].as_ref().context("a compared argument has no buffer")?)?)).collect()
    };
    let differences = |a: &[Vec<u8>], b: &[Vec<u8>]| -> Vec<(usize, usize)> {
        compared.iter().zip(a.iter().zip(b)).map(|(&arg, (a, b))| (arg, a.iter().zip(b).filter(|(x, y)| x != y).count())).filter(|(_, n)| *n > 0).collect()
    };
    let first = outputs(&functions[0])?;
    let unstable = differences(&first, &outputs(&functions[0])?);
    let differing = differences(&first, &outputs(&functions[1])?);

    let order = [0usize, 1, 0];
    let mut samples: [Vec<f64>; 3] = Default::default();
    for round in 0..=request.rounds {
        for slot in 0..order.len() {
            let which = (slot + round) % order.len();
            let f = &functions[order[which]];
            launch(f, &buffers)?;
            let start = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            let end = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            start.record(&stream)?;
            for _ in 0..request.reps {
                launch(f, &buffers)?;
            }
            end.record(&stream)?;
            end.synchronize()?;
            if round > 0 {
                samples[which].push(f64::from(start.elapsed_ms(&end)?) * 1000.0 / request.reps as f64);
            }
        }
    }
    let [old_us, new_us, again_us] = samples;
    Ok(Report { kernel: name, compared: compared.len(), differing, unstable, timing: Timing::of(&old_us, &new_us, &again_us) })
}
