use anyhow::{Context, Result};
use clap::{Args, Subcommand, ValueEnum};
use specrt::{jit, kir_ab, kir_build};
use std::io::Write;
use std::path::PathBuf;

#[derive(Subcommand)]
pub enum KirCmd {
    #[command(about = "Compile a .kir file as the engine would: source text, PTX or cubin. Errors print as FILE:LINE:COL, exit code 1")]
    Compile(CompileArgs),
    #[command(about = "Time two builds of one kernel paired on the same random inputs and compare their outputs bit for bit. Exit 3: outputs differ, 4: new is slower than the old against old spread")]
    Ab(AbArgs),
}

#[derive(Clone, Copy, ValueEnum)]
pub enum EmitKind {
    Text,
    Ptx,
    Cubin,
}

#[derive(Args)]
pub struct CompileArgs {
    file: PathBuf,
    #[arg(long, default_value = "sm_120", help = "sm_120, sm_80, wgsl, wgsl-nosubgroups, gfx1152, gfx1100, apple7 or apple10")]
    target: String,
    #[arg(long = "set", help = "A model symbol the kernel names, NAME=VALUE (a number or a word); repeat for each")]
    sets: Vec<String>,
    #[arg(short = 'o', long = "out", help = "Where to write; text and PTX print without it, a cubin goes to FILE.cubin in this directory")]
    out: Option<PathBuf>,
    #[arg(long, value_enum, help = "Default: cubin for CUDA targets, text for the others")]
    emit: Option<EmitKind>,
}

#[derive(Args)]
pub struct AbArgs {
    old: PathBuf,
    new: PathBuf,
    #[arg(long, help = "The kernel to run; needed when a file holds more than one")]
    kernel: Option<String>,
    #[arg(long, help = "CUDA target for .kir files; the card's own by default")]
    target: Option<String>,
    #[arg(long = "set", help = "As for compile")]
    sets: Vec<String>,
    #[arg(
        long = "arg",
        required = true,
        help = "One per kernel parameter, in order: in:TYPE:LEN[:MOD], out:TYPE:LEN, inout:TYPE:LEN[:MOD], file:TYPE:PATH (raw little endian values) or val:TYPE:NUMBER. Integer inputs are random below MOD (256)"
    )]
    args: Vec<String>,
    #[arg(long, value_delimiter = ',', default_value = "1", help = "Blocks, X[,Y[,Z]]")]
    grid: Vec<u32>,
    #[arg(long, value_delimiter = ',', help = "Threads per block, X[,Y[,Z]]; from the .kir file by default")]
    block: Vec<u32>,
    #[arg(long, help = "Dynamic shared memory in bytes; from the .kir file by default")]
    smem: Option<u32>,
    #[arg(long, default_value_t = 20, help = "Timed rounds, after one warm up round")]
    rounds: usize,
    #[arg(long, default_value_t = 100, help = "Launches per timed sample")]
    reps: usize,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long, default_value_t = 0, help = "CUDA device index among the visible ones")]
    device: usize,
}

fn three(v: &[u32], what: &str) -> Result<[u32; 3]> {
    anyhow::ensure!((1..=3).contains(&v.len()) && v.iter().all(|n| *n > 0), "--{what} takes X[,Y[,Z]], all above 0");
    Ok([v[0], v.get(1).copied().unwrap_or(1), v.get(2).copied().unwrap_or(1)])
}

pub fn run(cmd: &KirCmd) -> Result<()> {
    match cmd {
        KirCmd::Compile(a) => compile(a),
        KirCmd::Ab(a) => ab(a),
    }
}

fn compile(a: &CompileArgs) -> Result<()> {
    let started = std::time::Instant::now();
    let path = a.file.display().to_string();
    let built = kir_build::source(&path, &a.target, &a.sets)?;
    let emit = match a.emit {
        Some(EmitKind::Text) => kir_build::Emit::Text,
        Some(EmitKind::Ptx) => kir_build::Emit::Ptx,
        Some(EmitKind::Cubin) => kir_build::Emit::Cubin,
        None if built.sm.is_some() => kir_build::Emit::Cubin,
        None => kir_build::Emit::Text,
    };
    let bytes = built.output(emit, jit::default_compile_jobs())?;
    let out = a.out.clone().or_else(|| (emit == kir_build::Emit::Cubin).then(|| PathBuf::from(a.file.file_stem().unwrap_or_default()).with_extension(emit.extension(built.language))));
    match out {
        Some(out) => {
            std::fs::write(&out, &bytes).with_context(|| out.display().to_string())?;
            let kernels: Vec<&str> = built.kernels.iter().map(|k| k.name).collect();
            println!("wrote    {} ({} bytes)", out.display(), bytes.len());
            println!("kernels  {}", kernels.join(", "));
            println!("target   {}", a.target);
            println!("options  {}", built.options.join(" "));
        }
        None => std::io::stdout().write_all(&bytes)?,
    }
    tracing::info!(file = %path, target = %a.target, bytes = bytes.len(), secs = started.elapsed().as_secs_f64(), "kir compile");
    Ok(())
}

fn ab(a: &AbArgs) -> Result<()> {
    let started = std::time::Instant::now();
    let request = kir_ab::Request {
        old: a.old.display().to_string(),
        new: a.new.display().to_string(),
        kernel: a.kernel.clone(),
        target: a.target.clone(),
        sets: a.sets.clone(),
        args: a.args.iter().map(|s| kir_ab::parse_arg(s)).collect::<Result<_>>()?,
        grid: three(&a.grid, "grid")?,
        block: if a.block.is_empty() { None } else { Some(three(&a.block, "block")?) },
        smem: a.smem,
        rounds: a.rounds,
        reps: a.reps,
        seed: a.seed,
        device: a.device,
    };
    let report = kir_ab::run(&request)?;
    print!("{report}");
    tracing::info!(old = %request.old, new = %request.new, kernel = %report.kernel, exit = report.exit_code(), secs = started.elapsed().as_secs_f64(), "kir ab");
    if report.exit_code() != kir_ab::SAME {
        std::process::exit(report.exit_code());
    }
    Ok(())
}
