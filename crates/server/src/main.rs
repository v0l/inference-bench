use clap::Parser;
use inference_bench_core::logging::LogArgs;
use inference_bench_server::cli::ServeArgs;

#[derive(Parser)]
#[command(name = "inference-bench-server", about = "Headless OpenAI-compatible inference server", version)]
struct Cli {
    #[command(flatten)]
    log: LogArgs,
    #[command(flatten)]
    serve: ServeArgs,
}

fn main() -> anyhow::Result<()> {
    #[cfg(all(feature = "driver-host", target_os = "linux"))]
    if std::process::id() == 1 {
        inference_bench_server::driver_host::run();
    }
    inference_bench_core::child::run_if_engine_child();
    let cli = Cli::parse();
    cli.serve.run(&cli.log)
}
