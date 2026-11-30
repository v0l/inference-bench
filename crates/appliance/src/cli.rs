use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use inference_bench_appliance::image::build;
use inference_bench_appliance::manifest::Manifest;
use inference_bench_appliance::resolve::Resolver;

#[derive(Parser)]
#[command(
    name = "appliance",
    about = "Build the inference-bench appliance image (initramfs and UKI) from a manifest",
    version
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Build {
        manifest: PathBuf,
        #[arg(
            long = "var",
            value_name = "KEY=VALUE",
            help = "Fill {{KEY}} in the manifest, repeatable"
        )]
        vars: Vec<String>,
    },
}

pub fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Build { manifest, vars } => {
            let mut map = BTreeMap::new();
            for v in vars {
                let Some((k, val)) = v.split_once('=') else {
                    bail!("--var {v}: expected KEY=VALUE")
                };
                map.insert(k.to_string(), val.to_string());
            }
            let m = Manifest::load(&manifest, &map)?;
            let base = std::env::current_dir()?;
            let r = build(&m, &base, &Resolver::host())?;
            println!("kernel {}", r.kernel.display());
            println!("files {}", r.files);
            println!("unpacked_bytes {}", r.unpacked);
            println!("initramfs_bytes {}", r.initramfs);
            if let Some(u) = r.uki {
                println!("uki_bytes {u}");
            }
            for l in &r.libs {
                println!("lib {l}");
            }
            for m in &r.modules {
                println!("module {m}");
            }
            Ok(())
        }
    }
}
