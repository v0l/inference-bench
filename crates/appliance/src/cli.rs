use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use inference_bench_appliance::esp;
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
    #[command(about = "Write a GPT boot disk image holding one empty FAT32 EFI system partition")]
    BootDisk {
        path: PathBuf,
        #[arg(long, default_value_t = 256)]
        size_mb: u64,
        #[arg(long, default_value = "ib-boot")]
        label: String,
    },
    #[command(
        about = "Put a UKI in a boot slot (EFI/Linux), keeping the good slot and removing the rest"
    )]
    Install {
        disk: PathBuf,
        uki: PathBuf,
        #[arg(
            long,
            help = "Boot it on trial with this many tries; the init marks it good after /health"
        )]
        tries: Option<u32>,
        #[arg(
            long,
            help = "Also install this boot loader (systemd-bootx64.efi) as EFI/BOOT/BOOTX64.EFI"
        )]
        loader: Option<PathBuf>,
    },
    #[command(about = "List the boot slots on a boot disk image")]
    Slots { disk: PathBuf },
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
        Command::BootDisk { path, size_mb, label } => {
            let guid = esp::create(&path, size_mb, &label)?;
            println!("esp_partuuid {guid}");
            Ok(())
        }
        Command::Install { disk, uki, tries, loader } => {
            let image = std::fs::read(&uki).with_context(|| uki.display().to_string())?;
            let loader = loader
                .map(|l| std::fs::read(&l).with_context(|| l.display().to_string()))
                .transpose()?;
            let plan = esp::install(&disk, &image, tries, loader.as_deref())?;
            println!("installed {}", plan.write);
            if let Some(k) = plan.keep {
                println!("kept {k}");
            }
            for r in plan.remove {
                println!("removed {r}");
            }
            Ok(())
        }
        Command::Slots { disk } => {
            for name in esp::list(&disk)? {
                println!("{name}");
            }
            Ok(())
        }
    }
}
