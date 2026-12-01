use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use inference_bench_appliance::esp;
use inference_bench_appliance::image::{build, write};
use inference_bench_appliance::manifest::Manifest;
use inference_bench_appliance::resolve::Resolver;
use inference_bench_appliance::{disk, netboot};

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
    #[command(
        about = "Write a GPT disk with the UKI on its EFI system partition (raw, or qcow2 by extension)"
    )]
    Disk {
        uki: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, value_enum, help = "Default: qcow2 for .qcow2, else raw")]
        format: Option<DiskFormat>,
    },
    #[command(about = "Lay out a boot server root: the UKI and an iPXE script that chains it")]
    Netboot {
        uki: PathBuf,
        #[arg(long, help = "Folder to write inference-bench.efi and boot.ipxe into")]
        out: PathBuf,
        #[arg(long, help = "URL the boot server answers on, without the file name")]
        base_url: String,
        #[arg(
            long = "arg",
            value_name = "KEY=VALUE",
            help = "Command line word added to the UKI's own, replacing the same key, repeatable"
        )]
        args: Vec<String>,
    },
    #[command(about = "Make a self-signed boot server certificate and print its pin")]
    Cert {
        #[arg(long, required = true, help = "Host name or IP address, repeatable")]
        name: Vec<String>,
        #[arg(long)]
        out: PathBuf,
    },
    #[command(about = "Print the ib.config_pin value of a PEM certificate")]
    Pin { cert: PathBuf },
    #[command(about = "Serve a folder over HTTP, or HTTPS with --tls-cert and --tls-key")]
    Serve {
        #[arg(long)]
        root: PathBuf,
        #[arg(long, default_value = "0.0.0.0:8000")]
        bind: String,
        #[arg(long, requires = "tls_key")]
        tls_cert: Option<PathBuf>,
        #[arg(long, requires = "tls_cert")]
        tls_key: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum DiskFormat {
    Raw,
    Qcow2,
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
        Command::Disk { uki, out, format } => {
            let image = std::fs::read(&uki).with_context(|| uki.display().to_string())?;
            let raw = disk::raw(&image)?;
            let qcow = match format {
                Some(f) => matches!(f, DiskFormat::Qcow2),
                None => out.extension().is_some_and(|e| e == "qcow2"),
            };
            let bytes = if qcow { disk::qcow2(&raw) } else { raw.clone() };
            write(&out, &bytes)?;
            println!("disk_virtual_bytes {}", raw.len());
            println!("disk_file_bytes {}", bytes.len());
            println!("disk_format {}", if qcow { "qcow2" } else { "raw" });
            Ok(())
        }
        Command::Netboot { uki, out, base_url, args } => {
            let image = std::fs::read(&uki).with_context(|| uki.display().to_string())?;
            let cmdline = netboot::joined_cmdline(&netboot::uki_cmdline(&image)?, &args);
            let url = format!("{}/inference-bench.efi", base_url.trim_end_matches('/'));
            write(&out.join("inference-bench.efi"), &image)?;
            write(&out.join("boot.ipxe"), netboot::ipxe_script(&url, &cmdline)?.as_bytes())?;
            println!("uki_url {url}");
            println!("cmdline {cmdline}");
            Ok(())
        }
        Command::Cert { name, out } => {
            let (cert, key, pin) = netboot::self_signed(&name)?;
            write(&out.join("cert.pem"), cert.as_bytes())?;
            write(&out.join("key.pem"), key.as_bytes())?;
            std::fs::set_permissions(
                out.join("key.pem"),
                std::os::unix::fs::PermissionsExt::from_mode(0o600),
            )?;
            println!("{pin}");
            Ok(())
        }
        Command::Pin { cert } => {
            let pem = std::fs::read(&cert).with_context(|| cert.display().to_string())?;
            println!("{}", netboot::pin_of_pem(&pem)?);
            Ok(())
        }
        Command::Serve { root, bind, tls_cert, tls_key } => {
            netboot::check_root(&root)?;
            let tls = match (tls_cert, tls_key) {
                (Some(c), Some(k)) => Some(netboot::tls_config(&c, &k)?),
                _ => None,
            };
            let listener =
                std::net::TcpListener::bind(&bind).with_context(|| format!("bind {bind}"))?;
            eprintln!(
                "serving {} on {}://{}",
                root.display(),
                if tls.is_some() { "https" } else { "http" },
                listener.local_addr()?
            );
            netboot::serve(listener, root, tls)
        }
    }
}
