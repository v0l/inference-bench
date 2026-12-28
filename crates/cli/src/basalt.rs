use anyhow::{Context, Result};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use specrt::basalt::{ExpertLayout, Pack, expert_type_name};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct BasaltArgs {
    #[arg(help = "A .basalt file, or part 1 (NAME-01.basalt) of a pack in parts")]
    file: PathBuf,
    #[arg(long, help = "Read every section and check it against its SHA-256; exit 1 when one differs")]
    verify: bool,
    #[arg(long, help = "Also print the token ids the pack's own tokenizer gives this text")]
    encode: Option<String>,
    #[arg(long, help = "Also print what the engine builds from the pack: architecture, dims, layers and experts")]
    spec: bool,
    #[arg(long, value_name = "LAYER:EXPERT", value_parser = expert_at, help = "Also decode one STQ PAIR1 routed expert on the CPU and print the rate, size and SHA-256 of its three matrices")]
    expert: Option<(usize, usize)>,
    #[arg(long, help = "Print the report as JSON")]
    json: bool,
}

fn expert_at(at: &str) -> Result<(usize, usize), String> {
    let parsed = at.split_once(':').and_then(|(l, e)| Some((l.parse().ok()?, e.parse().ok()?)));
    parsed.ok_or_else(|| format!("{at:?} is not LAYER:EXPERT"))
}

fn decoded_expert(pack: &Pack, (layer, expert): (usize, usize)) -> Result<Value> {
    let layout = pack.expert_layout()?.context("the pack has no routed experts")?;
    let found = layout.experts.iter().find(|e| (e.layer, e.expert) == (layer, expert)).with_context(|| format!("the pack has no expert {expert} in layer {layer}"))?;
    let started = std::time::Instant::now();
    let decoded = pack.pair1_expert(found)?;
    let matrices: Vec<Value> = [("gate", &decoded.gate), ("up", &decoded.up), ("down", &decoded.down)]
        .into_iter()
        .map(|(role, linear)| {
            let inner: Vec<u8> = linear.inner().iter().flat_map(|h| h.to_le_bytes()).collect();
            let weight = linear.weight();
            json!({
                "role": role,
                "bits": linear.trellis.bits(),
                "k": linear.shape.k(),
                "n": linear.shape.n(),
                "inner_sha256": Sha256::digest(&inner).iter().map(|b| format!("{b:02x}")).collect::<String>(),
                "absmax": weight.iter().fold(0f32, |m, w| m.max(w.abs())),
                "rms": (weight.iter().map(|&w| f64::from(w) * f64::from(w)).sum::<f64>() / weight.len() as f64).sqrt(),
            })
        })
        .collect();
    tracing::info!(layer, expert, ms = started.elapsed().as_millis() as u64, "basalt: decoded a PAIR1 expert on the CPU");
    Ok(json!({"layer": layer, "expert": expert, "bytes": found.bytes, "matrices": matrices}))
}

fn expert_types(layout: &ExpertLayout) -> BTreeMap<(u32, u32, u32), (usize, u64)> {
    let mut by = BTreeMap::new();
    for e in &layout.experts {
        let entry = by.entry((e.gate_up, e.up, e.down)).or_insert((0usize, 0u64));
        entry.0 += 1;
        entry.1 += e.bytes;
    }
    by
}

fn report(pack: &Pack, verify: bool) -> Result<Value> {
    let mut sections = Vec::new();
    for s in pack.sections() {
        let mut row = json!({"name": s.name, "part": s.part + 1, "offset": s.offset, "bytes": s.bytes});
        if verify {
            row["sha256_ok"] = json!(pack.verify(&s.name)?);
        }
        sections.push(row);
    }
    let mut tensors: Vec<Value> = pack.tensors().iter().map(|t| json!({"section": t.section, "name": t.name, "type": t.kind.name(), "shape": t.shape, "bytes": t.bytes})).collect();
    for s in pack.sections().iter().filter(|s| s.name != "gguf" && pack.section(&s.name).is_ok_and(|b| b.starts_with(b"GGUF"))) {
        let gguf = pack.gguf(&s.name)?;
        let mut names: Vec<_> = gguf.tensors.values().collect();
        names.sort_by_key(|t| t.offset);
        tensors.extend(names.iter().map(|t| json!({"section": s.name, "name": t.name, "type": t.kind.name(), "shape": t.shape, "bytes": t.bytes})));
    }
    let experts = pack.expert_layout()?.map(|layout| {
        let types: Vec<Value> = expert_types(&layout).iter().map(|(&(gate, up, down), &(count, bytes))| json!({"gate_type": gate, "gate": expert_type_name(gate), "up_type": up, "down_type": down, "down": expert_type_name(down), "experts": count, "bytes": bytes})).collect();
        json!({"layout_version": layout.version, "experts": layout.experts.len(), "experts_per_layer": layout.experts_per_layer, "types": types})
    });
    Ok(json!({
        "name": pack.name(),
        "version": pack.version,
        "parts": pack.parts().iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
        "arch": pack.meta()["arch"],
        "engram": {"type": pack.meta()["engram"]["type"], "rows": pack.meta()["engram"]["rows"], "row_bytes": pack.meta()["engram"]["row_bytes"]},
        "sections": sections,
        "experts": experts,
        "tensors": tensors,
    }))
}

fn text(report: &Value) -> String {
    let string = |v: &Value| v.as_str().map_or_else(|| v.to_string(), str::to_string);
    let mut out = format!(
        "{}  basalt version {}  arch {}  {} part(s)\nengram: {} {} rows of {} bytes\n\nsections\n",
        string(&report["name"]),
        report["version"],
        string(&report["arch"]),
        report["parts"].as_array().map_or(0, Vec::len),
        string(&report["engram"]["type"]),
        report["engram"]["rows"],
        report["engram"]["row_bytes"],
    );
    for s in report["sections"].as_array().into_iter().flatten() {
        let check = match s["sha256_ok"].as_bool() {
            Some(true) => "  sha256 ok",
            Some(false) => "  SHA256 MISMATCH",
            None => "",
        };
        out += &format!("  {:<30} part {}  offset {:>13}  bytes {:>13}{check}\n", string(&s["name"]), s["part"], s["offset"], s["bytes"]);
    }
    let experts = &report["experts"];
    if !experts.is_null() {
        out += &format!("\nexperts (layout v{}, {} of them, {} per layer)\n", experts["layout_version"], experts["experts"], experts["experts_per_layer"]);
        for t in experts["types"].as_array().into_iter().flatten() {
            out += &format!(
                "  gate {} ({}) up {} down {} ({})  {:>6} experts  {:>13} bytes\n",
                t["gate_type"],
                string(&t["gate"]),
                t["up_type"],
                t["down_type"],
                string(&t["down"]),
                t["experts"],
                t["bytes"]
            );
        }
    }
    let tensors = report["tensors"].as_array().map(Vec::as_slice).unwrap_or_default();
    out += &format!("\ntensors ({})\n", tensors.len());
    for t in tensors {
        out += &format!("  {:<14} {:<42} {:<8} {:<20} {}\n", string(&t["section"]), string(&t["name"]), string(&t["type"]), t["shape"].to_string(), t["bytes"]);
    }
    out
}

fn spec_report(file: &std::path::Path) -> Result<Value> {
    let spec = specrt::engine::resolve_spec(&file.display().to_string())?;
    let prelude = spec.prelude.as_ref().map(|p| json!({"layers": p.layers, "token_map": p.token_map.as_ref().map(|t| t.size), "params": p.params}));
    Ok(json!({
        "name": spec.name,
        "dims": {"hidden": spec.dims.hidden, "vocab": spec.dims.vocab},
        "layers": spec.layers.count,
        "heads": spec.attention.heads,
        "head_dim": spec.attention.head_dim,
        "moe": spec.moe.as_ref().map(|m| json!({"experts": m.experts, "active": m.active, "intermediate": m.expert_intermediate})),
        "prelude": prelude,
    }))
}

fn token_ids(pack: &Pack, text: &str) -> Result<Vec<u32>> {
    let tokenizer: tokenizers::Tokenizer = pack.tokenizer_json()?.parse().map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let encoding = tokenizer.encode(text, false).map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
    Ok(encoding.get_ids().to_vec())
}

pub fn run(args: &BasaltArgs) -> Result<()> {
    let pack = Pack::open(&args.file).inspect_err(|e| tracing::error!("basalt: opening {} failed: {e:#}", args.file.display()))?;
    let mut report = report(&pack, args.verify)?;
    if let Some(input) = &args.encode {
        report["token_ids"] = json!(token_ids(&pack, input)?);
    }
    if args.spec {
        report["spec"] = spec_report(&args.file)?;
    }
    if let Some(at) = args.expert {
        report["decoded"] = decoded_expert(&pack, at).inspect_err(|e| tracing::error!("basalt: decoding expert {at:?} failed: {e:#}"))?;
    }
    match args.json {
        true => println!("{}", serde_json::to_string_pretty(&report)?),
        false => {
            print!("{}", text(&report));
            if !report["spec"].is_null() {
                println!("\nspec {}", report["spec"]);
            }
            if !report["token_ids"].is_null() {
                println!("\ntoken ids {}", report["token_ids"]);
            }
            let decoded = &report["decoded"];
            if !decoded.is_null() {
                println!("\nexpert {} of layer {} ({} bytes)", decoded["expert"], decoded["layer"], decoded["bytes"]);
                for m in decoded["matrices"].as_array().into_iter().flatten() {
                    let role = m["role"].as_str().unwrap_or("");
                    println!("  {role:<4} {} bpw {}x{} absmax {} rms {} inner sha256 {}", m["bits"], m["k"], m["n"], m["absmax"], m["rms"], m["inner_sha256"].as_str().unwrap_or(""));
                }
            }
        }
    }
    let damaged = report["sections"].as_array().into_iter().flatten().any(|s| s["sha256_ok"] == json!(false));
    anyhow::ensure!(!damaged, "a section does not match its SHA-256");
    Ok(())
}
