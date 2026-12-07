use anyhow::{Context, Result};
use specrt::runtime::Runtime;
use specrt::spec::Spec;
use std::path::PathBuf;

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

fn main() -> Result<()> {
    let usage = "usage: forcedlp <spec.toml> <records.json> <out.json>";
    let mut args = std::env::args().skip(1);
    let spec = Spec::load(&PathBuf::from(args.next().context(usage)?))?;
    let records: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(args.next().context(usage)?)?)?;
    let out = args.next().context(usage)?;
    let vocab = spec.dims.vocab;
    let mut rt = Runtime::load(&spec, 512)?;
    let mut rows = Vec::new();
    for r in records["records"].as_array().context("records")? {
        let prompt = ids(&r["prompt"]);
        let forced = ids(&r["greedy"]);
        let mut seq = prompt.clone();
        seq.extend(&forced);
        let logits = rt.prompt_logits(&seq)?;
        let mut steps = Vec::new();
        for (step, &target) in forced.iter().enumerate() {
            let at = (prompt.len() + step - 1) * vocab;
            let l = &logits[at..at + vocab];
            let max = l.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            let lse = max as f64 + l.iter().map(|&v| ((v - max) as f64).exp()).sum::<f64>().ln();
            let argmax = l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |m, (i, &v)| if v > m.1 { (i, v) } else { m }).0;
            steps.push(serde_json::json!({"target": target, "target_lp": l[target as usize] as f64 - lse, "argmax": argmax, "argmax_lp": max as f64 - lse}));
        }
        rows.push(serde_json::json!({"prompt_len": prompt.len(), "steps": steps}));
    }
    std::fs::write(out, serde_json::json!({"rows": rows}).to_string())?;
    Ok(())
}
