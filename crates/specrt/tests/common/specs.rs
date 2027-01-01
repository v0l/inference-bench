use specrt::plan::{Phase, Plan};
use specrt::spec::Spec;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

pub fn full_sweep() -> bool {
    std::env::var_os("TEST_SWEEP").is_some()
}

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

pub fn every_spec() -> Vec<(String, Spec)> {
    let mut out = Vec::new();
    let fixtures = root().join("tests/fixtures");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&fixtures).unwrap().flatten().map(|e| e.path()).collect();
    paths.extend(std::fs::read_dir(root().join("specs")).unwrap().flatten().map(|e| e.path()));
    paths.sort();
    for p in paths {
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let spec = if name.ends_with(".config.json") {
            let json = std::fs::read_to_string(&p).unwrap();
            Spec::from_hf_config_serving(&json).or_else(|_| Spec::describe_hf_config(&json)).ok()
        } else if p.is_dir() && p.join("config.json").exists() {
            Spec::from_hf_config_serving(&std::fs::read_to_string(p.join("config.json")).unwrap()).ok()
        } else if (name.ends_with(".toml") || name.ends_with(".kir"))
            && !name.starts_with("family-")
            && std::fs::read_to_string(&p).is_ok_and(|t| !t.contains("kind = \"kir-kernel\"") && !t.starts_with("kir-kernel ") && !t.starts_with("kernel "))
        {
            Spec::load(&p).ok()
        } else {
            None
        };
        if let Some(s) = spec {
            out.push((name, s));
        }
    }
    out
}

fn features(spec: &Spec) -> BTreeSet<String> {
    let mut out: BTreeSet<String> = (0..spec.layers.count).map(|l| format!("mlp {:?}", spec.mlp_quant(l))).collect();
    out.insert(format!("weights {:?} {:?}", spec.quant, spec.act_quant));
    out.insert(format!("head {:?}", spec.lm_head_quant()));
    out.insert(format!("kv {:?}", spec.runtime.kv_dtype));
    for phase in [Phase::Prefill, Phase::Decode, Phase::Verify] {
        let plan = Plan::build(spec, phase, true);
        let sections = [&plan.head, &plan.per_layer, &plan.tail, &plan.mtp, &plan.mtp_head].into_iter().chain(plan.blocks.iter().map(|b| &b.ops));
        for ops in sections {
            out.extend(ops.windows(2).map(|w| format!("{:?} then {:?}", std::mem::discriminant(&w[0]), std::mem::discriminant(&w[1]))));
        }
    }
    out
}

pub fn covering(specs: Vec<(String, Spec)>, always: &[&str]) -> Vec<(String, Spec)> {
    if full_sweep() {
        return specs;
    }
    let (mut kept, mut rest): (Vec<_>, Vec<_>) = specs.into_iter().partition(|(n, _)| always.contains(&n.as_str()));
    let mut seen: BTreeSet<String> = kept.iter().flat_map(|(_, s)| features(s)).collect();
    let mut left: Vec<BTreeSet<String>> = rest.iter().map(|(_, s)| features(s)).collect();
    loop {
        let gain = |f: &BTreeSet<String>| f.difference(&seen).count();
        let Some(best) = (0..rest.len()).rev().max_by_key(|&i| gain(&left[i])).filter(|&i| gain(&left[i]) > 0) else { return kept };
        seen.extend(left.remove(best));
        kept.push(rest.remove(best));
    }
}

pub fn specs_where(keep: impl Fn(&Spec) -> bool) -> Vec<(String, Spec)> {
    covering(every_spec().into_iter().filter(|(_, s)| keep(s)).collect(), &["tiny-gpt-oss"])
}

pub fn all_specs() -> Vec<(String, Spec)> {
    specs_where(|_| true)
}

pub fn at_least(full: usize) -> usize {
    if full_sweep() { full } else { full.div_ceil(5) }
}

#[test]
fn the_covering_set_keeps_every_feature_of_the_full_set() {
    let all = every_spec();
    let want: BTreeSet<String> = all.iter().flat_map(|(_, s)| features(s)).collect();
    let total = all.len();
    let kept = covering(all, &[]);
    let got: BTreeSet<String> = kept.iter().flat_map(|(_, s)| features(s)).collect();
    assert_eq!(got, want);
    assert!(full_sweep() || kept.len() < total, "{} of {total}", kept.len());
    println!("{} of {total} specs cover {} features: {:?}", kept.len(), want.len(), kept.iter().map(|(n, _)| n).collect::<Vec<_>>());
}
