use specrt::anatomy::ModelAnatomy;
use specrt::family::Registry as Families;
use specrt::spec::Spec;
use specrt::storage::{Dataset, PlanParams, demands, extras_from_spec};
use std::path::Path;

fn served(fixture: &str) -> Spec {
    let config = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(fixture).join("config.json")).unwrap();
    Spec::from_hf_config_serving_in(Families::embedded(), &config).unwrap()
}

fn weight_bytes(spec: &Spec) -> (ModelAnatomy, u64, u64, specrt::storage::Extras) {
    let mtp = spec.mtp.as_ref().map_or(0, |m| m.layers);
    let a = ModelAnatomy::new(spec, mtp, None);
    let x = extras_from_spec(spec, 512);
    let d = demands(&a, &x, &PlanParams { ctx: 512, seqs: 1, prefill_chunk: 512 });
    let weight_sets = [Dataset::Weights, Dataset::Experts, Dataset::SharedExperts, Dataset::Embedding, Dataset::Head, Dataset::Engram, Dataset::PleTable, Dataset::HyperConnection, Dataset::Drafter];
    let planned: u64 = d.iter().filter(|x| weight_sets.contains(&x.dataset)).map(|x| x.bytes_total).sum();
    (a.clone(), planned, a.total_bytes, x)
}

#[test]
fn the_weight_datasets_of_the_tiny_v41_fixture_add_up_to_the_anatomy_total() {
    let spec = served("tiny-deepseek-v41");
    let (a, planned, total, x) = weight_bytes(&spec);
    let excluded_final_norm = 2 * spec.dims.hidden as u64;
    assert!(planned.abs_diff(total) <= excluded_final_norm + a.layers.len() as u64, "planned {planned} total {total}");
    assert!(x.engram_bytes > 0 && x.engram_row_bytes > 0 && x.engram_rows_per_token > 0, "engram bytes come from the spec: {x:?}");
    assert_eq!(x.window_tokens, Some(16));
}

#[test]
fn the_weight_datasets_of_the_tiny_qwen4_fixture_add_up_to_the_anatomy_total() {
    let spec = served("tiny-qwen4");
    let (a, planned, total, _) = weight_bytes(&spec);
    let excluded_final_norm = 2 * spec.dims.hidden as u64;
    assert!(planned.abs_diff(total) <= excluded_final_norm + a.layers.len() as u64, "planned {planned} total {total}");
}

#[test]
fn a_hotlist_with_counts_becomes_a_skew_and_one_without_stays_uniform() {
    let mut h = specrt::offload::ExpertHotlist::new(2, 4);
    assert!(specrt::storage::skew_from_hotlist(&h, 2, 4).is_none());
    h.record(1, 3);
    h.record(1, 3);
    assert_eq!(specrt::storage::skew_from_hotlist(&h, 2, 4).unwrap(), vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0]);
    assert!(specrt::storage::skew_from_hotlist(&h, 3, 4).is_none());
}
