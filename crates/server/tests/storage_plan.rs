mod common;

use common::*;
use inference_bench_core::specrt_storage::{BoundReport, Dataset, Measured, PlanReport, ReportRow, Tier};
use serde_json::{Value, json};

fn plan() -> PlanReport {
    let row = |d: Dataset, t: Tier, bytes: u64| ReportRow {
        dataset: d.label().into(),
        tier: t.label(),
        card: None,
        units: 4,
        resident_bytes: bytes,
        reserved_bytes: bytes,
        total_bytes: bytes,
        fraction: 1.0,
        partial: None,
        miss_policy: None,
        decode_bytes_per_token: 0,
        prefill_bytes_per_token: 0,
        source: None,
    };
    PlanReport {
        rows: vec![row(Dataset::Experts, Tier::Vram(0), 1000), row(Dataset::KvFull, Tier::Vram(0), 300)],
        unplaced: vec![],
        decode: BoundReport { link: None, tokens_per_second: None, note: "unmeasured".into() },
        prefill: BoundReport { link: None, tokens_per_second: None, note: "no traffic".into() },
    }
}

#[test]
fn a_loaded_model_carries_its_plan_in_models_and_metrics() {
    let rig = start(config("[[models]]\nid='a'"), Shape::default());
    let (_, body, _) = rig.get("/v1/models", None);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert!(v["data"][0].get("storage_plan").is_none(), "{body}");
    assert!(!rig.metrics().contains("inference_storage_"));
    *rig.stats.plan.lock().unwrap() = Some(plan());
    *rig.stats.measured.lock().unwrap() = vec![Measured { dataset: Dataset::Experts, tier: Tier::Vram(0), resident_bytes: 900, hit_ratio: Some(0.5), moved_bytes: Some(7) }];
    let (status, _, _) = rig.post("/v1/chat/completions", None, json!({"model": "a", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}));
    assert_eq!(status, 200);
    let (_, body, _) = rig.get("/v1/models", None);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["data"][0]["storage_plan"]["rows"][0]["dataset"], "experts", "{body}");
    let m = rig.metrics();
    assert!(
        m.contains("inference_storage_planned_resident_bytes{model_name=\"a\"")
            || m.contains("inference_storage_planned_resident_bytes{engine=\"0\",model_name=\"a\",dataset=\"experts\",tier=\"vram0\"} 1000"),
        "{m}"
    );
    assert!(m.contains("inference_storage_measured_resident_bytes{engine=\"0\",model_name=\"a\",dataset=\"experts\",tier=\"vram0\"} 900"), "{m}");
    assert!(m.contains("inference_storage_hit_ratio{engine=\"0\",model_name=\"a\",dataset=\"experts\",tier=\"vram0\"} 0.5"), "{m}");
    assert!(m.contains("inference_storage_moved_bytes_total{engine=\"0\",model_name=\"a\",dataset=\"experts\",tier=\"vram0\"} 7"), "{m}");
    assert!(m.contains("inference_storage_plan_delta_bytes{engine=\"0\",model_name=\"a\",dataset=\"experts\",tier=\"vram0\"} -100"), "{m}");
    rig.stop();
}
