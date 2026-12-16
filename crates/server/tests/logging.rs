mod common;

use common::*;
use serde_json::{Value, json};

#[test]
fn request_id_is_returned_and_present_on_every_line_for_the_request() {
    let rig = start(config("api_keys = ['sk-very-secret-key']\n[[models]]\nid='m'"), Shape::default());
    let body = json!({"model": "m", "messages": [{"role": "user", "content": "my private question about taxes"}], "max_tokens": 3});
    let (status, _, headers) = rig.post("/v1/chat/completions", Some("sk-very-secret-key"), body.clone());
    assert_eq!(status, 200);
    let id = header(&headers, "x-request-id").expect("request id header").to_string();
    assert!(id.starts_with("req-"));

    let lines = lines_for(&id);
    assert!(lines.len() >= 3, "{lines:?}");
    let messages: Vec<&str> = lines.iter().map(|l| l["fields"]["message"].as_str().unwrap_or("")).collect();
    assert!(messages.contains(&"model loaded"), "{messages:?}");
    assert_eq!(messages.iter().filter(|m| **m == "request finished").count(), 1, "{messages:?}");
    assert!(!messages.contains(&"generation finished"), "one line per request: {messages:?}");

    let finished = lines.iter().find(|l| l["fields"]["message"] == "request finished").unwrap();
    let span = finished["spans"].as_array().unwrap().iter().find(|s| s["name"] == "request").unwrap();
    assert_eq!(span["prompt_tokens"], 5);
    assert_eq!(span["completion_tokens"], 3);
    assert_eq!(span["finish_reason"], "length");
    assert_eq!(span["status"], 200);
    assert!(finished["fields"]["elapsed_ms"].is_number());
    assert!(span["ttft_ms"].is_number() && span["decode_tok_s"].is_number());
    assert!(span["queue_ms"].is_number() && span["admission_ms"].is_number());
    assert_eq!(span["model"], "m");
    assert_eq!(span["backend"], "fake");
    assert_eq!(span["path"], "/v1/chat/completions");
    assert_eq!(span["request_id"], id.as_str());

    let loaded = lines.iter().find(|l| l["fields"]["message"] == "model loaded").unwrap();
    assert!(loaded["fields"]["spec_hash"].is_string());
    assert!(loaded["fields"]["load_secs"].is_number());
    assert!(loaded["fields"].get("vram_before_bytes").is_some());

    let (_, _, h2) = rig.post("/v1/chat/completions", Some("sk-very-secret-key"), body);
    assert_ne!(header(&h2, "x-request-id").unwrap(), id);
    rig.stop();
}

#[test]
fn a_secret_and_a_sentinel_prompt_sent_to_every_route_never_reach_the_logs_above_debug() {
    let secret = "sk-canary-0f3b9c2e7d";
    let sentinel = "canary-prompt-5e1d7a";
    let rig = start(config(&format!("api_keys = ['{secret}']\n[[models]]\nid='m'")), Shape::default());
    let resp = agent().get(format!("{}/", rig.url)).header("Accept", "application/json").header("Authorization", &format!("Bearer {secret}")).call().unwrap().into_body().read_to_string().unwrap();
    let routes: Vec<(String, String)> =
        serde_json::from_str::<Value>(&resp).unwrap()["routes"].as_array().unwrap().iter().map(|r| (r["method"].as_str().unwrap().to_string(), r["path"].as_str().unwrap().to_string())).collect();
    assert!(routes.len() >= 30, "{routes:?}");
    let body = json!({
        "model": "m",
        "prompt": sentinel,
        "input": sentinel,
        "text": sentinel,
        "system": sentinel,
        "instructions": sentinel,
        "messages": [{"role": "user", "content": sentinel}],
        "max_tokens": 2,
        "voice": sentinel,
        "api_key": secret,
    });
    for (method, path) in &routes {
        let path = path.replace("{id}", "canary-id").replace("{name}", "canary-name");
        let url = format!("{}{path}?token={secret}", rig.url);
        let auth = format!("Bearer {secret}");
        let _ = match method.as_str() {
            "GET" => agent().get(&url).header("Authorization", &auth).header("x-api-key", secret).call(),
            "DELETE" => agent().delete(&url).header("Authorization", &auth).call(),
            _ => agent().post(&url).header("Authorization", &auth).header("x-api-key", secret).send_json(&body),
        };
    }
    rig.post("/v1/chat/completions", Some("sk-wrong-canary-guess-1"), body.clone());
    rig.stop();
    let loud: Vec<Value> = log_lines().into_iter().filter(|l| matches!(l["level"].as_str(), Some("INFO" | "WARN" | "ERROR"))).collect();
    let text = serde_json::to_string(&loud).unwrap();
    assert!(!text.contains(secret), "the API key reached the log");
    assert!(!text.contains("sk-wrong-canary-guess-1"), "a presented key reached the log");
    let leaks: Vec<&Value> = loud.iter().filter(|l| l.to_string().contains(sentinel)).collect();
    assert!(leaks.is_empty(), "the prompt reached the log above debug: {leaks:?}");
    let finished: Vec<&Value> = loud.iter().filter(|l| l["fields"]["message"] == "request finished").collect();
    assert!(finished.len() >= routes.len(), "one line per request: {} for {} routes", finished.len(), routes.len());
}

#[test]
fn a_client_supplied_request_id_is_kept() {
    let rig = start(config("[[models]]\nid='m'"), Shape::default());
    let resp = agent().get(format!("{}/v1/models", rig.url)).header("x-request-id", "trace-abc-123").call().unwrap();
    assert_eq!(resp.headers()["x-request-id"], "trace-abc-123");
    assert!(!lines_for("trace-abc-123").is_empty());
    rig.stop();
}

#[test]
fn keys_and_prompts_never_reach_the_logs_at_info() {
    let rig = start(config("api_keys = ['sk-redact-me-please']\n[[models]]\nid='m'"), Shape::default());
    rig.post("/v1/chat/completions", Some("sk-redact-me-please"), json!({"model": "m", "messages": [{"role": "user", "content": "unique-prompt-marker-77"}], "max_tokens": 2}));
    let (status, _, _) = rig.post("/v1/chat/completions", Some("sk-bad-guess-0000000"), json!({"model": "m", "messages": [{"role": "user", "content": "x"}]}));
    assert_eq!(status, 401);
    let all = serde_json::to_string(&log_lines()).unwrap();
    assert!(!all.contains("sk-redact-me-please"), "configured key leaked");
    assert!(!all.contains("sk-bad-guess-0000000"), "presented key leaked");
    let info_and_up: Vec<Value> = log_lines().into_iter().filter(|l| matches!(l["level"].as_str(), Some("INFO" | "WARN" | "ERROR"))).collect();
    assert!(!serde_json::to_string(&info_and_up).unwrap().contains("unique-prompt-marker-77"));
    let rejected = log_lines().into_iter().find(|l| l["fields"]["message"] == "rejected request with an invalid API key");
    assert!(rejected.is_some(), "invalid key attempts are logged redacted");
    rig.stop();
}

#[test]
fn prompts_are_logged_when_asked_for() {
    let rig = start(config("log_prompts = true\n[[models]]\nid='m'"), Shape::default());
    rig.post("/v1/completions", None, json!({"model": "m", "prompt": "visible-prompt-marker-42", "max_tokens": 1}));
    let line = log_lines().into_iter().find(|l| l["fields"]["prompt"].as_str().is_some_and(|p| p.contains("visible-prompt-marker-42"))).expect("prompt line");
    assert_eq!(line["level"], "INFO");
    rig.stop();
}

#[test]
fn the_access_log_gets_one_json_line_per_request() {
    let path = std::env::temp_dir().join(format!("ib-access-{}.log", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let rig = start(config(&format!("access_log = {:?}\n[[models]]\nid='m'", path.display().to_string())), Shape::default());
    let (_, _, h) = rig.get("/v1/models", None);
    rig.stop();
    let text = std::fs::read_to_string(&path).unwrap();
    let v: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    assert_eq!(v["path"], "/v1/models");
    assert_eq!(v["status"], 200);
    assert_eq!(v["request_id"], header(&h, "x-request-id").unwrap());
}
