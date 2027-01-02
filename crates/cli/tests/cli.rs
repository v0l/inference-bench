use inference_bench_core::fake::{FakeServer, Script, publish_specs};
use inference_bench_core::result::{ErrorKind, RunResult};
use inference_bench_core::store;
use std::path::PathBuf;
use std::process::{Command, Output};

fn bin() -> Command {
    Command::new(std::env::var_os("NEXTEST_BIN_EXE_inference-bench").unwrap_or_else(|| env!("CARGO_BIN_EXE_inference-bench").into()))
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ib-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn server(models: &[&str]) -> FakeServer {
    FakeServer::start(Script {
        models: models.iter().map(|m| m.to_string()).collect(),
        chunks: vec!["one ".into(), "two ".into(), "three ".into()],
        chunk_delay_ms: 10,
        first_delay_ms: 30,
        usage: Some((12, 3)),
        fail_status: None,
        offload: None,
        storage: None,
        vision: false,
        files: Default::default(),
        sessions: Default::default(),
    })
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

#[test]
fn basalt_prints_the_sections_and_tensors_of_a_pack_and_refuses_another_file() {
    let dir = tmp("basalt");
    let packed = std::fs::File::open(concat!(env!("CARGO_MANIFEST_DIR"), "/../specrt/tests/fixtures/basalt/tiny-deepseek-v41.basalt.gz")).unwrap();
    let pack = dir.join("tiny.basalt");
    std::io::copy(&mut flate2::read::GzDecoder::new(packed), &mut std::fs::File::create(&pack).unwrap()).unwrap();
    let out = dir.join("out");
    let o = bin().arg("--out").arg(&out).arg("basalt").arg(&pack).args(["--json", "--verify"]).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let report: serde_json::Value = serde_json::from_str(&stdout(&o)).unwrap();
    assert!(report["sections"].as_array().unwrap().iter().all(|s| s["sha256_ok"] == true));
    let tensors = report["tensors"].as_array().unwrap();
    for section in ["gguf", "engram", "dspark/gguf", "vision/mmproj"] {
        assert!(tensors.iter().any(|t| t["section"] == section), "{section}");
    }
    assert_eq!(report["experts"]["experts"], 8);
    let o = bin().arg("--out").arg(&out).arg("basalt").arg(&pack).args(["--encode", "the a"]).output().unwrap();
    assert!(stdout(&o).contains("token ids ["), "{}", stdout(&o));
    let o = bin().arg("--out").arg(&out).arg("basalt").arg(&pack).output().unwrap();
    assert!(stdout(&o).contains("per_layer_token_embd.weight"), "{}", stdout(&o));
    let o = bin().arg("--out").arg(&out).arg("basalt").arg(&pack).args(["--json", "--spec"]).output().unwrap();
    let report: serde_json::Value = serde_json::from_str(&stdout(&o)).unwrap_or_else(|_| panic!("{}", String::from_utf8_lossy(&o.stderr)));
    assert_eq!((report["spec"]["layers"].as_u64(), report["spec"]["moe"]["experts"].as_u64(), report["spec"]["prelude"]["layers"][0].as_u64()), (Some(2), Some(4), Some(1)));
    let o = bin().arg("--out").arg(&out).arg("basalt").arg(&pack).args(["--expert", "0:0"]).output().unwrap();
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("no stq codebook"));
    std::fs::write(dir.join("other"), vec![0u8; 100]).unwrap();
    let o = bin().arg("--out").arg(&out).arg("basalt").arg(dir.join("other")).output().unwrap();
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("not a basalt file"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn log_path_tail_export_and_level_work_on_a_log_dir_without_starting_an_engine() {
    let dir = tmp("logcmd");
    let current = dir.join("inference-bench_rCURRENT.log");
    let lines = [
        r#"{"timestamp":"2026-12-16T10:00:00.000000Z","level":"INFO","fields":{"message":"started","version":"0.3.0"},"target":"inference_bench_core::logging"}"#,
        r#"{"timestamp":"2026-12-16T10:00:01.000000Z","level":"ERROR","fields":{"message":"load failed","step":"compiling kernels"},"target":"inference_bench_core::loadlog","spans":[{"load_id":"load-7-1","name":"load"}]}"#,
    ];
    std::fs::write(&current, lines.join("\n") + "\n").unwrap();
    std::fs::write(dir.join("inference-bench_r2026-12-15_10-00-00.log"), format!("{}\n", lines[0])).unwrap();
    let run = |args: &[&str]| bin().env("INFERENCE_BENCH_LOG_DIR", &dir).env_remove("INFERENCE_BENCH_LOG").env_remove("RUST_LOG").args(["log"]).args(args).output().unwrap();
    let path = run(&["path"]);
    assert!(path.status.success() && stdout(&path).contains(&current.display().to_string()), "{}", stdout(&path));
    assert!(path.stderr.is_empty(), "no logging init, no engine: {}", String::from_utf8_lossy(&path.stderr));
    let tail = run(&["tail", "-n", "5", "--level", "error"]);
    let text = stdout(&tail);
    assert_eq!(text.lines().count(), 1, "{text}");
    assert!(text.contains("ERROR inference_bench_core::loadlog: load failed") && text.contains("load_id=load-7-1") && text.contains("step=compiling kernels"), "{text}");
    let out = dir.join("export.txt");
    let export = run(&["export", out.to_str().unwrap()]);
    assert!(export.status.success(), "{}", String::from_utf8_lossy(&export.stderr));
    assert_eq!(std::fs::read_to_string(&out).unwrap().lines().count(), 3);
    let set = run(&["level", "debug"]);
    assert!(set.status.success(), "{}", String::from_utf8_lossy(&set.stderr));
    assert!(stdout(&run(&["level"])).contains("saved   debug"));
    assert!(!run(&["level", "info,=["]).status.success());
    let bad = run(&["tail", "--level", "loud"]);
    assert!(!bad.status.success() && String::from_utf8_lossy(&bad.stderr).contains("unknown level loud"));
    let mut child = bin().env("INFERENCE_BENCH_LOG_DIR", &dir).args(["log", "tail"]).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap();
    drop(child.stdout.take());
    let closed = child.wait_with_output().unwrap();
    assert!(!String::from_utf8_lossy(&closed.stderr).contains("panicked"), "a closed pipe is not a panic: {}", String::from_utf8_lossy(&closed.stderr));
}

#[test]
fn bench_streams_prints_and_saves_one_result() {
    let out = tmp("run");
    let prompt = out.join("p.txt");
    std::fs::write(&prompt, "hello there").unwrap();
    let s = server(&["qwen3"]);
    let o = bin()
        .args(["--out", out.to_str().unwrap(), "bench", "--target", &format!("openai:{}", s.url)])
        .args(["--label", "fake", "--model", "qwen3", "--prompt-file", prompt.to_str().unwrap()])
        .args(["--max-tokens", "3", "--json"])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let printed: Vec<RunResult> = serde_json::from_str(&stdout(&o)).unwrap();
    assert_eq!(printed[0].text, "one two three ");
    assert_eq!(printed[0].backend, "fake");
    assert_eq!(printed[0].completion_tokens, 3);
    let saved = store::load_all(&out);
    assert_eq!(saved.len(), 1);
    assert_eq!(saved[0].model, "qwen3");
    assert!(s.requests.lock().unwrap().iter().any(|r| r.contains("hello there")));
}

#[test]
fn bench_against_a_missing_model_exits_nonzero_and_saves_the_error() {
    let out = tmp("missing");
    let s = server(&["qwen3"]);
    let o = bin().args(["--out", out.to_str().unwrap(), "bench", "--target", &format!("openai:{}", s.url)]).args(["--model", "nope", "--prompt", "x"]).output().unwrap();
    assert!(!o.status.success());
    assert!(stdout(&o).contains("model not found"), "{}", stdout(&o));
    let saved = store::load_all(&out);
    assert_eq!(saved[0].error.as_ref().unwrap().kind, ErrorKind::ModelNotFound);
}

#[test]
fn matrix_runs_every_model_on_every_backend_and_persists_json() {
    let out = tmp("matrix");
    let a = server(&["m1", "m2"]);
    let b = server(&["m1"]);
    let file = out.join("matrix.toml");
    std::fs::write(
        &file,
        format!(
            r#"
prompt = "say numbers"
max_tokens = 3
[[backends]]
label = "alpha"
kind = "openai"
url = "{}"
[[backends]]
label = "beta"
kind = "openai"
url = "{}"
[[models]]
name = "m1"
[[models]]
name = "m2"
"#,
            a.url, b.url
        ),
    )
    .unwrap();
    let o = bin().args(["--out", out.to_str().unwrap(), "matrix", file.to_str().unwrap()]).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let saved = store::load_all(&out);
    assert_eq!(saved.len(), 4);
    let beta_m2 = saved.iter().find(|r| r.backend == "beta" && r.model == "m2").unwrap();
    assert_eq!(beta_m2.error.as_ref().unwrap().kind, ErrorKind::ModelNotFound);
    assert!(saved.iter().filter(|r| r.error.is_none()).all(|r| r.decode_tok_s.is_some()));
    let listed = bin().args(["--out", out.to_str().unwrap(), "results", "--json"]).output().unwrap();
    let again: Vec<RunResult> = serde_json::from_str(&stdout(&listed)).unwrap();
    assert_eq!(again.len(), 4);
}

#[test]
fn batch_runs_each_size_concurrently_and_prints_json() {
    let s = server(&["m"]);
    let o = bin()
        .args(["batch", "--target", &format!("openai:{}", s.url), "--label", "fake", "--model", "m"])
        .args(["--prompt-len", "64", "--max-tokens", "3", "--sizes", "1,4", "--json"])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let printed: Vec<inference_bench_core::batch::BatchResult> = serde_json::from_str(&stdout(&o)).unwrap();
    assert_eq!(printed.iter().map(|r| r.batch).collect::<Vec<_>>(), vec![1, 4]);
    assert_eq!(printed[1].completion_tokens, 12);
    assert!(printed.iter().all(|r| r.backend == "fake" && r.decode_tok_s > 0.0));
    let sent = s.requests.lock().unwrap();
    assert!(sent.iter().any(|r| r.contains("Summarise the following text")));
}

#[test]
fn an_unreachable_openai_backend_is_a_failed_run_not_a_crash() {
    let out = tmp("dead");
    let o = bin().args(["--out", out.to_str().unwrap(), "bench", "--target", "openai:http://127.0.0.1:1"]).args(["--model", "m", "--prompt", "x"]).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert_eq!(store::load_all(&out)[0].error.as_ref().unwrap().kind, ErrorKind::Unreachable);
}

#[test]
fn run_without_a_backend_flag_runs_the_native_engine() {
    let out = tmp("native");
    let spec = out.join("missing.toml");
    let o = bin().args(["--out", out.to_str().unwrap(), "run", "--model", spec.to_str().unwrap(), "--prompt", "x", "--json"]).output().unwrap();
    assert_eq!(o.status.code(), Some(1), "{}", String::from_utf8_lossy(&o.stderr));
    let printed: Vec<RunResult> = serde_json::from_str(&stdout(&o)).unwrap();
    assert_eq!(printed[0].backend, "specrt");
    assert_eq!(printed[0].error.as_ref().unwrap().kind, ErrorKind::ModelNotFound);
}

#[test]
fn the_removed_backend_flag_explains_where_other_engines_went() {
    for args in [
        vec!["run", "--backend", "openai", "--model", "m", "--prompt", "x"],
        vec!["run", "--backend", "transformers", "--model", "m", "--prompt", "x"],
        vec!["bench", "--backend", "openai", "--model", "m", "--prompt", "x"],
    ] {
        let o = bin().args(&args).output().unwrap();
        assert!(!o.status.success());
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.contains("--backend was removed") && err.contains("--target openai:URL"), "{err}");
    }
}

#[test]
fn an_unknown_flag_or_target_is_a_clear_error() {
    let o = bin().args(["run", "--url", "http://x", "--model", "m", "--prompt", "x"]).output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("unexpected argument '--url'"));
    let o = bin().args(["bench", "--target", "transformers", "--model", "m", "--prompt", "x"]).output().unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("unknown target transformers"));
}

fn spec_body(name: &str, layers: u32) -> String {
    let base = specrt_spec("qwen3-0.6b.kir");
    base.replace("spec \"qwen3-0.6b\" {", &format!("spec \"{name}\" {{")).replace("count = 28;", &format!("count = {layers};"))
}

fn specrt_spec(file: &str) -> String {
    std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../specrt/specs").join(file)).unwrap()
}

fn publish(script: &Script, entries: &[(&str, String)], etag: &str, commit: &str) {
    let refs: Vec<(&str, &[u8])> = entries.iter().map(|(n, t)| (*n, t.as_bytes())).collect();
    publish_specs(script, "v0l/inference-bench", "refs/heads/master", commit, etag, &refs);
}

fn specs_cmd(out: &std::path::Path, url: &str, args: &[&str]) -> Output {
    bin().env("INFERENCE_BENCH_SPECS_URL", url).args(["--out", out.to_str().unwrap(), "specs"]).args(args).output().unwrap()
}

#[test]
fn specs_update_status_and_rollback() {
    let out = tmp("specs");
    let script = Script::default();
    let s = FakeServer::start(script.clone());
    let o = specs_cmd(&out, &s.url, &["status"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let text = stdout(&o);
    assert!(text.contains("source       v0l/inference-bench@master"), "{text}");
    assert!(text.contains("last check   never"), "{text}");
    assert!(text.contains("cache        empty, using the embedded snapshot"), "{text}");
    assert!(text.lines().any(|l| l.starts_with("llama-3.2-1b") && l.contains("embedded")), "{text}");

    publish(&script, &[("qwen3-0.6b.kir", spec_body("qwen3-0.6b", 2)), ("new-model.kir", spec_body("new-model", 3))], "v1", "aaaaaaa1111");
    let o = specs_cmd(&out, &s.url, &["update"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(stdout(&o).trim(), "specs updated: added new-model, qwen3-0.6b");
    publish(&script, &[("qwen3-0.6b.kir", spec_body("qwen3-0.6b", 4)), ("new-model.kir", spec_body("new-model", 3))], "v2", "bbbbbbb2222");
    assert_eq!(stdout(&specs_cmd(&out, &s.url, &["update"])).trim(), "specs updated: updated qwen3-0.6b");
    assert_eq!(stdout(&specs_cmd(&out, &s.url, &["update"])).trim(), "specs are up to date");

    let text = stdout(&specs_cmd(&out, &s.url, &["status"]));
    assert!(text.contains("cache        bbbbbbb"), "{text}");
    assert!(text.contains("history      1 earlier generation(s)"), "{text}");
    assert!(text.contains("last result  specs are up to date"), "{text}");
    let new = text.lines().find(|l| l.starts_with("new-model")).unwrap();
    assert!(new.contains("github") && new.contains("updated from GitHub v0l/inference-bench@master (bbbbbbb) at "), "{new}");
    assert!(text.lines().any(|l| l.starts_with("llama-3.2-1b") && l.contains("embedded")), "{text}");

    let o = specs_cmd(&out, &s.url, &["rollback"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(stdout(&o).starts_with("rolled back to aaaaaaa"), "{}", stdout(&o));
    let o = specs_cmd(&out, &s.url, &["rollback"]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("no earlier spec generation"));
}

#[test]
fn a_failed_specs_update_exits_nonzero_and_status_shows_it() {
    let out = tmp("specs-fail");
    let o = specs_cmd(&out, "http://127.0.0.1:9", &["update"]);
    assert!(!o.status.success());
    let text = stdout(&specs_cmd(&out, "http://127.0.0.1:9", &["status"]));
    assert!(text.contains("last result  failed: fetching http://127.0.0.1:9/"), "{text}");
    assert!(text.contains("last success never"), "{text}");
}

fn kernels_output(target: &str) -> String {
    let spec = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../specrt/specs/qwen3-0.6b.kir");
    let o = bin().args(["kernels", "--spec", spec.to_str().unwrap(), "--target", target]).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    stdout(&o)
}

#[test]
fn kir_compile_exit_codes_and_output() {
    let kernel = format!("{}/../kir/kernels/swiglu.kir", env!("CARGO_MANIFEST_DIR"));
    let run = |extra: &[&str]| bin().args(["kir", "compile", &kernel, "--target", "wgsl", "--set", "inter=3072"]).args(extra).output().unwrap();
    let ok = run(&["--set", "mlp_act=silu"]);
    assert_eq!(ok.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&ok.stdout).contains("@compute"));
    let missing = run(&[]);
    assert_eq!(missing.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&missing.stderr).contains("swiglu.kir:1:1:"));
    let refused = run(&["--set", "mlp_act=silu", "--emit", "cubin"]);
    assert_eq!(refused.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&refused.stderr).contains("there is no cubin"));
}

fn kernels_golden(file: &str, target: &str) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden").join(file);
    let got = kernels_output(target);
    if std::env::var_os("KIR_BLESS").is_some() {
        std::fs::write(&path, &got).unwrap();
    }
    assert_eq!(got, std::fs::read_to_string(&path).unwrap(), "{file} differs, rerun with KIR_BLESS=1");
}

#[test]
fn kernels_prints_the_ir_and_cuda_source_for_a_named_target() {
    kernels_golden("kernels_sm120.txt", "sm_120");
}

#[test]
fn kernels_prints_wgsl_with_and_without_subgroups() {
    kernels_golden("kernels_wgpu.txt", "wgpu");
    kernels_golden("kernels_wgpu_nosubgroups.txt", "wgpu-nosubgroups");
    assert!(kernels_output("wgpu").contains("subgroupAdd"));
    assert!(!kernels_output("wgpu-nosubgroups").contains("subgroupAdd"));
}

#[test]
fn kernels_rejects_an_unknown_target() {
    let spec = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../specrt/specs/qwen3-0.6b.kir");
    let o = bin().args(["kernels", "--spec", spec.to_str().unwrap(), "--target", "sm_50"]).output().unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("sm_50"));
}

fn fixture_dir(name: &str) -> String {
    format!("{}/../specrt/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn launch_plan_prints_the_fit_as_json_and_text_and_changes_nothing() {
    let out = tmp("launch-plan");
    let o = bin().args(["--out", out.to_str().unwrap(), "launch", &fixture_dir("tiny-qwen3.5"), "--plan", "--output", "json", "--assume-free-mib", "24576"]).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["source"], "disk");
    assert_eq!(v["fits"], true);
    assert_eq!(v["bind"], "127.0.0.1:8080");
    assert_eq!(v["context"], 4096);
    assert!(v["kv_cache_bytes"].as_u64().unwrap() > 0);
    let o = bin().args(["--out", out.to_str().unwrap(), "launch", &fixture_dir("tiny-qwen3.5"), "--plan", "--access", "lan", "--assume-free-mib", "0"]).output().unwrap();
    let text = String::from_utf8_lossy(&o.stdout);
    assert!(text.contains("does not fit in free memory"), "{text}");
    assert!(text.contains("0.0.0.0:8080 (LAN, API key required)"), "{text}");
    assert!(!out.join("launch.json").exists());
}

#[test]
fn launch_status_and_stop_report_nothing_running() {
    let out = tmp("launch-status");
    let o = bin().args(["--out", out.to_str().unwrap(), "launch", "--status", "--output", "json"]).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&o.stdout).trim(), r#"{"running":false}"#);
    let o = bin().args(["--out", out.to_str().unwrap(), "launch", "--stop"]).output().unwrap();
    assert!(String::from_utf8_lossy(&o.stdout).contains("not running"));
}

#[test]
fn launch_without_yes_refuses_to_start_on_a_script() {
    let out = tmp("launch-noyes");
    let o = bin().args(["--out", out.to_str().unwrap(), "launch", &fixture_dir("tiny-qwen3.5"), "--no-tui", "--assume-free-mib", "24576"]).output().unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("--yes"));
}

#[cfg(any(target_os = "windows", target_os = "macos"))]
#[test]
fn doctor_on_a_machine_without_cuda_has_the_wgpu_fallback_built_in() {
    let o = bin().arg("doctor").output().unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    assert!(!text.contains("no wgpu support"), "{text}");
}

#[test]
fn connect_prints_a_config_for_every_app_and_check_reports_a_dead_server() {
    let out = tmp("connect");
    let o = bin().args(["--out", out.to_str().unwrap(), "connect", "pi", "--url", "http://127.0.0.1:9", "--model", "m"]).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stdout).contains("\"baseUrl\": \"http://127.0.0.1:9/v1\""));
    let o = bin().args(["--out", out.to_str().unwrap(), "connect", "codex", "--check", "--url", "http://127.0.0.1:9", "--model", "m", "--output", "json"]).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v[0]["passed"], false);
    let o = bin().args(["--out", out.to_str().unwrap(), "connect", "nope", "--url", "http://x", "--model", "m"]).output().unwrap();
    assert!(!o.status.success());
}
