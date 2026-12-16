use super::*;
use crate::fake::{FakeFile, FakeServer, Script, publish_specs};

fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ib-specs-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn spec_text(name: &str, layers: u32) -> String {
    let base = EMBEDDED.iter().find(|(n, _)| *n == "qwen3-0.6b.kir").unwrap().1;
    base.replace("spec \"qwen3-0.6b\" {", &format!("spec \"{name}\" {{")).replace("count = 28;", &format!("count = {layers};"))
}

struct Rig {
    server: FakeServer,
    script: Script,
    cfg: SpecsConfig,
}

fn rig() -> Rig {
    let script = Script::default();
    let server = FakeServer::start(script.clone());
    let cfg = SpecsConfig { base: server.url.clone(), ..SpecsConfig::default() };
    Rig { server, script, cfg }
}

impl Rig {
    fn publish(&self, entries: &[(String, Vec<u8>)], etag: &str, commit: &str) {
        let refs: Vec<(&str, &[u8])> = entries.iter().map(|(p, b)| (p.as_str(), b.as_slice())).collect();
        publish_specs(&self.script, "v0l/inference-bench", &self.cfg.git_ref(), commit, etag, &refs);
    }

    fn commits_path(&self) -> String {
        format!("/repos/v0l/inference-bench/commits/{}", self.cfg.git_ref())
    }

    fn requests(&self) -> usize {
        self.server.requests.lock().unwrap().len()
    }
}

fn file(rel: &str, text: &str) -> (String, Vec<u8>) {
    (rel.to_string(), text.as_bytes().to_vec())
}

fn names(dir: &Path) -> Vec<String> {
    toml_files(dir).iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect()
}

#[test]
fn an_update_takes_good_specs_and_keeps_the_old_copy_of_a_bad_one() {
    let r = rig();
    let store = SpecStore::new(&temp("bad"));
    r.publish(&[file("a.kir", &spec_text("a", 2)), file("c.kir", &spec_text("c", 2))], "v1", "1111111aaaa");
    assert!(matches!(store.update(&r.cfg).unwrap(), Outcome::Updated(_)));
    r.publish(&[file("a.kir", &spec_text("a", 3)), file("b.kir", &spec_text("b", 4)), file("c.kir", "spec \"c\" {\n    broken = [\n}")], "v2", "2222222bbbb");
    let Outcome::Updated(changes) = store.update(&r.cfg).unwrap() else { panic!("expected an update") };
    assert_eq!(changes.added, vec!["b"]);
    assert_eq!(changes.updated, vec!["a"]);
    assert!(changes.removed.is_empty());
    assert_eq!(changes.skipped.len(), 1);
    assert_eq!(changes.skipped[0].0, "c.kir");
    assert_eq!(names(&store.current()), vec!["a.kir", "b.kir", "c.kir"]);
    assert_eq!(std::fs::read_to_string(store.current().join("c.kir")).unwrap(), spec_text("c", 2));
    assert!(std::fs::read_to_string(store.current().join("a.kir")).unwrap().contains("count = 3"));
    let g = store.generation().unwrap();
    assert_eq!((g.commit.as_deref(), g.source.as_str()), (Some("2222222bbbb"), "v0l/inference-bench@master"));
    assert!(store.state().last_ok);
}

#[test]
fn a_matching_etag_makes_no_change() {
    let r = rig();
    let data = temp("etag");
    let store = SpecStore::new(&data);
    r.publish(&[file("a.kir", &spec_text("a", 2))], "same", "c1");
    store.update(&r.cfg).unwrap();
    let before = store.generation().unwrap();
    assert_eq!(std::fs::read_to_string(data.join("specs/.etag")).unwrap(), "\"same\"");
    assert_eq!(store.update(&r.cfg).unwrap(), Outcome::Unchanged);
    assert_eq!(store.generation().unwrap(), before);
    assert!(store.history().is_empty());
    assert_eq!(store.state().last_result, "specs are up to date");
}

#[test]
fn traversal_names_nested_paths_and_non_toml_files_are_ignored() {
    let r = rig();
    let data = temp("traverse");
    let store = SpecStore::new(&data);
    let good = spec_text("good", 2);
    r.publish(
        &[
            file("good.kir", &good),
            file("../../../escape.kir", &spec_text("escape", 2)),
            file("sub/nested.kir", &spec_text("nested", 2)),
            file("notes.md", "hello"),
            file("run.sh", "rm -rf /"),
            file(".hidden.kir", &spec_text("hidden", 2)),
            file("we ird.kir", &spec_text("weird", 2)),
            ("../crates/specrt/specs/outside.kir".into(), good.as_bytes().to_vec()),
        ],
        "t",
        "c",
    );
    store.update(&r.cfg).unwrap();
    assert_eq!(names(&store.current()), vec!["good.kir"]);
    assert!(!data.join("escape.kir").exists() && !data.join("specs/escape.kir").exists());
    assert!(!store.current().join("sub").exists());
}

#[test]
fn files_and_downloads_over_the_size_caps_are_refused() {
    let r = rig();
    let store = SpecStore::new(&temp("cap"));
    let mut big = spec_text("big", 2);
    big.push_str(&format!("\n# {}\n", "x".repeat(4096)));
    r.publish(&[file("small.kir", &spec_text("small", 2)), file("big.kir", &big)], "c1", "c1");
    let cfg = SpecsConfig { max_spec: 2048, ..r.cfg.clone() };
    let Outcome::Updated(changes) = store.update(&cfg).unwrap() else { panic!() };
    assert_eq!(names(&store.current()), vec!["small.kir"]);
    assert_eq!(changes.skipped[0].0, "big.kir");
    let tiny = SpecsConfig { max_download: 64, ..r.cfg.clone() };
    let store2 = SpecStore::new(&temp("cap2"));
    assert!(store2.update(&tiny).is_err());
    assert!(!store2.current().exists());
    assert!(!store2.state().last_ok);
}

#[test]
fn a_repo_far_bigger_than_the_download_limit_still_updates_its_specs() {
    let r = rig();
    let store = SpecStore::new(&temp("bigrepo"));
    let whole_repo = vec![7u8; 2 << 20];
    for path in ["/v0l/inference-bench/tar.gz/refs/heads/master", "/repos/v0l/inference-bench/tarball/refs/heads/master"] {
        r.script.serve_file(FakeFile { path: path.into(), body: whole_repo.clone(), etag: Some("\"big\"".into()), status: None });
    }
    r.publish(&[file("a.kir", &spec_text("a", 2)), file("b.kir", &spec_text("b", 3))], "v1", "9999999ffff");
    let cfg = SpecsConfig { max_download: 64 << 10, ..r.cfg.clone() };
    assert!(whole_repo.len() as u64 > 10 * cfg.max_download);
    let Outcome::Updated(changes) = store.update(&cfg).unwrap() else { panic!("expected an update") };
    assert_eq!(changes.added, vec!["a", "b"]);
    assert_eq!(names(&store.current()), vec!["a.kir", "b.kir"]);
    assert_eq!(store.generation().unwrap().commit.as_deref(), Some("9999999ffff"));
    assert!(r.server.requests.lock().unwrap().iter().all(|q| !q.contains("tar")));
    assert!(store.state().last_ok);
}

#[test]
fn an_unchanged_commit_downloads_no_spec_files() {
    let r = rig();
    let store = SpecStore::new(&temp("nofiles"));
    r.publish(&[file("a.kir", &spec_text("a", 2))], "same", "c1");
    store.update(&r.cfg).unwrap();
    let before = r.requests();
    assert_eq!(store.update(&r.cfg).unwrap(), Outcome::Unchanged);
    assert_eq!(r.requests(), before + 1);
}

#[test]
fn a_failed_update_leaves_the_old_folder_in_place() {
    let r = rig();
    let data = temp("fail");
    let store = SpecStore::new(&data);
    r.publish(&[file("a.kir", &spec_text("a", 2))], "v1", "c1");
    store.update(&r.cfg).unwrap();
    let before = read_dir_files(&store.current());
    r.publish(&[file("a.kir", "spec \"a\" {\n    not_a_spec = 1;\n}")], "v2", "c2");
    assert_eq!(store.update(&r.cfg).unwrap(), Outcome::Unchanged);
    assert_eq!(read_dir_files(&store.current()), before);
    r.publish(&[file("a.kir", &spec_text("a", 7))], "v2b", "c2b");
    std::fs::write(store.root().join(".history"), "in the way").unwrap();
    assert!(store.update(&r.cfg).is_err());
    assert_eq!(read_dir_files(&store.current()), before);
    std::fs::remove_file(store.root().join(".history")).unwrap();
    r.script.serve_file(FakeFile { path: r.commits_path(), body: b"this is not a commit".to_vec(), etag: Some("\"v3\"".into()), status: None });
    assert!(store.update(&r.cfg).is_err());
    r.script.serve_file(FakeFile { path: r.commits_path(), status: Some(500), ..FakeFile::default() });
    assert!(store.update(&r.cfg).unwrap_err().to_string().contains("500"));
    assert_eq!(read_dir_files(&store.current()), before);
    assert_eq!(std::fs::read_to_string(data.join("specs/.etag")).unwrap(), "\"v2\"");
    let fresh = SpecStore::new(&temp("fail-fresh"));
    r.publish(&[file("a.kir", "spec \"a\" {\n    not_a_spec = 1;\n}")], "v4", "c4");
    assert!(fresh.update(&r.cfg).is_err());
    assert!(!fresh.current().exists());
    let leftovers: Vec<_> = std::fs::read_dir(store.root()).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with(".incoming")).collect();
    assert!(leftovers.is_empty());
}

#[test]
fn auto_update_off_makes_no_request() {
    let r = rig();
    let store = SpecStore::new(&temp("off"));
    r.publish(&[file("a.kir", &spec_text("a", 2))], "v1", "c1");
    let cfg = SpecsConfig { auto_update: false, ..r.cfg.clone() };
    assert_eq!(store.auto_update(&cfg).unwrap(), Outcome::Disabled);
    assert!(!store.due(&cfg, Utc::now()));
    assert_eq!(r.requests(), 0);
    assert!(store.generation().is_none());
}

#[test]
fn rollback_restores_the_previous_generation_and_history_keeps_three() {
    let r = rig();
    let store = SpecStore::new(&temp("rollback"));
    for n in 1..=5 {
        r.publish(&[file("a.kir", &spec_text("a", n))], &format!("v{n}"), &format!("commit{n}"));
        store.update(&r.cfg).unwrap();
    }
    assert_eq!(store.history().len(), KEEP_GENERATIONS);
    assert_eq!(store.generation().unwrap().commit.as_deref(), Some("commit5"));
    let back = store.rollback().unwrap();
    assert_eq!(back.commit.as_deref(), Some("commit4"));
    assert_eq!(store.generation().unwrap().commit.as_deref(), Some("commit4"));
    assert!(std::fs::read_to_string(store.current().join("a.kir")).unwrap().contains("count = 4"));
    store.rollback().unwrap();
    store.rollback().unwrap();
    assert_eq!(store.generation().unwrap().commit.as_deref(), Some("commit2"));
    assert!(store.rollback().is_err());
}

#[test]
fn a_removed_spec_is_reported_and_the_list_follows() {
    let r = rig();
    let store = SpecStore::new(&temp("removed"));
    r.publish(&[file("a.kir", &spec_text("a", 2)), file("b.kir", &spec_text("b", 2))], "v1", "c1");
    store.update(&r.cfg).unwrap();
    r.publish(&[file("a.kir", &spec_text("a", 2))], "v2", "c2");
    let Outcome::Updated(c) = store.update(&r.cfg).unwrap() else { panic!() };
    assert_eq!(c.removed, vec!["b"]);
    assert_eq!(c.summary(), "removed b");
}

#[test]
fn a_pinned_tag_fetches_the_tag_ref() {
    let cfg = SpecsConfig { tag: "v0.2.0".into(), base: "https://x".into(), ..SpecsConfig::default() };
    assert_eq!(cfg.url(), "https://x/repos/v0l/inference-bench/commits/refs/tags/v0.2.0");
    assert_eq!(cfg.source(), "v0l/inference-bench@v0.2.0");
    let branch = SpecsConfig { base: "https://x".into(), ..SpecsConfig::default() };
    assert_eq!(branch.url(), "https://x/repos/v0l/inference-bench/commits/refs/heads/master");
    assert_eq!(branch.contents_url("abc1234", Some("a.kir")), "https://x/repos/v0l/inference-bench/contents/crates/specrt/specs/a.kir?ref=abc1234");
}

#[test]
fn a_check_is_due_after_the_interval_or_when_the_source_changes() {
    let r = rig();
    let store = SpecStore::new(&temp("due"));
    let now = Utc::now();
    assert!(store.due(&r.cfg, now));
    r.publish(&[file("a.kir", &spec_text("a", 2))], "v1", "c1");
    store.update(&r.cfg).unwrap();
    assert!(!store.due(&r.cfg, Utc::now()));
    assert!(store.due(&r.cfg, Utc::now() + chrono::Duration::hours(25)));
    let tagged = SpecsConfig { tag: "v9".into(), ..r.cfg.clone() };
    assert!(store.due(&tagged, Utc::now()));
    assert!(!store.due(&SpecsConfig { update_hours: 0, ..r.cfg.clone() }, Utc::now() + chrono::Duration::days(9)));
}

fn put(dir: &Path, file: &str, text: &str) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join(file), text).unwrap();
}

fn kernel_text(name: &str) -> String {
    EMBEDDED.iter().find(|(n, _)| *n == "attention_split.kir").unwrap().1.replace("kir-kernel attention_split {", &format!("kir-kernel {name} {{"))
}

#[test]
fn a_downloaded_kernel_description_installs_and_is_listed() {
    let r = rig();
    let data = temp("kerneldesc");
    let store = SpecStore::new(&data);
    r.publish(&[file("attention_split.kir", &kernel_text("attention_split")), file("my_split.kir", &kernel_text("my_split"))], "v1", "c1");
    assert!(matches!(store.update(&r.cfg).unwrap(), Outcome::Updated(_)));
    let all = list(&layers(&store, &[], &[]));
    assert!(all.iter().any(|l| l.name == "my_split" && l.loadable()), "kernel description listed: {:?}", all.iter().map(|l| l.name.clone()).collect::<Vec<_>>());
    let texts: Vec<String> = kernel_files(&layers(&store, &[], &[])).into_iter().map(|(_, t)| t).collect();
    assert!(texts.iter().any(|t| t.contains("my_split")));
    let registry = specrt::kir_kernel::Registry::from_texts(texts.iter().map(String::as_str)).unwrap();
    assert!(registry.get("my_split").is_some());
    assert_eq!(registry.get("attention_split").unwrap().name, "attention_split");
    assert!(registry.descriptions().count() >= 9);
    install_families(&layers(&store, &[], &[]));
    assert!(specrt::kir_kernel::Registry::active().get("my_split").is_some());
}

#[test]
fn a_start_with_old_toml_specs_logs_each_warning_once() {
    let logs = crate::logging::test_logs();
    let data = temp("start-once");
    let folder = data.join("user-specs");
    std::fs::create_dir_all(&folder).unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/specs-llama3-rope");
    for f in std::fs::read_dir(&fixtures).unwrap().flatten() {
        std::fs::copy(f.path(), folder.join(f.file_name())).unwrap();
    }
    for n in 0..4 {
        std::fs::copy(fixtures.join("llama-3.2-1b.toml"), folder.join(format!("copy-{n}.toml"))).unwrap();
    }
    let layers = standard_layers(&data, std::slice::from_ref(&folder));
    list(&layers);
    list(&layers);
    let warned = logs.snapshot(tracing::Level::WARN, "");
    let mut counts = std::collections::BTreeMap::new();
    for e in warned.iter().filter(|e| e.target.starts_with("specrt::spec")) {
        *counts.entry(e.message.clone()).or_insert(0) += 1;
    }
    let toml_note = "a spec written as TOML loads in this release only; convert it with `inference-bench kirlang convert`";
    assert!(counts.get(toml_note).copied().unwrap_or(0) <= 1, "{counts:?}");
    assert!(specrt::notes::count("spec written as TOML") >= 5, "every old spec was counted");
    let repeated: Vec<_> = counts.iter().filter(|(_, n)| **n > 1).collect();
    assert!(repeated.is_empty(), "this process logged these more than once: {repeated:?}");
    let ours = folder.join("family-base.toml").display().to_string();
    let family: Vec<_> = warned.iter().filter(|e| e.message.starts_with("family specs do not parse") && e.field("file").is_some_and(|f| f.starts_with(&ours))).collect();
    assert_eq!(family.len(), 1, "the broken family-base is reported once with its file");
    assert_eq!(family[0].field("file"), Some(format!("{ours}:27").as_str()));
    let summary = logs.snapshot(tracing::Level::INFO, "repeated note");
    assert!(summary.iter().any(|e| e.field("note") == Some("spec written as TOML") && e.field("count").is_some_and(|c| c.parse::<usize>().unwrap() >= 5)), "{summary:?}");
}

#[test]
fn a_family_spec_that_does_not_parse_is_named_with_its_file_and_line() {
    let dir = temp("blame");
    let broken = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/specs-llama3-rope/family-base.toml");
    std::fs::copy(&broken, dir.join("family-base.toml")).unwrap();
    for (name, text) in specrt::spec::EMBEDDED.iter().filter(|(n, t)| !n.starts_with("family-base") && table_of(t).is_some_and(|t| specrt::family::is_family(&t))) {
        std::fs::write(dir.join(name), text).unwrap();
    }
    let layers = vec![SpecDir { path: dir.clone(), origin: SpecOrigin::Folder }];
    let files: Vec<(PathBuf, String)> = family_files(&layers).into_iter().map(|(p, t, _)| (p, t)).collect();
    assert!(specrt::family::Registry::from_texts(files.iter().map(|(_, t)| t.as_str())).is_err(), "the user's family-base.toml still has the old llama3 rope type");
    let named = blame(&files, |t| specrt::family::Registry::from_texts(t.iter().copied()).map(|_| ()));
    let text = std::fs::read_to_string(&broken).unwrap();
    let line = text.lines().position(|l| l.trim_start().starts_with("llama3 = \"llama3\"")).unwrap() + 1;
    assert_eq!(named, format!("{}:{line}", dir.join("family-base.toml").display()));
}

#[test]
fn a_kir_listing_downloads_installs_and_lists_with_a_legacy_toml_beside_it() {
    let r = rig();
    let data = temp("kirlisting");
    let store = SpecStore::new(&data);
    let base = EMBEDDED.iter().find(|(n, _)| *n == "family-qwen3.kir").unwrap().1;
    let legacy = kir::module::to_toml(&spec_text("legacy-one", 2)).unwrap();
    r.publish(&[file("family-qwen3.kir", base), file("fresh.kir", &spec_text("fresh", 3)), file("legacy-one.toml", &legacy)], "v1", "c1");
    let Outcome::Updated(c) = store.update(&r.cfg).unwrap() else { panic!() };
    assert_eq!(c.added.len(), 3, "{c:?}");
    assert_eq!(names(&store.current()), vec!["family-qwen3.kir", "fresh.kir", "legacy-one.toml"]);
    let all = list(&layers(&store, &[], &[]));
    for n in ["fresh", "legacy-one", "qwen3"] {
        assert!(all.iter().any(|l| l.name == n && l.loadable()), "{n}: {:?}", all.iter().map(|l| (l.name.clone(), l.problem.clone())).collect::<Vec<_>>());
    }
    assert!(!family_texts(&layers(&store, &[], &[])).is_empty());
}

#[test]
fn fetched_family_base_parses() {
    let base = EMBEDDED.iter().find(|(n, _)| *n == "family-base.kir").unwrap().1;
    let r = rig();
    let data = temp("familybase");
    let store = SpecStore::new(&data);
    r.publish(&[file("family-base.kir", base)], "v1", "c1");
    assert!(matches!(store.update(&r.cfg).unwrap(), Outcome::Updated(_)));
    let texts = family_texts(&layers(&store, &[], &[]));
    assert!(!texts.is_empty());
    specrt::family::Registry::from_texts(texts.iter().map(|(t, _)| t.as_str())).unwrap();
}

#[test]
fn a_folder_beats_the_cache_beats_embedded_beats_the_checkout() {
    let r = rig();
    let data = temp("priority");
    let store = SpecStore::new(&data);
    r.publish(&[file("qwen3-0.6b.kir", &spec_text("qwen3-0.6b", 5)), file("cached.kir", &spec_text("cached", 5))], "v1", "c1");
    store.update(&r.cfg).unwrap();
    let folder = data.join("mine");
    put(&folder, "q.kir", &spec_text("qwen3-0.6b", 1));
    let checkout = data.join("checkout");
    put(&checkout, "llama-3.2-1b.kir", &spec_text("llama-3.2-1b", 9));
    put(&checkout, "devonly.kir", &spec_text("devonly", 9));
    let all = list(&layers(&store, std::slice::from_ref(&folder), std::slice::from_ref(&checkout)));
    let by = |n: &str| all.iter().find(|l| l.name == n).unwrap();
    assert_eq!(all.iter().filter(|l| l.name == "qwen3-0.6b").count(), 1);
    assert_eq!(by("qwen3-0.6b").origin, SpecOrigin::Folder);
    assert!(matches!(by("cached").origin, SpecOrigin::Updated(_)));
    assert_eq!(by("llama-3.2-1b").origin, SpecOrigin::Embedded);
    assert_eq!(by("devonly").origin, SpecOrigin::Checkout);
    assert_eq!(by("qwen3-0.6b").origin.label(), "your folder");
    assert!(by("cached").origin.label().starts_with("updated from GitHub v0l/inference-bench@master (c1) at "));
    assert_eq!(find("qwen3-0.6b", &layers(&store, std::slice::from_ref(&folder), &[])), Some(folder.join("q.kir")));
    assert_eq!(std::fs::read_to_string(folder.join("q.kir")).unwrap(), spec_text("qwen3-0.6b", 1));
}

#[test]
fn a_spec_needing_a_newer_engine_is_listed_but_not_loadable_and_does_not_hide_an_older_one() {
    let data = temp("newer");
    let store = SpecStore::new(&data);
    let folder = data.join("mine");
    let future = spec_text("future", 2).replace("spec \"future\" {", "spec \"future\" {\n    min_engine = 99;\n    moe {\n        experts = 8;\n    }");
    put(&folder, "future.kir", &future);
    put(&folder, "q.kir", &spec_text("qwen3-0.6b", 2).replace("spec \"qwen3-0.6b\" {", "spec \"qwen3-0.6b\" {\n    min_engine = 99;"));
    let all = list(&layers(&store, &[folder], &[]));
    let f = all.iter().find(|l| l.name == "future").unwrap();
    assert!(!f.loadable());
    assert!(f.problem.as_deref().unwrap().contains("needs a newer inference-bench"));
    let q = all.iter().find(|l| l.name == "qwen3-0.6b").unwrap();
    assert!(q.loadable());
    assert_eq!(q.origin, SpecOrigin::Embedded);
    assert!(find("future", &layers(&store, &[], &[])).is_none());
}

#[test]
fn offline_uses_the_cache_then_the_embedded_snapshot() {
    let r = rig();
    let data = temp("offline");
    let store = SpecStore::new(&data);
    let fresh = list(&layers(&store, &[], &[]));
    assert_eq!(fresh.len(), EMBEDDED.len());
    assert!(fresh.iter().all(|l| l.origin == SpecOrigin::Embedded && l.loadable()));
    r.publish(&[file("qwen3-0.6b.kir", &spec_text("qwen3-0.6b", 3))], "v1", "c1");
    store.update(&r.cfg).unwrap();
    let dead = SpecsConfig { base: "http://127.0.0.1:9".into(), timeout: Duration::from_secs(2), ..r.cfg.clone() };
    assert!(store.update(&dead).is_err());
    let all = list(&layers(&store, &[], &[]));
    let q = all.iter().find(|l| l.name == "qwen3-0.6b").unwrap();
    assert!(matches!(q.origin, SpecOrigin::Updated(_)));
    assert!(all.iter().any(|l| l.name == "llama-3.2-1b" && l.origin == SpecOrigin::Embedded));
    let state = store.state();
    assert!(!state.last_ok && state.last_success.is_some());
}
