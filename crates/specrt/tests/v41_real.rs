use specrt::family::Registry as Families;
use specrt::runtime::Runtime;
use specrt::spec::Spec;
use specrt::weights::Checkpoint;
use std::path::PathBuf;
use std::time::Instant;

fn dir(key: &str) -> Option<PathBuf> {
    std::env::var_os(key).map(PathBuf::from)
}

fn spec(folder: &std::path::Path) -> Spec {
    let config = std::fs::read_to_string(folder.join("config.json")).unwrap();
    let mut spec = Spec::from_hf_config_serving_in(Families::embedded(), &config).unwrap_or_else(|e| panic!("{e:#}"));
    spec.name = "v41-real-subset".into();
    spec.repo = folder.display().to_string();
    spec
}

fn reference(refs: &std::path::Path) -> (Vec<u32>, usize, Vec<f32>, Vec<f32>) {
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(refs.join("real.json")).unwrap()).unwrap();
    let tokens = meta["tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let floats = |f: &str| -> Vec<f32> { std::fs::read(refs.join(f)).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect() };
    (tokens, meta["layers"].as_u64().unwrap() as usize, floats("real.layers.bin"), floats("real.logits.bin"))
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

#[test]
#[ignore = "needs V41_REAL_DIR (scripts/v41_real_subset.py), V41_REAL_REF (scripts/v41_real_reference.py) and a CUDA GPU"]
fn the_real_v41_layers_match_the_reference_from_the_same_shards() {
    let (Some(folder), Some(refs)) = (dir("V41_REAL_DIR"), dir("V41_REAL_REF")) else { return };
    let spec = spec(&folder);
    let (tokens, layers, want_layers, want_logits) = reference(&refs);
    let mut rt = Runtime::load_batched(&spec, 2048, 1).unwrap_or_else(|e| panic!("{e:#}"));
    let started = Instant::now();
    let trace = rt.trace_prefill(&tokens).unwrap();
    eprintln!("traced prefill of {} tokens in {:?}", tokens.len(), started.elapsed());
    let per = trace.layers.len() / layers;
    assert_eq!(per, want_layers.len() / layers);
    let mut worst = 0f32;
    for l in 0..layers {
        let got = &trace.layers[l * per..(l + 1) * per];
        let want = &want_layers[l * per..(l + 1) * per];
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = max_abs(got, want);
        worst = worst.max(err / scale.max(1e-9));
        eprintln!("layer {l}: max abs {err:.4e} of max magnitude {scale:.4e}");
    }
    let vocab = want_logits.len() / tokens.len();
    let logits_err = max_abs(&trace.logits, &want_logits);
    let top = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let misses = (0..tokens.len()).filter(|r| top(&trace.logits[r * vocab..(r + 1) * vocab]) != top(&want_logits[r * vocab..(r + 1) * vocab])).count();
    eprintln!("logits: max abs {logits_err:.4e}, argmax misses {misses} of {}", tokens.len());
    assert!(worst < 5e-2, "relative worst layer error {worst}");
}

fn drop_cache(path: &std::path::Path) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let f = std::fs::File::open(path).unwrap();
        unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = path;
}

#[test]
#[ignore = "needs V41_REAL_DIR with the real engram shard"]
fn the_host_mapped_engram_gather_on_the_real_table_is_timed() {
    let Some(folder) = dir("V41_REAL_DIR") else { return };
    let mut s = spec(&folder);
    let ck = Checkpoint::open(&folder).unwrap().renamed(&s.tensors);
    ck.complete_prelude(&mut s, 0).unwrap();
    assert!(ck.hosts_prelude(&s, 0), "the 98 GB table must stay on the host");
    let tables = ck.host_prelude_tables(&s, 1, 1).unwrap();
    let weight = tables.iter().find(|t| t.weight == "table.weight").unwrap();
    let scale = tables.iter().find(|t| t.weight == "table.scale").unwrap();
    eprintln!("table rows {} row bytes {} scale row bytes {}", weight.rows, weight.row_bytes, scale.row_bytes);
    let shard = std::fs::canonicalize(folder.join("model-00047-of-00048.safetensors")).unwrap();
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut pick = |n: usize| -> Vec<i32> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % weight.rows as u64) as i32
            })
            .collect()
    };
    let mut out = Vec::new();
    for rows in [24usize, 24 * 16, 24 * 256] {
        let cold_ids = pick(rows);
        drop_cache(&shard);
        let t = Instant::now();
        ck.host_rows(weight, &cold_ids, &mut out).unwrap();
        ck.host_rows(scale, &cold_ids, &mut out).unwrap();
        let cold = t.elapsed();
        let t = Instant::now();
        ck.host_rows(weight, &cold_ids, &mut out).unwrap();
        ck.host_rows(scale, &cold_ids, &mut out).unwrap();
        let warm = t.elapsed();
        eprintln!("gather {rows} rows ({} tokens of 24): cold {:.3} ms, warm {:.3} ms", rows / 24, cold.as_secs_f64() * 1e3, warm.as_secs_f64() * 1e3);
    }
}

#[test]
#[ignore = "needs V41_REAL_DIR and a CUDA GPU"]
fn the_real_v41_subset_decodes_greedily_with_the_hosted_table() {
    let Some(folder) = dir("V41_REAL_DIR") else { return };
    let spec = spec(&folder);
    let tokens: Vec<u32> = (0..16).map(|i| 100 + i * 7).collect();
    let mut rt = Runtime::load_batched(&spec, 2048, 1).unwrap_or_else(|e| panic!("{e:#}"));
    let mut seq = tokens.clone();
    let vocab = spec.dims.vocab;
    let top = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let t = Instant::now();
    let logits = rt.prompt_logits(&seq).unwrap();
    eprintln!("prefill of {} tokens {:?}", seq.len(), t.elapsed());
    seq.push(top(&logits[logits.len() - vocab..]) as u32);
    let started = Instant::now();
    let steps = 16;
    for _ in 0..steps {
        let t = Instant::now();
        let logits = rt.prompt_logits(&seq).unwrap();
        seq.push(top(&logits[logits.len() - vocab..]) as u32);
        eprintln!("step at {} tokens: {:?}", seq.len() - 1, t.elapsed());
    }
    eprintln!("{steps} steps in {:?}: {:?}", started.elapsed(), &seq[tokens.len()..]);
}
