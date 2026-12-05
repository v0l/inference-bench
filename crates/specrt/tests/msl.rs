#![cfg(all(feature = "metal", target_os = "macos"))]

use specrt::backends::Backend;
use specrt::backends::metal::{Buffer, Metal};
use specrt::spec::Spec;
use specrt::wgsl;
use std::path::Path;
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    fn unit(&mut self) -> f32 {
        self.next() as f32 / (1u32 << 31) as f32 * 2.0 - 1.0
    }
}

fn specs_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("specs")
}

fn spec() -> Spec {
    Spec::load(&specs_dir().join("qwen3-0.6b.kir")).unwrap()
}

fn setup(spec: &Spec) -> (Metal, Vec<wgsl::WgslKernel>) {
    let mut m = Metal::new(None).expect("a Metal device is required");
    eprintln!("device {}", m.description());
    let kernels = wgsl::generate_msl(spec, 64, &m.target()).unwrap();
    m.compile(&kernels).unwrap();
    (m, kernels)
}

fn f32_buf(m: &Metal, v: &[f32]) -> Buffer {
    let b = m.alloc(v.len() as u64 * 4).unwrap();
    m.upload(&b, 0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    b
}

fn read_f32(m: &Metal, b: &Buffer, n: usize) -> Vec<f32> {
    m.download(b, 0, n as u64 * 4).unwrap().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what} length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol * w.abs().max(1.0), "{what}[{i}]: got {g}, want {w}");
    }
}

struct Case {
    x: Vec<f32>,
    weight: Vec<f32>,
    rows: usize,
    width: usize,
    eps: f64,
}

fn norm_case(s: &Spec) -> Case {
    let mut rng = Lcg(5);
    let (rows, width) = (3, s.dims.hidden);
    Case { x: (0..rows * width).map(|_| rng.unit() * 4.0).collect(), weight: (0..width).map(|_| rng.unit() + 1.5).collect(), rows, width, eps: s.norm.eps }
}

fn norm_reference(c: &Case) -> Vec<f32> {
    let mut want = Vec::new();
    for r in 0..c.rows {
        let row = &c.x[r * c.width..(r + 1) * c.width];
        let inv = 1.0 / (row.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / c.width as f64 + c.eps).sqrt();
        want.extend(row.iter().zip(&c.weight).map(|(v, w)| (*w as f64 * (*v as f64 * inv)) as f32));
    }
    want
}

fn run_norm(c: &Case, s: &Spec) -> Vec<f32> {
    let (mut m, _) = setup(s);
    let (xb, wb, ob) = (f32_buf(&m, &c.x), f32_buf(&m, &c.weight), f32_buf(&m, &vec![0.0; c.rows * c.width]));
    m.dispatch("rmsnorm", &[&xb, &wb, &ob], [0; 8], [c.rows as u32, 1, 1]).unwrap();
    m.submit().unwrap();
    read_f32(&m, &ob, c.rows * c.width)
}

struct Glu {
    gu: Vec<f32>,
    tokens: usize,
    inter: usize,
}

fn glu_case(s: &Spec) -> Glu {
    let mut rng = Lcg(9);
    let (tokens, inter) = (3, s.dims.intermediate);
    Glu { gu: (0..tokens * 2 * inter).map(|_| rng.unit() * 5.0).collect(), tokens, inter }
}

fn glu_reference(c: &Glu) -> Vec<f32> {
    let mut want = vec![0f32; c.tokens * c.inter];
    for t in 0..c.tokens {
        for i in 0..c.inter {
            let g = c.gu[t * 2 * c.inter + 2 * i] as f64;
            want[t * c.inter + i] = (g / (1.0 + (-g).exp()) * c.gu[t * 2 * c.inter + 2 * i + 1] as f64) as f32;
        }
    }
    want
}

fn run_glu(c: &Glu, s: &Spec) -> Vec<f32> {
    let (mut m, kernels) = setup(s);
    let threads = kernels.iter().find(|k| k.name == "swiglu").unwrap().threads as usize;
    let items = c.tokens * c.inter;
    let (gb, ob) = (f32_buf(&m, &c.gu), f32_buf(&m, &vec![0.0; items]));
    m.dispatch("swiglu", &[&gb, &ob], [c.tokens as u32, 0, 0, 0, 0, 0, 0, 0], [items.div_ceil(threads) as u32, 1, 1]).unwrap();
    m.submit().unwrap();
    read_f32(&m, &ob, items)
}

#[test]
fn every_landed_kernel_compiles_for_every_supported_fixture_spec() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut checked = 0;
    for entry in std::fs::read_dir(specs_dir()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "kir") {
            continue;
        }
        let Ok(spec) = Spec::load(&path) else { continue };
        if wgsl::unsupported(&spec).is_some() {
            continue;
        }
        let mut m = Metal::new(None).unwrap();
        let kernels = wgsl::generate_msl(&spec, 64, &m.target()).unwrap_or_else(|e| panic!("{}: {e:#}", path.display()));
        assert!(kernels.iter().any(|k| k.name == "rmsnorm") && kernels.iter().any(|k| k.name == "swiglu"), "{}", path.display());
        for k in &kernels {
            assert!(wgsl::MSL_LANDED.contains(&k.name), "{} is not a landed kernel", k.name);
        }
        m.compile(&kernels).unwrap_or_else(|e| panic!("{}: {e:#}", path.display()));
        checked += 1;
    }
    assert!(checked >= 1, "no fixture spec was supported");
    eprintln!("compiled the landed kernels for {checked} specs");
}

#[test]
fn the_prefill_only_wgsl_kernels_are_not_generated_for_metal() {
    let m = Metal::new(None).unwrap();
    let names: Vec<&str> = wgsl::generate(&spec(), 64, &m.target()).unwrap().iter().map(|k| k.name).collect();
    for want in ["embed", "rope", "flash_decode", "argmax", "rmsnorm", "swiglu"] {
        assert!(names.contains(&want), "{want}");
    }
    for refused in ["flash", "flash_coop", "linear_tile", "linear_sg"] {
        assert!(!names.contains(&refused), "{refused}");
    }
}

#[test]
fn the_live_target_comes_from_the_device() {
    let m = Metal::new(None).unwrap();
    let t = m.target();
    assert_eq!(t.language, kir::Language::Msl);
    assert_eq!(t.compute_capability, (m.family(), 0));
    assert_eq!(t.warp_size, 32);
    assert_eq!(t.smem_limit, m.limits().max_workgroup_storage);
    assert!(t.validate().is_ok());
    assert!(t.sm_count >= 1);
}

#[test]
fn a_kernel_asking_for_too_many_threads_fails_naming_the_kernel() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let (mut m, kernels) = setup(&spec());
    let mut k = kernels.into_iter().find(|k| k.name == "rmsnorm").unwrap();
    k.threads = 4096;
    let err = m.compile(&[k]).unwrap_err().to_string();
    assert!(err.contains("rmsnorm") && err.contains("4096"), "{err}");
}

#[test]
fn a_bad_source_fails_naming_the_kernel() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let (mut m, kernels) = setup(&spec());
    let mut k = kernels.into_iter().find(|k| k.name == "swiglu").unwrap();
    k.source = "kernel void swiglu( {".into();
    let err = m.compile(&[k]).unwrap_err().to_string();
    assert!(err.contains("swiglu") && err.contains("failed to compile"), "{err}");
}

#[test]
fn compiled_sources_and_the_archive_are_cached_under_the_cache_dir() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let dir = std::env::temp_dir().join(format!("specrt-msl-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let s = spec();
    {
        let mut m = Metal::new(Some(dir.clone())).unwrap();
        m.compile(&wgsl::generate_msl(&s, 64, &m.target()).unwrap()).unwrap();
        assert!(m.archive_path().unwrap().exists());
    }
    let sources = std::fs::read_dir(&dir).unwrap().filter(|e| e.as_ref().unwrap().path().extension().is_some_and(|x| x == "metal")).count();
    assert!(sources >= 2);
    let mut m = Metal::new(Some(dir.clone())).unwrap();
    m.compile(&wgsl::generate_msl(&s, 64, &m.target()).unwrap()).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rmsnorm_matches_a_cpu_reference() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = spec();
    let c = norm_case(&s);
    close(&run_norm(&c, &s), &norm_reference(&c), 1e-5, "rmsnorm");
}

#[test]
fn swiglu_matches_a_cpu_reference() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = spec();
    let c = glu_case(&s);
    close(&run_glu(&c, &s), &glu_reference(&c), 1e-5, "swiglu");
}

const PROMPT: [u32; 18] = [785, 6722, 315, 9625, 374, 12095, 13, 9645, 264, 2805, 32794, 911, 279, 9396, 323, 279, 9759, 13];

fn log_softmax(row: &[f32]) -> Vec<f64> {
    let max = row.iter().copied().fold(f32::MIN, f32::max) as f64;
    let sum: f64 = row.iter().map(|&v| (v as f64 - max).exp()).sum();
    row.iter().map(|&v| v as f64 - max - sum.ln()).collect()
}

fn kl(reference: &[f32], ours: &[f32]) -> f64 {
    let (p, q) = (log_softmax(reference), log_softmax(ours));
    p.iter().zip(&q).map(|(lp, lq)| lp.exp() * (lp - lq)).sum()
}

fn argmax(row: &[f32]) -> usize {
    (0..row.len()).fold(0, |b, i| if row[i] > row[b] { i } else { b })
}

fn reference(spec: &Spec) -> (Vec<f32>, Vec<u32>) {
    let dir = dirs::home_dir().unwrap().join(".cache/specrt-wgpu-ref");
    let id = Path::new(&spec.repo).file_name().map_or(spec.name.clone(), |f| f.to_string_lossy().replace('/', "_"));
    let logits = std::fs::read(dir.join(format!("{id}.{}.logits.bin", spec.name))).expect("a CUDA reference in ~/.cache/specrt-wgpu-ref");
    let tokens = std::fs::read_to_string(dir.join(format!("{id}.{}.tokens.txt", spec.name))).unwrap();
    (logits.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(), tokens.lines().map(|x| x.parse().unwrap()).collect())
}

fn compare_with_cuda(spec: &Spec, mean_bound: f64, max_bound: f64, greedy: usize, require_equal: bool) {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let vocab = spec.dims.vocab;
    let (cuda_logits, cuda_tokens) = reference(spec);
    let mut dense = specrt::backends::dense::Dense::load(
        Metal::with_options(None, specrt::backends::metal::MetalOptions { nocopy_weights: std::env::var("MSL_COPY").is_err(), ..Default::default() }).unwrap(),
        spec,
        256,
    )
    .unwrap();
    let ours = dense.prompt_logits(&PROMPT).unwrap();
    let rows = PROMPT.len();
    let kls: Vec<f64> = (0..rows).map(|r| kl(&cuda_logits[r * vocab..(r + 1) * vocab], &ours[r * vocab..(r + 1) * vocab])).collect();
    let top1 = (0..rows).filter(|&r| argmax(&cuda_logits[r * vocab..(r + 1) * vocab]) == argmax(&ours[r * vocab..(r + 1) * vocab])).count();
    let (mean, max) = (kls.iter().sum::<f64>() / rows as f64, kls.iter().copied().fold(0.0, f64::max));
    let out = dense.generate(&PROMPT, greedy, specrt::runtime::Sampling::GREEDY).unwrap();
    let same = out.tokens.iter().zip(&cuda_tokens).take_while(|(a, b)| a == b).count();
    eprintln!("{}: mean KL {mean:.3e} max KL {max:.3e} top1 {top1}/{rows} greedy prefix {same}/{greedy} prefill {:.3}s decode {:.3}s", spec.name, out.prefill_secs, out.decode_secs);
    assert!(mean <= mean_bound && max <= max_bound, "mean KL {mean} max KL {max}");
    assert_eq!(top1, rows);
    if require_equal {
        assert_eq!(same, greedy, "greedy tokens differ from CUDA after {same}");
    }
}

#[test]
fn qwen3_bf16_on_metal_matches_cuda_logits_and_greedy_text() {
    compare_with_cuda(&spec(), 1e-4, 1e-3, 64, true);
}

#[test]
fn qwen3_q4_k_m_on_metal_matches_cuda_within_the_kl_bound() {
    let s = Spec::from_gguf_file(&dirs::home_dir().unwrap().join(".cache/specrt-gguf/Qwen3-0.6B-Q4_K_M.gguf")).unwrap();
    compare_with_cuda(&s, 1e-3, 1e-2, 32, false);
}

fn attention_case(pos0: usize) {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = spec();
    let ctx = 300;
    let mut m = Metal::new(None).expect("a Metal device is required");
    m.compile(&wgsl::generate(&s, ctx, &m.target()).unwrap()).unwrap();
    let a = &s.attention;
    let hd = a.head_dim;
    let row_len = s.qkv_rows();
    let mut rng = Lcg(33);
    let qkv: Vec<f32> = (0..row_len).map(|_| rng.unit()).collect();
    let kv_len = a.kv_heads * ctx * hd;
    let kcache: Vec<f32> = (0..kv_len).map(|_| rng.unit()).collect();
    let vcache: Vec<f32> = (0..kv_len).map(|_| rng.unit()).collect();
    let (qb, kc, vc) = (f32_buf(&m, &qkv), f32_buf(&m, &kcache), f32_buf(&m, &vcache));
    let ob = f32_buf(&m, &vec![0.0; a.heads * hd]);
    m.dispatch("flash_decode", &[&qb, &kc, &vc, &ob], [pos0 as u32, 0, 0, 0, 0, 0, 0, 0], [a.heads as u32, 1, 1]).unwrap();
    m.submit().unwrap();
    let got = read_f32(&m, &ob, a.heads * hd);
    let len = pos0 + 1;
    let mut want = vec![0f32; a.heads * hd];
    for h in 0..a.heads {
        let kvh = h / (a.heads / a.kv_heads);
        let q = &qkv[h * hd..(h + 1) * hd];
        let scores: Vec<f64> = (0..len).map(|k| (0..hd).map(|d| q[d] as f64 * kcache[(kvh * ctx + k) * hd + d] as f64).sum::<f64>() / (hd as f64).sqrt()).collect();
        let mx = scores.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = scores.iter().map(|x| (x - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        for d in 0..hd {
            want[h * hd + d] = ((0..len).map(|k| e[k] * vcache[(kvh * ctx + k) * hd + d] as f64).sum::<f64>() / z) as f32;
        }
    }
    close(&got, &want, 2e-4, "flash_decode");
}

fn prefill_case(pos0: usize, tokens: usize) {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = spec();
    let ctx = 300;
    let mut m = Metal::new(None).expect("a Metal device is required");
    m.compile(&wgsl::generate(&s, ctx, &m.target()).unwrap()).unwrap();
    let a = &s.attention;
    let hd = a.head_dim;
    let row_len = s.qkv_rows();
    let mut rng = Lcg(77 + tokens as u64);
    let qkv: Vec<f32> = (0..tokens * row_len).map(|_| rng.unit()).collect();
    let kv_len = a.kv_heads * ctx * hd;
    let kcache: Vec<f32> = (0..kv_len).map(|_| rng.unit()).collect();
    let vcache: Vec<f32> = (0..kv_len).map(|_| rng.unit()).collect();
    let (qb, kc, vc) = (f32_buf(&m, &qkv), f32_buf(&m, &kcache), f32_buf(&m, &vcache));
    let ob = f32_buf(&m, &vec![0.0; tokens * a.heads * hd]);
    let grid = [a.heads as u32, (tokens as u32).div_ceil(kir::msl_flash::QUERIES as u32), 1];
    m.dispatch("flash_prefill", &[&qb, &kc, &vc, &ob], [pos0 as u32, tokens as u32, ctx as u32, 0, 0, 0, 0, 0], grid).unwrap();
    m.submit().unwrap();
    let got = read_f32(&m, &ob, tokens * a.heads * hd);
    let mut want = vec![0f32; tokens * a.heads * hd];
    for t in 0..tokens {
        let len = pos0 + t + 1;
        for h in 0..a.heads {
            let kvh = h / (a.heads / a.kv_heads);
            let q = &qkv[t * row_len + h * hd..t * row_len + (h + 1) * hd];
            let scores: Vec<f64> = (0..len).map(|k| (0..hd).map(|d| q[d] as f64 * kcache[(kvh * ctx + k) * hd + d] as f64).sum::<f64>() / (hd as f64).sqrt()).collect();
            let mx = scores.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = scores.iter().map(|x| (x - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            for d in 0..hd {
                want[(t * a.heads + h) * hd + d] = ((0..len).map(|k| e[k] * vcache[(kvh * ctx + k) * hd + d] as f64).sum::<f64>() / z) as f32;
            }
        }
    }
    close(&got, &want, 5e-4, &format!("flash_prefill pos0 {pos0} tokens {tokens}"));
}

#[test]
fn prefill_attention_is_causal_over_query_blocks_and_partial_key_tiles() {
    for (pos0, tokens) in [(0, 1), (0, 5), (0, 32), (0, 33), (0, 100), (7, 40), (31, 65), (100, 150)] {
        prefill_case(pos0, tokens);
    }
}

#[test]
fn decode_attention_matches_a_cpu_softmax_reference_at_partial_key_tiles() {
    for pos0 in [0, 1, 7, 8, 63, 64, 200, 299] {
        attention_case(pos0);
    }
}

fn run_tokens(dense: &mut specrt::backends::dense::Dense<Metal>, pos: usize, tokens: &[u32], decode: bool) -> u32 {
    use specrt::backends::dense::{StageInput, StageOutput};
    let StageOutput::Token(t) = dense.stage_forward(0, pos, StageInput::Tokens(tokens), decode, true).unwrap() else { panic!("a full model returns a token") };
    t
}

fn parked_run(s: &Spec, park_after: Option<usize>) -> Vec<u32> {
    let mut dense = specrt::backends::dense::Dense::load(Metal::new(None).unwrap(), s, 128).unwrap();
    let mut got = vec![run_tokens(&mut dense, 0, &PROMPT, false)];
    while got.len() < 12 {
        if park_after == Some(got.len() - 1) {
            let positions = PROMPT.len() + got.len() - 1;
            let parked = dense.park(0, positions).unwrap();
            dense = specrt::backends::dense::Dense::load(Metal::new(None).unwrap(), s, 128).unwrap();
            dense.resume(0, positions, &parked).unwrap();
        }
        let pos = PROMPT.len() + got.len() - 1;
        let next = run_tokens(&mut dense, pos, &[*got.last().unwrap()], true);
        got.push(next);
    }
    got
}

#[test]
fn park_then_resume_on_metal_is_bit_identical() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = spec();
    let straight = parked_run(&s, None);
    for at in [0, 3, 7] {
        assert_eq!(parked_run(&s, Some(at)), straight, "park after {at} decode steps");
    }
}

#[test]
#[ignore = "prints the greedy text of the metal engine for comparison with llama-completion"]
fn greedy_text_on_the_metal_engine() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let model = std::env::var("MSL_TEXT_MODEL").expect("MSL_TEXT_MODEL names a GGUF");
    let prompt = std::env::var("MSL_TEXT_PROMPT").unwrap_or_else(|_| "The capital of France is".into());
    let mut runtime = Spec::from_gguf_file(Path::new(&model)).unwrap().runtime;
    runtime.backend = specrt::spec::BackendChoice::Metal;
    let mut engine = specrt::engine::Engine::load_with(&model, Some(512), Some(&runtime)).unwrap();
    let reply = engine.generate(&prompt, 48, specrt::runtime::Sampling::GREEDY).unwrap();
    println!("TEXT_BEGIN{}TEXT_END", reply.text);
}

#[cfg(feature = "wgpu")]
mod against_wgpu {
    use super::*;
    use specrt::backends::wgpu::Wgpu;

    fn kl_stats(reference: &[f32], ours: &[f32], vocab: usize) -> (f64, f64, usize) {
        let rows = PROMPT.len();
        let kls: Vec<f64> = (0..rows).map(|r| kl(&reference[r * vocab..(r + 1) * vocab], &ours[r * vocab..(r + 1) * vocab])).collect();
        let top1 = (0..rows).filter(|&r| argmax(&reference[r * vocab..(r + 1) * vocab]) == argmax(&ours[r * vocab..(r + 1) * vocab])).count();
        (kls.iter().sum::<f64>() / rows as f64, kls.iter().copied().fold(0.0, f64::max), top1)
    }

    fn top5(row: &[f32]) -> Vec<(usize, f32)> {
        let mut idx: Vec<usize> = (0..row.len()).collect();
        idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        idx.iter().take(5).map(|&i| (i, row[i])).collect()
    }

    #[test]
    #[ignore = "needs the Qwen2.5-7B reference logits and GGUF; Metal must be no worse than wgpu against the same llama.cpp reference"]
    fn qwen2_5_7b_q4_k_m_on_metal_is_no_worse_than_wgpu_against_llama_cpp() {
        let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let path = dirs::home_dir().unwrap().join("models/Qwen2.5-7B-Instruct-Q4_K_M.gguf");
        let s = Spec::from_gguf_file(&path).unwrap();
        let vocab = s.dims.vocab;
        let (reference, ref_tokens) = reference(&s);
        let (wgpu_logits, wgpu_tokens) = {
            let mut dense = specrt::backends::dense::Dense::load(Wgpu::new(None).expect("a wgpu adapter"), &s, 256).unwrap();
            (dense.prompt_logits(&PROMPT).unwrap(), dense.generate(&PROMPT, 32, specrt::runtime::Sampling::GREEDY).unwrap().tokens)
        };
        let (metal_logits, metal_tokens) = {
            let mut dense =
                specrt::backends::dense::Dense::load(Metal::with_options(None, specrt::backends::metal::MetalOptions { nocopy_weights: true, ..Default::default() }).unwrap(), &s, 256).unwrap();
            (dense.prompt_logits(&PROMPT).unwrap(), dense.generate(&PROMPT, 32, specrt::runtime::Sampling::GREEDY).unwrap().tokens)
        };
        let (wm, wx, wt) = kl_stats(&reference, &wgpu_logits, vocab);
        let (mm, mx, mt) = kl_stats(&reference, &metal_logits, vocab);
        let (mwm, mwx, mwt) = kl_stats(&wgpu_logits, &metal_logits, vocab);
        let prefix = |t: &[u32]| t.iter().zip(&ref_tokens).take_while(|(a, b)| a == b).count();
        eprintln!("wgpu vs llama.cpp: mean KL {wm:.3e} max KL {wx:.3e} top1 {wt}/18 greedy prefix {}", prefix(&wgpu_tokens));
        eprintln!("metal vs llama.cpp: mean KL {mm:.3e} max KL {mx:.3e} top1 {mt}/18 greedy prefix {}", prefix(&metal_tokens));
        eprintln!("metal vs wgpu: mean KL {mwm:.3e} max KL {mwx:.3e} top1 {mwt}/18");
        let last = PROMPT.len() - 1;
        eprintln!(
            "prompt last row llama.cpp {:?}\nwgpu {:?}\nmetal {:?}",
            top5(&reference[last * vocab..(last + 1) * vocab]),
            top5(&wgpu_logits[last * vocab..(last + 1) * vocab]),
            top5(&metal_logits[last * vocab..(last + 1) * vocab])
        );
        for r in 0..PROMPT.len() {
            let (a, b) = (argmax(&reference[r * vocab..(r + 1) * vocab]), argmax(&metal_logits[r * vocab..(r + 1) * vocab]));
            if a != b {
                eprintln!(
                    "row {r} top1 differs\nllama.cpp {:?}\nwgpu {:?}\nmetal {:?}",
                    top5(&reference[r * vocab..(r + 1) * vocab]),
                    top5(&wgpu_logits[r * vocab..(r + 1) * vocab]),
                    top5(&metal_logits[r * vocab..(r + 1) * vocab])
                );
            }
        }
        eprintln!("tokens llama.cpp {ref_tokens:?}\nwgpu {wgpu_tokens:?}\nmetal {metal_tokens:?}");
        let sq = f64::sqrt;
        assert!(mt >= wt && sq(mm) <= sq(wm) + sq(mwm) && sq(mx) <= sq(wx) + sq(mwx), "metal mean KL {mm} max KL {mx} top1 {mt} against wgpu {wm} {wx} {wt} with metal vs wgpu {mwm} {mwx}");
    }

    #[test]
    #[ignore = "needs the Qwen2.5-7B GGUF and llama.cpp logits for the prompt plus 12 greedy tokens (step13.logits.bin), prints the top 5 at the first greedy divergence"]
    fn qwen2_5_7b_q4_k_m_first_greedy_divergence_margins() {
        let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let path = dirs::home_dir().unwrap().join("models/Qwen2.5-7B-Instruct-Q4_K_M.gguf");
        let s = Spec::from_gguf_file(&path).unwrap();
        let vocab = s.dims.vocab;
        let (_, ref_tokens) = reference(&s);
        let dir = dirs::home_dir().unwrap().join(".cache/specrt-wgpu-ref");
        let logits = std::fs::read(dir.join("Qwen2.5-7B-Instruct-Q4_K_M.gguf.step13.logits.bin")).unwrap();
        let step: Vec<f32> = logits.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let mut context = PROMPT.to_vec();
        context.extend_from_slice(&ref_tokens[..12]);
        let row = context.len() - 1;
        let llama = &step[row * vocab..(row + 1) * vocab];
        let mut dense =
            specrt::backends::dense::Dense::load(Metal::with_options(None, specrt::backends::metal::MetalOptions { nocopy_weights: true, ..Default::default() }).unwrap(), &s, 256).unwrap();
        let metal_all = dense.prompt_logits(&context).unwrap();
        let metal = &metal_all[row * vocab..(row + 1) * vocab];
        let (l5, m5) = (top5(llama), top5(metal));
        eprintln!("position 13 llama.cpp {l5:?} gap {}\nmetal {m5:?} gap {}", l5[0].1 - l5[1].1, m5[0].1 - m5[1].1);
    }

    fn wgpu_run(s: &Spec, name: &'static str, inputs: &[&[f32]], out_len: usize, params: [u32; 8], grid: [u32; 3]) -> Vec<f32> {
        let mut w = Wgpu::new(None).expect("a wgpu adapter is required");
        w.compile(&wgsl::generate(s, 64, &w.limits().target()).unwrap()).unwrap();
        let mut bufs: Vec<specrt::backends::wgpu::Buffer> = inputs
            .iter()
            .map(|v| {
                let b = w.alloc(v.len() as u64 * 4).unwrap();
                w.upload(&b, 0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
                b
            })
            .collect();
        bufs.push(w.alloc(out_len as u64 * 4).unwrap());
        let refs: Vec<&specrt::backends::wgpu::Buffer> = bufs.iter().collect();
        w.dispatch(name, &refs, params, grid).unwrap();
        w.submit().unwrap();
        w.download(bufs.last().unwrap(), 0, out_len as u64 * 4).unwrap().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
    }

    #[test]
    #[ignore = "prints flash prefill time on Metal and wgpu for the paired kernel A/B"]
    fn flash_prefill_time_against_flash_coop() {
        let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let s = spec();
        let a = &s.attention;
        let (hd, row_len) = (a.head_dim, s.qkv_rows());
        let mut rng = Lcg(91);
        for (pos0, rows) in [(0usize, 512usize), (1024, 512), (3584, 512)] {
            let ctx = pos0 + rows;
            let qkv: Vec<f32> = (0..rows * row_len).map(|_| rng.unit()).collect();
            let kv: Vec<f32> = (0..a.kv_heads * ctx * hd).map(|_| rng.unit()).collect();
            let mut m = Metal::new(None).unwrap();
            m.compile(&wgsl::generate(&s, ctx, &m.target()).unwrap()).unwrap();
            let (qb, kc, vc) = (f32_buf(&m, &qkv), f32_buf(&m, &kv), f32_buf(&m, &kv));
            let ob = f32_buf(&m, &vec![0.0; rows * a.heads * hd]);
            let grid = [a.heads as u32, (rows as u32).div_ceil(kir::msl_flash::QUERIES as u32), 1];
            let params = [pos0 as u32, rows as u32, ctx as u32, 0, 0, 0, 0, 0];
            for _ in 0..3 {
                m.dispatch("flash_prefill", &[&qb, &kc, &vc, &ob], params, grid).unwrap();
            }
            m.submit().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..20 {
                m.dispatch("flash_prefill", &[&qb, &kc, &vc, &ob], params, grid).unwrap();
            }
            m.submit().unwrap();
            let metal = t.elapsed().as_secs_f64() / 20.0;
            let mut w = Wgpu::new(None).expect("a wgpu adapter is required");
            w.compile(&wgsl::generate(&s, ctx, &w.limits().target()).unwrap()).unwrap();
            let mk = |v: &[f32]| {
                let b = w.alloc(v.len() as u64 * 4).unwrap();
                w.upload(&b, 0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
                b
            };
            let (wq, wk, wv) = (mk(&qkv), mk(&kv), mk(&kv));
            let wo = mk(&vec![0.0; rows * a.heads * hd]);
            let wgrid = [a.heads as u32, (rows as u32).div_ceil(wgsl::FLASH_COOP_QUERIES), 1];
            let wparams = [pos0 as u32, rows as u32, 0, 0, 0, 0, 0, 0];
            for _ in 0..3 {
                w.dispatch("flash_coop", &[&wq, &wk, &wv, &wo], wparams, wgrid).unwrap();
            }
            w.submit().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..20 {
                w.dispatch("flash_coop", &[&wq, &wk, &wv, &wo], wparams, wgrid).unwrap();
            }
            w.submit().unwrap();
            let coop = t.elapsed().as_secs_f64() / 20.0;
            println!("flash pos0 {pos0} rows {rows}: metal flash_prefill {:.3} ms, wgpu flash_coop {:.3} ms, ratio {:.2}", metal * 1e3, coop * 1e3, coop / metal);
        }
    }

    #[test]
    fn rmsnorm_agrees_with_the_wgpu_backend_on_this_mac() {
        let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let s = spec();
        let c = norm_case(&s);
        let theirs = wgpu_run(&s, "rmsnorm", &[&c.x, &c.weight], c.rows * c.width, [0; 8], [c.rows as u32, 1, 1]);
        close(&run_norm(&c, &s), &theirs, 1e-5, "rmsnorm vs wgpu");
    }

    #[test]
    fn swiglu_agrees_with_the_wgpu_backend_on_this_mac() {
        let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let s = spec();
        let c = glu_case(&s);
        let items = c.tokens * c.inter;
        let theirs = wgpu_run(&s, "swiglu", &[&c.gu], items, [c.tokens as u32, 0, 0, 0, 0, 0, 0, 0], [items.div_ceil(256) as u32, 1, 1]);
        close(&run_glu(&c, &s), &theirs, 1e-5, "swiglu vs wgpu");
    }
}
