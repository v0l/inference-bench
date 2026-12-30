#![cfg(feature = "wgpu")]

use specrt::backends::Backend;
use specrt::backends::wgpu::{Buffer, Wgpu};
use specrt::gguf::{DeviceRows, GgmlType};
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

fn spec() -> Spec {
    Spec::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("specs/qwen3-0.6b.kir")).unwrap()
}

fn device() -> Wgpu {
    let w = Wgpu::new(None).expect("a real GPU adapter is required; lavapipe does not count");
    eprintln!("adapter {}", specrt::backends::Backend::description(&w));
    w
}

fn setup(spec: &Spec, ctx: usize) -> Wgpu {
    let mut w = device();
    let target = specrt::backends::Backend::limits(&w).target();
    w.compile(&wgsl::generate(spec, ctx, &target).unwrap()).unwrap();
    w
}

fn f32_buf(w: &Wgpu, v: &[f32]) -> Buffer {
    let b = w.alloc(v.len() as u64 * 4).unwrap();
    w.upload(&b, 0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    b
}

fn u32_buf(w: &Wgpu, v: &[u32]) -> Buffer {
    let b = w.alloc(v.len() as u64 * 4).unwrap();
    w.upload(&b, 0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    b
}

fn read_f32(w: &Wgpu, b: &Buffer, n: usize) -> Vec<f32> {
    w.download(b, 0, n as u64 * 4).unwrap().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn read_u32(w: &Wgpu, b: &Buffer, n: usize) -> Vec<u32> {
    w.download(b, 0, n as u64 * 4).unwrap().as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

fn half(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = ((bits >> 13) & 0x3ff) as u16;
    (sign | ((exp.clamp(1, 30) as u16) << 10) | man).to_le_bytes()
}

fn random_blocks(kind: GgmlType, rows: usize, cols: usize, rng: &mut Lcg) -> Vec<u8> {
    let (elems, bytes) = kind.block().unwrap();
    let blocks = rows * cols / elems;
    let mut out = Vec::new();
    for _ in 0..blocks {
        let mut b: Vec<u8> = (0..bytes).map(|_| rng.next() as u8).collect();
        let scale_at: &[usize] = match kind {
            GgmlType::Q8_0 => &[0],
            GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
            GgmlType::Q6K => &[208],
            _ => &[],
        };
        for &at in scale_at {
            let d = half(rng.unit() * 0.1 + 0.11);
            b[at..at + 2].copy_from_slice(&d);
        }
        if matches!(kind, GgmlType::Q8_0) {
            for chunk in b.as_chunks_mut::<34>().0.iter_mut() {
                chunk[..2].copy_from_slice(&half(rng.unit() * 0.1 + 0.11));
            }
        }
        out.extend(b);
    }
    out
}

fn dequant_on_gpu(w: &mut Wgpu, rows: &DeviceRows) -> Vec<f32> {
    let nrows = rows.rows.len();
    let data = w.alloc(rows.len_bytes() as u64).unwrap();
    w.upload(&data, 0, rows.data().as_ref());
    let table = u32_buf(w, &rows.rows);
    let out = w.alloc((nrows * rows.cols * 4) as u64).unwrap();
    let items = nrows * rows.cols;
    let groups = items.div_ceil(256) as u32;
    let t = specrt::backends::DeviceLimits {
        max_buffer_bytes: 0,
        max_binding_bytes: 0,
        max_storage_buffers: 0,
        max_workgroup_invocations: 256,
        max_workgroup_storage: 16 * 1024,
        max_workgroups_per_dimension: kir::target::CUDA_GRID_DIM,
        subgroup_size: 0,
        shader_f16: false,
        coop_matrix: false,
    };
    let grid = wgsl::grid_for(groups, t.max_workgroup_invocations, t.max_workgroups_per_dimension);
    let params = [nrows as u32, rows.cols as u32, 0, 0, 0, 0, 0, 0];
    go(w, "dequant", &[&data, &table, &out], params, grid);
    read_f32(w, &out, items)
}

fn go(w: &mut Wgpu, name: &str, buffers: &[&Buffer], params: [u32; 8], grid: [u32; 3]) {
    w.dispatch(name, buffers, params, grid).unwrap();
    w.submit().unwrap();
}

fn exact_dequant(kind: GgmlType, cols: usize) {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut w = setup(&spec(), 64);
    let rows = 5;
    let mut rng = Lcg(7 + cols as u64);
    let data = random_blocks(kind, rows, cols, &mut rng);
    let packed = DeviceRows::pack(kind, &data, rows, cols).unwrap();
    let got = dequant_on_gpu(&mut w, &packed);
    let mut mismatches = 0;
    let mut worst = 0f32;
    for r in 0..rows {
        let want = packed.row_f32(r);
        for c in 0..cols {
            let g = got[r * cols + c];
            if g.to_bits() != want[c].to_bits() {
                mismatches += 1;
                worst = worst.max((g - want[c]).abs());
            }
        }
    }
    assert_eq!(mismatches, 0, "{} differs from the CPU dequant in {mismatches} values, worst {worst}", kind.name());
}

#[test]
#[ignore = "needs a GPU adapter"]
fn q8_0_dequant_is_bit_exact_with_the_cpu() {
    exact_dequant(GgmlType::Q8_0, 1024);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn q4_k_dequant_is_bit_exact_with_the_cpu() {
    exact_dequant(GgmlType::Q4K, 1024);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn q5_k_dequant_is_bit_exact_with_the_cpu() {
    exact_dequant(GgmlType::Q5K, 1024);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn q6_k_dequant_is_bit_exact_with_the_cpu() {
    exact_dequant(GgmlType::Q6K, 1024);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn bf16_and_f16_rows_decode_exactly() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut w = setup(&spec(), 64);
    let mut rng = Lcg(3);
    let vals: Vec<u16> = (0..4 * 512).map(|_| specrt::weights::f32_to_bf16(rng.unit() * 3.0)).collect();
    let packed = DeviceRows::from_bf16(&vals, 512).unwrap();
    let got = dequant_on_gpu(&mut w, &packed);
    for r in 0..4 {
        assert_eq!(got[r * 512..(r + 1) * 512].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), packed.row_f32(r).iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
    let bytes: Vec<u8> = (0..2 * 512).flat_map(|_| half(rng.unit())).collect();
    let packed = DeviceRows::pack(GgmlType::F16, &bytes, 2, 512).unwrap();
    let got = dequant_on_gpu(&mut w, &packed);
    for r in 0..2 {
        assert_eq!(got[r * 512..(r + 1) * 512].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), packed.row_f32(r).iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len());
    let mut worst = 0f32;
    for (g, w) in got.iter().zip(want) {
        worst = worst.max((g - w).abs() / (1.0 + w.abs()));
    }
    assert!(worst <= tol, "{what}: worst relative error {worst} above {tol}");
}

fn run_linear(w: &mut Wgpu, rows: &DeviceRows, x: &[f32], tokens: usize, accumulate: Option<&[f32]>) -> Vec<f32> {
    let nrows = rows.rows.len();
    let data = w.alloc(rows.len_bytes() as u64).unwrap();
    w.upload(&data, 0, rows.data().as_ref());
    let table = u32_buf(w, &rows.rows);
    let xb = f32_buf(w, x);
    let yb = f32_buf(w, &accumulate.map_or_else(|| vec![0.0; tokens * nrows], |a| a.to_vec()));
    let (name, grid) = if tokens == 1 {
        if specrt::backends::Backend::limits(w).subgroup_size == 32 {
            (wgsl::sg_kernel_for(&rows.rows), [(nrows as u32).div_ceil(wgsl::SG_ROWS), 1, 1])
        } else {
            ("linear", [nrows as u32, 1, tokens as u32])
        }
    } else if tokens >= wgsl::TILE_MIN_TOKENS {
        (
            if specrt::backends::Backend::limits(w).coop_matrix { wgsl::coop_kernel_for(&rows.rows) } else { "linear_tile" },
            [nrows.div_ceil(wgsl::TILE_ROWS) as u32, 1, tokens.div_ceil(wgsl::TILE_TOKENS) as u32],
        )
    } else {
        ("linear_t8", [nrows as u32, 1, tokens.div_ceil(wgsl::LINEAR_TOKENS) as u32])
    };
    let params = [nrows as u32, rows.cols as u32, tokens as u32, 0, 0, accumulate.is_some() as u32, 0, 0];
    go(w, name, &[&xb, &yb, &data, &table], params, grid);
    read_f32(w, &yb, tokens * nrows)
}

fn linear_case(kind: GgmlType, tokens: usize) {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut w = setup(&spec(), 64);
    let (nrows, cols) = (37, 512);
    let mut rng = Lcg(11);
    let data = if kind == GgmlType::Bf16 { Vec::new() } else { random_blocks(kind, nrows, cols, &mut rng) };
    let packed = if kind == GgmlType::Bf16 {
        let v: Vec<u16> = (0..nrows * cols).map(|_| specrt::weights::f32_to_bf16(rng.unit())).collect();
        DeviceRows::from_bf16(&v, cols).unwrap()
    } else {
        DeviceRows::pack(kind, &data, nrows, cols).unwrap()
    };
    let x: Vec<f32> = (0..tokens * cols).map(|_| rng.unit()).collect();
    let weights: Vec<Vec<f32>> = (0..nrows).map(|r| packed.row_f32(r)).collect();
    let mut want = vec![0f32; tokens * nrows];
    for t in 0..tokens {
        for r in 0..nrows {
            want[t * nrows + r] = (0..cols).map(|c| weights[r][c] as f64 * x[t * cols + c] as f64).sum::<f64>() as f32;
        }
    }
    close(&run_linear(&mut w, &packed, &x, tokens, None), &want, 2e-4, &format!("linear {tokens}"));
    let base: Vec<f32> = (0..tokens * nrows).map(|_| rng.unit()).collect();
    let plus: Vec<f32> = want.iter().zip(&base).map(|(a, b)| a + b).collect();
    close(&run_linear(&mut w, &packed, &x, tokens, Some(&base)), &plus, 2e-4, &format!("linear accumulate {tokens}"));
}

#[test]
#[ignore = "needs a GPU adapter"]
fn linear_matches_a_cpu_matmul_for_bf16_at_one_and_many_tokens() {
    linear_case(GgmlType::Bf16, 1);
    linear_case(GgmlType::Bf16, 11);
    linear_case(GgmlType::Bf16, 70);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn linear_matches_a_cpu_matmul_for_q8_0_and_q4_k() {
    linear_case(GgmlType::Q8_0, 1);
    linear_case(GgmlType::Q8_0, 9);
    linear_case(GgmlType::Q4K, 1);
    linear_case(GgmlType::Q4K, 9);
    linear_case(GgmlType::Q6K, 1);
    linear_case(GgmlType::Q6K, 9);
    linear_case(GgmlType::Q5K, 1);
    linear_case(GgmlType::Q4K, 100);
    linear_case(GgmlType::Q8_0, 33);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn rmsnorm_matches_a_cpu_reference() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = spec();
    let mut w = setup(&s, 64);
    let h = s.dims.hidden;
    let mut rng = Lcg(5);
    let rows = 3;
    let x: Vec<f32> = (0..rows * h).map(|_| rng.unit() * 4.0).collect();
    let weight: Vec<f32> = (0..h).map(|_| rng.unit() + 1.5).collect();
    let (xb, wb, ob) = (f32_buf(&w, &x), f32_buf(&w, &weight), f32_buf(&w, &vec![0.0; rows * h]));
    go(&mut w, "rmsnorm", &[&xb, &wb, &ob], [0, 0, 0, 0, 0, 0, 0, 0], [rows as u32, 1, 1]);
    let mut want = Vec::new();
    for r in 0..rows {
        let row = &x[r * h..(r + 1) * h];
        let inv = 1.0 / (row.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / h as f64 + s.norm.eps).sqrt();
        want.extend(row.iter().zip(&weight).map(|(v, w)| (*w as f64 * (*v as f64 * inv)) as f32));
    }
    close(&read_f32(&w, &ob, rows * h), &want, 1e-5, "rmsnorm");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn swiglu_matches_a_cpu_reference() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = spec();
    let mut w = setup(&s, 64);
    let inter = s.dims.intermediate;
    let mut rng = Lcg(9);
    let tokens = 3;
    let gu: Vec<f32> = (0..tokens * 2 * inter).map(|_| rng.unit() * 5.0).collect();
    let (gb, ob) = (f32_buf(&w, &gu), f32_buf(&w, &vec![0.0; tokens * inter]));
    let items = tokens * inter;
    go(&mut w, "swiglu", &[&gb, &ob], [tokens as u32, 0, 0, 0, 0, 0, 0, 0], [items.div_ceil(256) as u32, 1, 1]);
    let mut want = vec![0f32; items];
    for t in 0..tokens {
        for i in 0..inter {
            let g = gu[t * 2 * inter + 2 * i] as f64;
            want[t * inter + i] = (g / (1.0 + (-g).exp()) * gu[t * 2 * inter + 2 * i + 1] as f64) as f32;
        }
    }
    close(&read_f32(&w, &ob, items), &want, 1e-5, "swiglu");
}

#[test]
#[ignore = "needs a GPU adapter; prints the memory bandwidth of the streaming swiglu kernel"]
fn swiglu_stream_bandwidth() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = spec();
    let mut w = setup(&s, 64);
    let inter = s.dims.intermediate;
    let tokens = (60_000 * 256) / inter;
    let items = tokens * inter;
    let (gb, ob) = (f32_buf(&w, &vec![0.5; tokens * 2 * inter]), f32_buf(&w, &vec![0.0; items]));
    let params = [tokens as u32, 0, 0, 0, 0, 0, 0, 0];
    let grid = [items.div_ceil(256) as u32, 1, 1];
    for _ in 0..5 {
        w.dispatch("swiglu", &[&gb, &ob], params, grid).unwrap();
    }
    w.submit().unwrap();
    read_f32(&w, &ob, 1);
    let reps = 50;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        w.dispatch("swiglu", &[&gb, &ob], params, grid).unwrap();
    }
    w.submit().unwrap();
    read_f32(&w, &ob, 1);
    let secs = t.elapsed().as_secs_f64() / reps as f64;
    let bytes = (items * 12) as f64;
    eprintln!("BANDWIDTH swiglu {:.0} MB per pass: {:.3} ms, {:.1} GB/s", bytes / 1e6, secs * 1e3, bytes / secs / 1e9);
    assert!(secs > 0.0);
}

fn rope_inv_freq(s: &Spec, i: usize) -> f64 {
    1.0 / s.theta().powf(2.0 * i as f64 / s.rotary_dim() as f64)
}

#[test]
#[ignore = "needs a GPU adapter"]
fn rope_with_qk_norm_and_the_kv_write_match_a_cpu_reference() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = spec();
    let ctx = 64;
    let mut w = setup(&s, ctx);
    let a = &s.attention;
    let (hd, rot) = (a.head_dim, s.rotary_dim());
    let rows = 3;
    let pos0 = 5;
    let row_len = s.qkv_rows();
    let mut rng = Lcg(21);
    let qkv: Vec<f32> = (0..rows * row_len).map(|_| rng.unit()).collect();
    let qn: Vec<f32> = (0..hd).map(|_| rng.unit() + 1.5).collect();
    let kn: Vec<f32> = (0..hd).map(|_| rng.unit() + 1.5).collect();
    let kv_len = a.kv_heads * ctx * hd;
    let (qb, qnb, knb) = (f32_buf(&w, &qkv), f32_buf(&w, &qn), f32_buf(&w, &kn));
    let (kc, vc) = (f32_buf(&w, &vec![0.0; kv_len]), f32_buf(&w, &vec![0.0; kv_len]));
    go(&mut w, "rope", &[&qb, &qnb, &knb, &kc, &vc], [pos0 as u32, 0, 0, 0, 0, 0, 0, 0], [(a.heads + 2 * a.kv_heads) as u32, rows as u32, 1]);
    let (gq, gk, gv) = (read_f32(&w, &qb, rows * row_len), read_f32(&w, &kc, kv_len), read_f32(&w, &vc, kv_len));
    let rot_head = |src: &[f32], norm: Option<&Vec<f32>>, pos: usize| -> Vec<f32> {
        let mut v: Vec<f32> = src.to_vec();
        if let Some(n) = norm {
            let inv = 1.0 / (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / hd as f64 + s.norm.eps).sqrt();
            v = v.iter().zip(n).map(|(x, w)| (*w as f64 * (*x as f64 * inv)) as f32).collect();
        }
        let base = v.clone();
        for d in 0..rot {
            let i = if d < rot / 2 { d } else { d - rot / 2 };
            let ang = pos as f64 * rope_inv_freq(&s, i);
            let (c, sn) = (ang.cos(), ang.sin());
            v[d] = if d < rot / 2 { (base[d] as f64 * c - base[d + rot / 2] as f64 * sn) as f32 } else { (base[d] as f64 * c + base[d - rot / 2] as f64 * sn) as f32 };
        }
        v
    };
    for r in 0..rows {
        for h in 0..a.heads {
            let at = r * row_len + h * hd;
            close(&gq[at..at + hd], &rot_head(&qkv[at..at + hd], Some(&qn), pos0 + r), 2e-4, "q rope");
        }
        for h in 0..a.kv_heads {
            let at = r * row_len + (a.heads + h) * hd;
            let slot = (h * ctx + pos0 + r) * hd;
            close(&gk[slot..slot + hd], &rot_head(&qkv[at..at + hd], Some(&kn), pos0 + r), 2e-4, "k cache");
            let at = r * row_len + (a.heads + a.kv_heads + h) * hd;
            close(&gv[slot..slot + hd], &qkv[at..at + hd], 0.0, "v cache");
        }
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn causal_attention_matches_a_cpu_softmax_reference() {
    causal_attention_case(200, 3);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn causal_attention_matches_a_cpu_reference_over_several_query_blocks_and_partial_key_tiles() {
    causal_attention_case(37, 83);
}

fn causal_attention_case(pos0: usize, rows: usize) {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = spec();
    let ctx = 300;
    let mut w = setup(&s, ctx);
    let a = &s.attention;
    let hd = a.head_dim;
    let row_len = s.qkv_rows();
    let mut rng = Lcg(33);
    let qkv: Vec<f32> = (0..rows * row_len).map(|_| rng.unit()).collect();
    let kv_len = a.kv_heads * ctx * hd;
    let kcache: Vec<f32> = (0..kv_len).map(|_| rng.unit()).collect();
    let vcache: Vec<f32> = (0..kv_len).map(|_| rng.unit()).collect();
    let (qb, kc, vc) = (f32_buf(&w, &qkv), f32_buf(&w, &kcache), f32_buf(&w, &vcache));
    let ob = f32_buf(&w, &vec![0.0; rows * a.heads * hd]);
    if specrt::backends::Backend::limits(&w).coop_matrix {
        go(&mut w, "flash_coop", &[&qb, &kc, &vc, &ob], [pos0 as u32, rows as u32, 0, 0, 0, 0, 0, 0], [a.heads as u32, (rows as u32).div_ceil(wgsl::FLASH_COOP_QUERIES), 1]);
    } else if specrt::backends::Backend::limits(&w).subgroup_size == 32 {
        go(&mut w, "flash", &[&qb, &kc, &vc, &ob], [pos0 as u32, rows as u32, 0, 0, 0, 0, 0, 0], [a.heads as u32, (rows as u32).div_ceil(wgsl::FLASH_TOKENS), 1]);
    } else {
        go(&mut w, "attention", &[&qb, &kc, &vc, &ob], [pos0 as u32, 0, 0, 0, 0, 0, 0, 0], [a.heads as u32, rows as u32, 1]);
    }
    let got = read_f32(&w, &ob, rows * a.heads * hd);
    let mut want = vec![0f32; rows * a.heads * hd];
    for t in 0..rows {
        let len = pos0 + t + 1;
        for h in 0..a.heads {
            let kvh = h / (a.heads / a.kv_heads);
            let q = &qkv[t * row_len + h * hd..t * row_len + (h + 1) * hd];
            let scores: Vec<f64> = (0..len).map(|k| (0..hd).map(|d| q[d] as f64 * kcache[(kvh * ctx + k) * hd + d] as f64).sum::<f64>() / (hd as f64).sqrt()).collect();
            let m = scores.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = scores.iter().map(|x| (x - m).exp()).collect();
            let z: f64 = e.iter().sum();
            for d in 0..hd {
                want[(t * a.heads + h) * hd + d] = ((0..len).map(|k| e[k] * vcache[(kvh * ctx + k) * hd + d] as f64).sum::<f64>() / z) as f32;
            }
        }
    }
    close(&got, &want, 2e-4, "attention");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn argmax_picks_the_greedy_token_and_gumbel_sampling_is_seeded() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = spec();
    let mut w = setup(&s, 64);
    let vocab = s.dims.vocab;
    let mut rng = Lcg(77);
    let logits: Vec<f32> = (0..vocab).map(|_| rng.unit() * 3.0).collect();
    let want = logits.iter().enumerate().fold(0, |b, (i, v)| if *v > logits[b] { i } else { b }) as u32;
    let lb = f32_buf(&w, &logits);
    let tb = u32_buf(&w, &[0; 4]);
    go(&mut w, "argmax", &[&lb, &tb], [0, 0, 0, 0, 1, 0, 0, 0], [1, 1, 1]);
    assert_eq!(read_u32(&w, &tb, 4)[1], want);
    let hot = 2.0f32.to_bits();
    let mut sample = |seed: u32| {
        go(&mut w, "argmax", &[&lb, &tb], [0, hot, seed, 3, 2, 0, 0, 0], [1, 1, 1]);
        read_u32(&w, &tb, 4)[2]
    };
    let a = sample(5);
    assert_eq!(a, sample(5));
    assert!((0..8).map(&mut sample).collect::<std::collections::HashSet<_>>().len() > 1);
}

#[test]
fn iq_quant_ggufs_are_refused_on_wgpu_with_a_named_reason() {
    let mut s = spec();
    s.iq_quants = true;
    assert_eq!(wgsl::unsupported(&s).as_deref(), Some("IQ quant types need the CUDA engine"));
}

#[test]
fn unsupported_features_are_named() {
    let s = Spec::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.8-27b-nvfp4-exact.toml")).unwrap();
    let why = wgsl::unsupported(&s).unwrap();
    assert!(why.contains("not yet on wgpu"), "{why}");
    assert!(wgsl::unsupported(&spec()).is_none());
}

#[test]
fn generated_wgsl_has_no_unfilled_slots() {
    for k in wgsl::generate(&spec(), 128, &kir::Target::wgpu_baseline()).unwrap() {
        assert!(!k.source.contains("{{"), "{} has an unfilled slot", k.name);
    }
}

#[test]
fn the_kir_dequant_gemm_needs_shader_f16_and_is_built_from_the_same_builder() {
    let plain = wgsl::generate(&spec(), 128, &kir::Target::wgpu_baseline()).unwrap();
    assert!(!plain.iter().any(|k| k.name == "qkv_mma"));
    let f16 = kir::Target::wgpu_baseline().with_feature(kir::Feature::ShaderF16);
    let with = wgsl::generate(&spec(), 128, &f16).unwrap();
    let qkv = with.iter().find(|k| k.name == "qkv_mma").expect("qkv_mma on a ShaderF16 target");
    assert!(qkv.source.starts_with("enable f16;"));
    let report = specrt::codegen::kernels_report(&spec(), &f16).unwrap();
    assert!(report.contains("== family DequantF16"), "{report}");
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.8-27b-nvfp4.toml");
    let nvfp4 = Spec::load(&path).unwrap();
    let report = specrt::codegen::kernels_report(&nvfp4, &f16).unwrap();
    assert!(report.contains("gate_up_f4w ("), "{report}");
    for block in ["BatchRowsMma", "BlockScaledFp4Mma", "Fp8ActMma", "Fp4Gemv"] {
        assert!(report.contains(&format!("block {block} ")), "{block} not refused by name");
    }
}

#[test]
#[ignore = "needs a GPU adapter with shader-f16"]
fn kir_dequant_gemm_matches_a_cpu_matmul() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut w = device();
    let target = specrt::backends::Backend::limits(&w).target();
    if !target.has(kir::Feature::ShaderF16) {
        eprintln!("adapter has no shader-f16, skipped");
        return;
    }
    let s = spec();
    w.compile(&wgsl::generate(&s, 64, &target).unwrap()).unwrap();
    let shape = specrt::codegen::linear_shape(&s, "qkv");
    let (n, k, tokens) = (shape.n, shape.k, 5usize);
    let mut rng = Lcg(5);
    let wv: Vec<u16> = (0..n * k).map(|_| specrt::weights::f32_to_bf16(rng.unit() * 0.1)).collect();
    let x: Vec<f32> = (0..tokens * k).map(|_| rng.unit()).collect();
    let words: Vec<u32> = wv.chunks(2).map(|p| p[0] as u32 | (p[1] as u32) << 16).collect();
    let wb = u32_buf(&w, &words);
    let sb = u32_buf(&w, &[0]);
    let bias = f32_buf(&w, &[0.0]);
    let xb = f32_buf(&w, &x);
    let out = f32_buf(&w, &vec![0.0; tokens * n]);
    let t = kir::gemm::DEQUANT_TILE;
    go(&mut w, "qkv_mma", &[&wb, &sb, &bias, &xb, &out], [tokens as u32, 0, 0, 0, 0, 0, 0, 0], [(n as u32).div_ceil(t), (tokens as u32).div_ceil(t), 1]);
    let got = read_f32(&w, &out, tokens * n);
    let f16 = |v: f32| {
        let b = v.to_bits();
        let r = (b + 0x0fff + ((b >> 13) & 1)) & !0x1fff;
        f32::from_bits(r)
    };
    let want: Vec<f32> = (0..tokens * n)
        .map(|i| {
            let (m, r) = (i / n, i % n);
            (0..k).map(|c| f16(specrt::weights::bf16_to_f32(wv[r * k + c])) as f64 * f16(x[m * k + c]) as f64).sum::<f64>() as f32
        })
        .collect();
    close(&got, &want, 1e-3, "kir dequant gemm");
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

fn gguf_dir() -> std::path::PathBuf {
    dirs::home_dir().unwrap().join(".cache/specrt-gguf")
}

fn cuda_reference(spec: &Spec, greedy: usize) -> (Vec<f32>, Vec<u32>) {
    let dir = dirs::home_dir().unwrap().join(".cache/specrt-wgpu-ref");
    let id = Path::new(&spec.repo).file_name().map_or(spec.name.clone(), |f| f.to_string_lossy().replace('/', "_"));
    let logits_path = dir.join(format!("{id}.{}.logits.bin", spec.name));
    let tokens_path = dir.join(format!("{id}.{}.tokens.txt", spec.name));
    if let (Ok(l), Ok(t)) = (std::fs::read(&logits_path), std::fs::read_to_string(&tokens_path)) {
        let logits = l.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let tokens: Vec<u32> = t.lines().map(|x| x.parse().unwrap()).collect();
        if tokens.len() >= greedy {
            return (logits, tokens);
        }
    }
    let mut rt = specrt::runtime::Runtime::load(spec, 256).expect("a CUDA GPU, or a reference in ~/.cache/specrt-wgpu-ref copied from a CUDA machine");
    let l = rt.prompt_logits(&PROMPT).unwrap();
    let g = rt.generate(&PROMPT, 64, specrt::runtime::Sampling::GREEDY).unwrap().tokens;
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(&logits_path, l.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    std::fs::write(&tokens_path, g.iter().map(|t| format!("{t}\n")).collect::<String>()).unwrap();
    (l, g)
}

fn compare_with_cuda(spec: &Spec, mean_bound: f64, max_bound: f64, greedy: usize, require_equal: bool) {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let vocab = spec.dims.vocab;
    let (cuda_logits, cuda_tokens) = cuda_reference(spec, greedy);
    let be = device();
    let mut dense = specrt::backends::dense::Dense::load(be, spec, 256).unwrap();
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
#[ignore = "needs a GPU adapter, the CUDA backend and Qwen3-0.6B in the HF cache"]
fn qwen3_bf16_logits_match_cuda_and_greedy_64_tokens_are_equal() {
    compare_with_cuda(&spec(), 1e-4, 1e-3, 64, true);
}

#[test]
#[ignore = "needs a GPU adapter, Qwen3-0.6B in the HF cache and the CUDA reference tokens in ~/.cache/specrt-wgpu-ref"]
fn two_wgpu_stages_split_at_layer_14_give_the_cuda_greedy_text() {
    use specrt::backends::dense::{Dense, StageInput, StageOutput};
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = spec();
    let (_, cuda_tokens) = cuda_reference(&s, 64);
    let mut first = Dense::load_stage(device(), &s, 256, 1, 0, 14).unwrap();
    let mut last = Dense::load_stage(device(), &s, 256, 1, 14, 28).unwrap();
    let step = |first: &mut Dense<Wgpu>, last: &mut Dense<Wgpu>, pos: usize, tokens: &[u32], decode: bool| -> u32 {
        let StageOutput::Hidden(h) = first.stage_forward(0, pos, StageInput::Tokens(tokens), decode, false).unwrap() else { panic!("the first stage returns hidden rows") };
        let StageOutput::Token(t) = last.stage_forward(0, pos, StageInput::Hidden(&h), decode, true).unwrap() else { panic!("the last stage returns a token") };
        t
    };
    let mut got = vec![step(&mut first, &mut last, 0, &PROMPT, false)];
    while got.len() < 64 {
        let pos = PROMPT.len() + got.len() - 1;
        let next = step(&mut first, &mut last, pos, &[*got.last().unwrap()], true);
        got.push(next);
    }
    assert_eq!(got, cuda_tokens[..64], "staged wgpu greedy text differs from CUDA");
}

#[test]
#[ignore = "needs a GPU adapter, the CUDA backend and the Qwen3-0.6B Q4_K_M GGUF in ~/.cache/specrt-gguf"]
fn qwen3_q4_k_m_gguf_logits_match_cuda_within_the_kl_bound() {
    let s = Spec::from_gguf_file(&gguf_dir().join("Qwen3-0.6B-Q4_K_M.gguf")).unwrap();
    compare_with_cuda(&s, 1e-3, 1e-2, 32, false);
}

#[test]
#[ignore = "needs the CUDA backend and the Qwen2.5-7B Q4_K_M GGUF; writes the reference the Metal test reads"]
fn write_the_qwen2_5_7b_q4_k_m_cuda_reference() {
    let s = Spec::from_gguf_file(&gguf_dir().join("Qwen2.5-7B-Instruct-Q4_K_M.gguf")).unwrap();
    let (logits, tokens) = cuda_reference(&s, 32);
    assert!(!logits.is_empty() && tokens.len() >= 32);
}

#[test]
#[ignore = "needs a GPU adapter, the CUDA backend and the Llama-3.2-1B Q4_K_M GGUF in ~/.cache/specrt-gguf"]
fn llama_3_2_1b_q4_k_m_gguf_logits_match_cuda_within_the_kl_bound() {
    let s = Spec::from_gguf_file(&gguf_dir().join("Llama-3.2-1B-Instruct-Q4_K_M.gguf")).unwrap();
    compare_with_cuda(&s, 1e-3, 1e-2, 32, false);
}

#[test]
#[ignore = "needs a GPU adapter and Qwen3-0.6B in the HF cache; prints tokens per second"]
fn qwen3_bf16_speed_on_wgpu() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = spec();
    let be = device();
    let name = specrt::backends::Backend::description(&be);
    let mut dense = specrt::backends::dense::Dense::load(be, &s, 1200).unwrap();
    let prompt: Vec<u32> = (0..1024).map(|i| 1000 + (i * 7919) % 50000).collect();
    let warm = dense.generate(&prompt[..64], 4, specrt::runtime::Sampling::GREEDY).unwrap();
    let _ = warm;
    let out = dense.generate(&prompt, 33, specrt::runtime::Sampling::GREEDY).unwrap();
    let decode = 32.0 / out.decode_secs;
    let prefill = 1024.0 / out.prefill_secs;
    eprintln!("SPEED {name}: prefill 1024 tokens {:.2}s ({prefill:.0} tok/s), decode {decode:.1} tok/s", out.prefill_secs);
    assert!(decode > 0.0 && prefill > 0.0);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn the_live_target_matches_the_adapter_features() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let w = device();
    let info = w.info();
    let target = specrt::backends::Backend::limits(&w).target();
    let adapter_has = info.subgroup_min_size > 0 && (info.subgroup_min_size == info.subgroup_max_size || (info.subgroup_min_size <= 32 && info.subgroup_max_size >= 32));
    eprintln!("subgroup size {}..{} target subgroups {}", info.subgroup_min_size, info.subgroup_max_size, target.has(kir::Feature::Subgroups));
    if target.has(kir::Feature::Subgroups) {
        assert!(adapter_has);
        assert!(target.warp_size == info.subgroup_min_size || target.warp_size == 32);
    } else {
        assert_eq!(target.warp_size, 1);
    }
    let k = wgsl::generate(&spec(), 64, &target).unwrap();
    let norm = k.iter().find(|k| k.name == "rmsnorm").unwrap();
    assert_eq!(norm.source.contains("subgroupAdd"), target.has(kir::Feature::Subgroups));
}

#[test]
#[ignore = "needs a GPU adapter"]
fn rmsnorm_without_subgroups_matches_a_cpu_reference_on_the_same_adapter() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = spec();
    let mut w = device();
    let mut target = specrt::backends::Backend::limits(&w).target();
    target.features &= !(1 << kir::Feature::Subgroups as u32);
    target.warp_size = 1;
    let kernels = wgsl::generate(&s, 64, &target).unwrap();
    assert!(!kernels.iter().find(|k| k.name == "rmsnorm").unwrap().source.contains("subgroupAdd"));
    w.compile(&kernels).unwrap();
    let h = s.dims.hidden;
    let mut rng = Lcg(5);
    let rows = 3;
    let x: Vec<f32> = (0..rows * h).map(|_| rng.unit() * 4.0).collect();
    let weight: Vec<f32> = (0..h).map(|_| rng.unit() + 1.5).collect();
    let (xb, wb, ob) = (f32_buf(&w, &x), f32_buf(&w, &weight), f32_buf(&w, &vec![0.0; rows * h]));
    go(&mut w, "rmsnorm", &[&xb, &wb, &ob], [0, 0, 0, 0, 0, 0, 0, 0], [rows as u32, 1, 1]);
    let mut want = Vec::new();
    for r in 0..rows {
        let row = &x[r * h..(r + 1) * h];
        let inv = 1.0 / (row.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / h as f64 + s.norm.eps).sqrt();
        want.extend(row.iter().zip(&weight).map(|(v, w)| (*w as f64 * (*v as f64 * inv)) as f32));
    }
    close(&read_f32(&w, &ob, rows * h), &want, 1e-5, "rmsnorm tree");
}

#[test]
#[ignore = "needs a GPU adapter; prints linear_coop time per dispatch for llama.cpp comparison"]
fn linear_coop_time_per_dispatch() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut w = setup(&spec(), 64);
    if !specrt::backends::Backend::limits(&w).coop_matrix {
        return;
    }
    let tokens = 512usize;
    let mut rng = Lcg(5);
    for kind in [GgmlType::Bf16, GgmlType::Q4K, GgmlType::Q6K] {
        for (nrows, cols) in [(4096usize, 1024usize), (6144, 1024), (1024, 3072), (18944, 3584), (4096, 14336)] {
            let data = if kind == GgmlType::Bf16 { Vec::new() } else { random_blocks(kind, nrows, cols, &mut rng) };
            let packed = if kind == GgmlType::Bf16 {
                let v: Vec<u16> = (0..nrows * cols).map(|_| specrt::weights::f32_to_bf16(rng.unit())).collect();
                DeviceRows::from_bf16(&v, cols).unwrap()
            } else {
                DeviceRows::pack(kind, &data, nrows, cols).unwrap()
            };
            let bytes = packed.len_bytes() as f64;
            let wd = w.alloc(packed.len_bytes() as u64).unwrap();
            w.upload(&wd, 0, packed.data().as_ref());
            let table = u32_buf(&w, &packed.rows);
            let x: Vec<f32> = (0..tokens * cols).map(|_| rng.unit()).collect();
            let xb = f32_buf(&w, &x);
            let yb = f32_buf(&w, &vec![0.0; tokens * nrows]);
            let params = [nrows as u32, cols as u32, tokens as u32, 0, 0, 0, 0, 0];
            let grid = [nrows.div_ceil(kir::wgsl::COOP_ROWS as usize) as u32, 1, tokens.div_ceil(kir::wgsl::COOP_TOKENS as usize) as u32];
            for _ in 0..3 {
                w.dispatch("linear_coop", &[&xb, &yb, &wd, &table], params, grid).unwrap();
            }
            w.submit().unwrap();
            let reps = 30;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                w.dispatch("linear_coop", &[&xb, &yb, &wd, &table], params, grid).unwrap();
            }
            w.submit().unwrap();
            let s = t.elapsed().as_secs_f64() / reps as f64;
            let flops = 2.0 * tokens as f64 * nrows as f64 * cols as f64;
            println!("coop {:5} m={nrows} n={tokens} k={cols}: {:.3} ms {:.2} TFLOP/s {:.1} GB/s weights", kind.name(), s * 1e3, flops / s / 1e12, bytes / s / 1e9);
        }
    }
}

#[test]
#[ignore = "needs a GPU adapter; prints linear_sg time per dispatch"]
fn linear_sg_time_per_dispatch() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut w = setup(&spec(), 64);
    if specrt::backends::Backend::limits(&w).subgroup_size == 0 {
        return;
    }
    let mut rng = Lcg(7);
    for kind in [GgmlType::Bf16, GgmlType::Q4K, GgmlType::Q6K] {
        for (nrows, cols) in [(4608usize, 3584usize), (18944, 3584), (3584, 18944)] {
            let data = if kind == GgmlType::Bf16 { Vec::new() } else { random_blocks(kind, nrows, cols, &mut rng) };
            let packed = if kind == GgmlType::Bf16 {
                let v: Vec<u16> = (0..nrows * cols).map(|_| specrt::weights::f32_to_bf16(rng.unit())).collect();
                DeviceRows::from_bf16(&v, cols).unwrap()
            } else {
                DeviceRows::pack(kind, &data, nrows, cols).unwrap()
            };
            let bytes = packed.len_bytes() as f64;
            let wd = w.alloc(packed.len_bytes() as u64).unwrap();
            w.upload(&wd, 0, packed.data().as_ref());
            let table = u32_buf(&w, &packed.rows);
            let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
            let xb = f32_buf(&w, &x);
            let yb = f32_buf(&w, &vec![0.0; nrows]);
            let params = [nrows as u32, cols as u32, 1, 0, 0, 0, 0, 0];
            let grid = [(nrows as u32).div_ceil(wgsl::SG_ROWS), 1, 1];
            for _ in 0..3 {
                w.dispatch(wgsl::sg_kernel_for(&packed.rows), &[&xb, &yb, &wd, &table], params, grid).unwrap();
            }
            w.submit().unwrap();
            let reps = 100;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                w.dispatch(wgsl::sg_kernel_for(&packed.rows), &[&xb, &yb, &wd, &table], params, grid).unwrap();
            }
            w.submit().unwrap();
            let s = t.elapsed().as_secs_f64() / reps as f64;
            println!("sg {:5} m={nrows} k={cols}: {:.3} ms {:.1} GB/s weights", kind.name(), s * 1e3, bytes / s / 1e9);
        }
    }
}
