#![cfg(all(feature = "metal", target_os = "macos"))]

use specrt::backends::Backend;
use specrt::backends::metal::Metal;
use specrt::gguf::{DeviceRows, GgmlType};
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

fn half(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = ((bits >> 13) & 0x3ff) as u16;
    (sign | ((exp.clamp(1, 30) as u16) << 10) | man).to_le_bytes()
}

fn random_blocks(kind: GgmlType, rows: usize, cols: usize, rng: &mut Lcg) -> Vec<u8> {
    let (elems, bytes) = kind.block().unwrap();
    let mut out = Vec::new();
    for _ in 0..rows * cols / elems {
        let mut b: Vec<u8> = (0..bytes).map(|_| rng.next() as u8).collect();
        let at: &[usize] = match kind {
            GgmlType::Q4K => &[0, 2],
            GgmlType::Q6K => &[208],
            _ => &[],
        };
        for &a in at {
            b[a..a + 2].copy_from_slice(&half(rng.unit() * 0.1 + 0.11));
        }
        out.extend(b);
    }
    out
}

fn to_half(v: f32) -> f32 {
    let bits = v.to_bits();
    let sign = bits & 0x8000_0000;
    let abs = f32::from_bits(bits & 0x7fff_ffff);
    if abs >= 65520.0 {
        return f32::from_bits(sign | 0x7f80_0000);
    }
    let exp = ((abs.to_bits() >> 23) as i32 - 127).max(-14);
    let ulp = 2.0f32.powi(exp - 10);
    let q = abs / ulp;
    let floor = q.floor();
    let diff = q - floor;
    let r = if diff > 0.5 || (diff == 0.5 && floor % 2.0 == 1.0) { floor + 1.0 } else { floor };
    f32::from_bits(sign | (r * ulp).to_bits())
}

fn bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn run(be: &mut Metal, weights: &[u8], table: Option<&[u32]>, w: &[f32], x: &[f32], n: usize, k: usize, tokens: usize, residual: bool, bias: Option<&[f32]>) -> Vec<f32> {
    let key = specrt::wgsl::GemvKey { bf16: table.is_none(), n, k, residual, bias: bias.is_some(), format: None };
    let (kernel, launch) = specrt::wgsl::msl_gemm(&be.target(), key).unwrap();
    be.compile(&[kernel]).unwrap();
    let wb = be.alloc_weights(&[weights], false).unwrap();
    let mut buffers = vec![&wb];
    let tb;
    if let Some(t) = table {
        tb = be.alloc(t.len() as u64 * 4).unwrap();
        be.upload(&tb, 0, &t.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        buffers.push(&tb);
    }
    let bb;
    if let Some(b) = bias {
        bb = be.alloc(b.len() as u64 * 4).unwrap();
        be.upload(&bb, 0, &bytes_f32(b));
        buffers.push(&bb);
    }
    let xb = be.alloc(x.len() as u64 * 4).unwrap();
    be.upload(&xb, 0, &bytes_f32(x));
    let seed: Vec<f32> = (0..tokens * n).map(|i| (i % 7) as f32 * 0.25).collect();
    let ob = be.alloc(seed.len() as u64 * 4).unwrap();
    be.upload(&ob, 0, &bytes_f32(&seed));
    buffers.push(&xb);
    buffers.push(&ob);
    be.dispatch(launch.name, &buffers, [tokens as u32, 0, 0, 0, 0, 0, 0, 0], [(n as u32).div_ceil(launch.rows_per_group), (tokens as u32).div_ceil(launch.tokens_per_group), 1]).unwrap();
    be.submit().unwrap();
    let got: Vec<f32> = be.download(&ob, 0, seed.len() as u64 * 4).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut worst = 0.0f64;
    let mut tight = 0.0f64;
    let mut scale = 0.0f64;
    let wh: Vec<f32> = w.iter().map(|v| to_half(*v)).collect();
    let xh: Vec<f32> = x.iter().map(|v| to_half(*v)).collect();
    for t in 0..tokens {
        for r in 0..n {
            let mut acc = 0.0f64;
            let mut own = 0.0f64;
            for c in 0..k {
                acc += w[r * k + c] as f64 * x[t * k + c] as f64;
                own += wh[r * k + c] as f64 * xh[t * k + c] as f64;
            }
            if let Some(b) = bias {
                acc += b[r] as f64;
                own += b[r] as f64;
            }
            if residual {
                acc += seed[t * n + r] as f64;
                own += seed[t * n + r] as f64;
            }
            worst = worst.max((acc - got[t * n + r] as f64).abs());
            tight = tight.max((own - got[t * n + r] as f64).abs());
            scale = scale.max(acc.abs());
        }
    }
    println!("gemm {n}x{k} tokens {tokens} residual {residual}: against f64 {:.3e}, against the half rounded reference {:.3e}", worst / scale, tight / scale);
    assert!(worst / scale < 5e-3, "relative error against f64 {:.3e}", worst / scale);
    assert!(tight / scale < 5e-6, "relative error against the half rounded reference {:.3e}", tight / scale);
    got
}

#[test]
#[ignore = "prints TFLOP/s at m=4096 n=512 k=14336 for the quiet machine A/B"]
fn simdgroup_gemm_time_per_dispatch() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut be = Metal::new(None).unwrap();
    let mut rng = Lcg(5);
    let (n, k, tokens) = (4096usize, 14336usize, 512usize);
    for kind in [None, Some(GgmlType::Q4K), Some(GgmlType::Q6K)] {
        let (data, table): (Vec<u8>, Option<Vec<u32>>) = match kind {
            None => ((0..n * k).flat_map(|_| ((rng.unit().to_bits() >> 16) as u16).to_le_bytes()).collect(), None),
            Some(kd) => {
                let d = random_blocks(kd, n, k, &mut rng);
                let rows = DeviceRows::pack(kd, &d, n, k).unwrap();
                (rows.data().into_owned(), Some(rows.rows.clone()))
            }
        };
        let key = specrt::wgsl::GemvKey { bf16: table.is_none(), n, k, residual: false, bias: false, format: None };
        let (kernel, launch) = specrt::wgsl::msl_gemm(&be.target(), key).unwrap();
        be.compile(&[kernel]).unwrap();
        let wb = be.alloc_weights(&[&data], false).unwrap();
        let tb = table.as_ref().map(|t| {
            let b = be.alloc(t.len() as u64 * 4).unwrap();
            be.upload(&b, 0, &t.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
            b
        });
        let xb = be.alloc((tokens * k * 4) as u64).unwrap();
        be.upload(&xb, 0, &bytes_f32(&(0..tokens * k).map(|_| rng.unit()).collect::<Vec<f32>>()));
        let ob = be.alloc((tokens * n * 4) as u64).unwrap();
        let mut buffers = vec![&wb];
        if let Some(t) = &tb {
            buffers.push(t);
        }
        buffers.push(&xb);
        buffers.push(&ob);
        let grid = [(n as u32).div_ceil(launch.rows_per_group), (tokens as u32).div_ceil(launch.tokens_per_group), 1];
        let params = [tokens as u32, 0, 0, 0, 0, 0, 0, 0];
        for _ in 0..3 {
            be.dispatch(launch.name, &buffers, params, grid).unwrap();
        }
        be.submit().unwrap();
        let reps = 30;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            be.dispatch(launch.name, &buffers, params, grid).unwrap();
        }
        be.submit().unwrap();
        let s = t.elapsed().as_secs_f64() / reps as f64;
        let flops = 2.0 * tokens as f64 * n as f64 * k as f64;
        println!("simdgroup {:?} m={n} n={tokens} k={k}: {:.3} ms {:.2} TFLOP/s", kind, s * 1e3, flops / s / 1e12);
    }
}

fn gemv_buffers(be: &Metal, data: &[u8], table: &[u32], x: &[f32], n: usize) -> [<Metal as Backend>::Buffer; 4] {
    let wb = be.alloc_weights(&[data], false).unwrap();
    let tb = be.alloc(table.len() as u64 * 4).unwrap();
    be.upload(&tb, 0, &table.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    let xb = be.alloc(x.len() as u64 * 4).unwrap();
    be.upload(&xb, 0, &bytes_f32(x));
    let ob = be.alloc(n as u64 * 4).unwrap();
    [wb, tb, xb, ob]
}

#[test]
fn packed_gemv_with_the_format_constant_matches_the_cpu_reference() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut be = Metal::new(None).unwrap();
    let mut rng = Lcg(29);
    for kind in [GgmlType::Q4K, GgmlType::Q6K] {
        for (n, k) in [(64usize, 256usize), (130, 1024), (96, 3584)] {
            let data = random_blocks(kind, n, k, &mut rng);
            let rows = DeviceRows::pack(kind, &data, n, k).unwrap();
            let format = specrt::wgsl::packed_gemv_format(&rows.rows);
            assert!(format.is_some(), "{kind:?}");
            let mut want = vec![0.0f32; n * k];
            specrt::gguf::dequantize(kind, &data, &mut want).unwrap();
            let x: Vec<f32> = (0..k).map(|_| rng.unit()).collect();
            let key = specrt::wgsl::GemvKey { bf16: false, n, k, residual: false, bias: false, format };
            let (kernel, launch) = specrt::wgsl::msl_gemv(&be.target(), key).unwrap();
            be.compile(&[kernel]).unwrap();
            let b = gemv_buffers(&be, rows.data().as_ref(), &rows.rows, &x, n);
            be.dispatch(launch.name, &[&b[0], &b[1], &b[2], &b[3]], [0; 8], [(n as u32).div_ceil(launch.rows_per_group), 1, 1]).unwrap();
            be.submit().unwrap();
            let got: Vec<f32> = be.download(&b[3], 0, n as u64 * 4).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let mut worst = 0.0f64;
            let mut scale = 0.0f64;
            for r in 0..n {
                let acc: f64 = (0..k).map(|c| want[r * k + c] as f64 * x[c] as f64).sum();
                worst = worst.max((acc - got[r] as f64).abs());
                scale = scale.max(acc.abs());
            }
            println!("gemv {kind:?} {n}x{k}: relative {:.3e}", worst / scale);
            assert!(worst / scale < 5e-6, "{kind:?} {n}x{k} relative error {:.3e}", worst / scale);
        }
    }
}

#[test]
#[ignore = "prints GB/s of weights for the 7B shapes, generic against the FORMAT constant, run on a quiet Mac"]
fn packed_gemv_gb_per_second_on_the_7b_shapes() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut be = Metal::new(None).unwrap();
    let mut rng = Lcg(31);
    let x: Vec<f32> = (0..18944).map(|_| rng.unit()).collect();
    for kind in [GgmlType::Q4K, GgmlType::Q6K] {
        for (n, k) in [(4608usize, 3584usize), (18944, 3584), (3584, 18944)] {
            let data = random_blocks(kind, n, k, &mut rng);
            let rows = DeviceRows::pack(kind, &data, n, k).unwrap();
            let mut row = Vec::new();
            for wide in [false, true] {
                let format = if wide { specrt::wgsl::packed_gemv_format(&rows.rows) } else { None };
                let key = specrt::wgsl::GemvKey { bf16: false, n, k, residual: false, bias: false, format };
                let (kernel, launch) = specrt::wgsl::msl_gemv(&be.target(), key).unwrap();
                be.compile(&[kernel]).unwrap();
                let b = gemv_buffers(&be, rows.data().as_ref(), &rows.rows, &x[..k], n);
                let buffers = [&b[0], &b[1], &b[2], &b[3]];
                let grid = [(n as u32).div_ceil(launch.rows_per_group), 1, 1];
                for _ in 0..5 {
                    be.dispatch(launch.name, &buffers, [0; 8], grid).unwrap();
                }
                be.submit().unwrap();
                let reps = 100;
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    be.dispatch(launch.name, &buffers, [0; 8], grid).unwrap();
                }
                be.submit().unwrap();
                let s = t.elapsed().as_secs_f64() / reps as f64;
                row.push(rows.data().len() as f64 / s / 1e9);
            }
            println!("gemv {kind:?} {n}x{k}: generic {:.1} GB/s, FORMAT set {:.1} GB/s", row[0], row[1]);
        }
    }
}

#[test]
fn simdgroup_gemm_matches_a_cpu_matmul_at_many_tokens_for_every_format() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut be = Metal::new(None).unwrap();
    let mut rng = Lcg(11);
    for (n, k, tokens) in [(96usize, 256usize, 1usize), (200, 512, 77), (130, 1024, 300)] {
        let w: Vec<f32> = (0..n * k).map(|_| rng.unit()).collect();
        let packed: Vec<u8> = w.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let bf: Vec<f32> = w.iter().map(|v| f32::from_bits(v.to_bits() & 0xffff0000)).collect();
        let x: Vec<f32> = (0..tokens * k).map(|_| rng.unit()).collect();
        let bias: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
        run(&mut be, &packed, None, &bf, &x, n, k, tokens, false, None);
        run(&mut be, &packed, None, &bf, &x, n, k, tokens, true, Some(&bias));
        for kind in [GgmlType::Q4K, GgmlType::Q6K] {
            let data = random_blocks(kind, n, k, &mut rng);
            let mut want = vec![0.0f32; n * k];
            specrt::gguf::dequantize(kind, &data, &mut want).unwrap();
            let rows = DeviceRows::pack(kind, &data, n, k).unwrap();
            run(&mut be, rows.data().as_ref(), Some(&rows.rows), &want, &x, n, k, tokens, false, None);
        }
    }
}
