use kir::trellis::{Codebook, Trellis, TrellisShape, f16_to_f64};
use safetensors::SafeTensors;
use specrt::dequant::TrellisDevice;
use std::path::Path;
use std::sync::Arc;

fn device() -> (Arc<cudarc::driver::CudaContext>, Arc<cudarc::driver::CudaStream>, TrellisDevice, std::path::PathBuf) {
    let ctx = cudarc::driver::CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let dir = std::env::temp_dir().join(format!("specrt-exl3-{}", std::process::id()));
    let d = TrellisDevice::new(&stream, &dir, kir::moe::EXPERT_THREADS).unwrap();
    (ctx, stream, d, dir)
}

struct Linear {
    trellis: Trellis,
    shape: TrellisShape,
    words: Vec<u16>,
    suh: Vec<u16>,
    svh: Vec<u16>,
}

impl Linear {
    fn halves(v: &[u16]) -> Vec<f32> {
        v.iter().map(|h| f16_to_f64(*h) as f32).collect()
    }

    fn random(k: usize, n: usize, t: Trellis, seed: u64) -> Linear {
        let mut s = seed;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let shape = TrellisShape { tiles_k: k / kir::trellis::TILE, tiles_n: n / kir::trellis::TILE };
        let words = (0..shape.tiles_k * shape.tiles_n * t.tile_words()).map(|_| next() as u16).collect();
        let mut scale = || kir::trellis::f64_to_f16(((next() % 2000) as f64 / 1000.0 - 1.0) * 0.05);
        let suh = (0..k).map(|_| scale()).collect();
        let svh = (0..n).map(|_| scale()).collect();
        Linear { trellis: t, shape, words, suh, svh }
    }

    fn upload(&self, stream: &Arc<cudarc::driver::CudaStream>) -> (cudarc::driver::CudaSlice<u8>, cudarc::driver::CudaSlice<u16>) {
        let bytes: Vec<u8> = self.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let slot: Vec<u16> = self.trellis.scale_slot(&self.suh, &self.svh).chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        (stream.clone_htod(&bytes).unwrap(), stream.clone_htod(&slot).unwrap())
    }
}

fn fixture_linears() -> Vec<(String, Linear)> {
    let bytes = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exl3/linears.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let u16s = |name: &str| -> (Vec<u16>, Vec<usize>) {
        let t = st.tensor(name).unwrap();
        (t.data().chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect(), t.shape().to_vec())
    };
    let names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
    let mut out = Vec::new();
    for name in ["real_mul1_k3", "real_mcg_k3", "synthetic_3inst_k4"] {
        let codebook = kir::trellis::MARKERS.iter().find(|(m, _)| names.contains(&format!("{name}.{m}"))).map_or(Codebook::ThreeInst, |(_, c)| *c);
        let (words, shape) = u16s(&format!("{name}.trellis"));
        let (trellis, shape) = Trellis::from_shape(&shape, codebook).unwrap();
        out.push((name.to_string(), Linear { trellis, shape, words, suh: u16s(&format!("{name}.suh")).0, svh: u16s(&format!("{name}.svh")).0 }));
    }
    out
}

fn check_linear(stream: &Arc<cudarc::driver::CudaStream>, d: &TrellisDevice, name: &str, l: &Linear, rows: usize) -> f32 {
    let (tiles, slot) = l.upload(stream);
    let inner = d.inner(&tiles, &slot, l.shape).unwrap();
    assert_eq!(inner, l.trellis.inner(&l.words, l.shape), "{name}: the kir decode differs from the CPU reference bit for bit");
    let (k, n) = (l.shape.k(), l.shape.n());
    let x: Vec<f32> = (0..rows * k).map(|i| ((i as f32) * 0.37).sin()).collect();
    let dx = stream.clone_htod(&x).unwrap();
    let mut dy = stream.alloc_zeros::<f32>(rows * n).unwrap();
    d.apply(&tiles, &slot, &dx, &mut dy, rows, l.shape).unwrap();
    let got = stream.clone_dtoh(&dy).unwrap();
    let (suh, svh) = (Linear::halves(&l.suh), Linear::halves(&l.svh));
    let mut worst = 0f32;
    for r in 0..rows {
        let want = l.trellis.apply(&inner, &suh, &svh, &x[r * k..(r + 1) * k], l.shape);
        let scale = want.iter().fold(f32::MIN_POSITIVE, |m, v| m.max(v.abs()));
        let bound = scale * f32::EPSILON * 4.0 * (k as f32);
        for j in 0..n {
            let e = (got[r * n + j] - want[j]).abs();
            worst = worst.max(e / scale);
            assert!(e <= bound, "{name} row {r} col {j}: gpu {} cpu {} bound {bound}", got[r * n + j], want[j]);
        }
    }
    worst
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn kir_trellis_decode_and_linear_match_the_cpu_reference_on_the_gpu() {
    let (_ctx, stream, d, dir) = device();
    for (name, l) in fixture_linears() {
        let worst = check_linear(&stream, &d, &name, &l, 3);
        println!("{name}: decode bit exact, linear worst error {worst:.2e} of the output scale");
    }
    let shapes = [(5120, 2304), (2304, 5120), (256, 384), (384, 128)];
    for (i, &(k, n)) in shapes.iter().enumerate() {
        for (j, c) in kir::trellis::ALL.iter().enumerate() {
            for bits in [2u8, 3, 4] {
                let l = Linear::random(k, n, Trellis { bits, codebook: *c }, 0x9e37_79b9 + (i * 31 + j * 7 + bits as usize) as u64);
                let worst = check_linear(&stream, &d, &format!("random {k}x{n} {c:?} {bits}b"), &l, 16);
                println!("random {k}x{n} {} {bits}b: decode bit exact, linear worst error {worst:.2e}", c.label());
            }
        }
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn kir_trellis_linear_timings_against_the_measured_bandwidth() {
    let (ctx, stream, d, dir) = device();
    let wall = specrt::bandwidth::probe(&ctx).unwrap();
    let rounds = 20;
    for (k, n) in [(5120, 2304), (2304, 5120)] {
        let t = Trellis { bits: 3, codebook: Codebook::Mul1 };
        let l = Linear::random(k, n, t, 7);
        let (tiles, slot) = l.upload(&stream);
        for rows in [1usize, 4, 16, 128, 512] {
            let dx = stream.clone_htod(&vec![0.5f32; rows * k]).unwrap();
            let mut dy = stream.alloc_zeros::<f32>(rows * n).unwrap();
            d.apply(&tiles, &slot, &dx, &mut dy, rows, l.shape).unwrap();
            let flags = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
            let (s, e) = (ctx.new_event(flags).unwrap(), ctx.new_event(flags).unwrap());
            s.record(&stream).unwrap();
            for _ in 0..rounds {
                d.apply(&tiles, &slot, &dx, &mut dy, rows, l.shape).unwrap();
            }
            e.record(&stream).unwrap();
            e.synchronize().unwrap();
            let us = s.elapsed_ms(&e).unwrap() as f64 * 1000.0 / rounds as f64;
            let bytes = t.linear_bytes(k, n) as f64 + (rows * (k + n) * 4) as f64;
            let ceiling_us = bytes / (wall.read_gbs * 1e3);
            println!(
                "trellis_linear {k}x{n} 3b mul1 rows {rows}: {us:.1} us, {:.1} GB/s, ceiling {ceiling_us:.1} us at the measured {:.0} GB/s, {:.1}% of it",
                bytes / us / 1e3,
                wall.read_gbs,
                100.0 * ceiling_us / us
            );
        }
    }
    std::fs::remove_dir_all(dir).ok();
}
