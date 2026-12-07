use kir::Target;
use kir::desc::{Description, Shape};
use kir::stmt::{KvRow, Memory};

const HEAD_DIM: usize = 16;
const HEADS: usize = 3;
const KV_HEADS: usize = 2;
const QKV_ROW: usize = (HEADS + 2 * KV_HEADS) * HEAD_DIM;
const LAYERS: usize = 4;

#[derive(Clone)]
struct Case {
    kind: u32,
    interleaved: bool,
    unit_norm: bool,
    qk_norm: bool,
    fp8: bool,
    f16_layers: usize,
    planes: usize,
    mrope: Option<([usize; 3], bool)>,
    rotary: usize,
    nope: [bool; LAYERS],
    local_rope: [bool; LAYERS],
}

impl Case {
    fn base() -> Case {
        Case { kind: 0, interleaved: false, unit_norm: false, qk_norm: true, fp8: false, f16_layers: 0, planes: 2, mrope: None, rotary: 8, nope: [false; LAYERS], local_rope: [false; LAYERS] }
    }

    fn shape(&self) -> Shape {
        let mut s = Shape::new()
            .num("heads", HEADS as f64)
            .num("kv_heads", KV_HEADS as f64)
            .num("head_dim", HEAD_DIM as f64)
            .num("qkv_row", QKV_ROW as f64)
            .num("norm_eps", 1e-6)
            .num("rotary_dim", self.rotary as f64)
            .num("rope_theta", 10000.0)
            .num("rope_kind", self.kind as f64)
            .num("rope_factor", 4.0)
            .num("rope_low", 1.0)
            .num("rope_high", 3.0)
            .num("rope_original", 64.0)
            .num("rope_mscale", 0.9)
            .nums("rope_freq_factors", &[1.5, 2.0, 0.5, 3.0])
            .num("kv_layers", LAYERS as f64)
            .num("kv_planes", self.planes as f64)
            .num("kv_f16_layers", self.f16_layers as f64)
            .num("local_theta", 500.0)
            .flag("qk_norm", self.qk_norm)
            .flag("qk_norm_unit", self.unit_norm)
            .flag("rope_interleaved", self.interleaved)
            .flag("kv_fp8", self.fp8)
            .flags("nope", &self.nope)
            .flags("local_rope", &self.local_rope);
        if let Some((sections, interleaved)) = self.mrope {
            s = s.nums("mrope_section", &sections.iter().map(|x| *x as f64).collect::<Vec<_>>()).flag("mrope_interleaved", interleaved);
        }
        s
    }
}

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
        })
        .collect()
}

fn half_round(v: f32) -> f32 {
    if !v.is_finite() || v == 0.0 {
        return v;
    }
    let a = v.abs() as f64;
    let exp = a.log2().floor().max(-14.0);
    let ulp = 2f64.powf(exp - 10.0);
    let n = a / ulp;
    let r = n.round();
    let r = if (n - n.floor() - 0.5).abs() < 1e-12 && (n.floor() as i64) % 2 == 0 { n.floor() } else { r };
    ((r * ulp) as f32).copysign(v)
}

fn e4m3_round(v: f32) -> f32 {
    if !v.is_finite() || v == 0.0 {
        return v;
    }
    let a = (v.abs() as f64).min(448.0);
    let exp = a.log2().floor().max(-6.0);
    let ulp = 2f64.powf(exp - 3.0);
    let n = a / ulp;
    let r = if (n - n.floor() - 0.5).abs() < 1e-12 && (n.floor() as i64) % 2 == 0 { n.floor() } else { n.round() };
    (((r * ulp).min(448.0)) as f32).copysign(v)
}

fn inv_freq(c: &Case, pair: usize, layer: usize) -> f64 {
    let rot = c.rotary as f64;
    let (theta, factor, low, high, original, freqs) = (10000.0f64, 4.0f64, 1.0f64, 3.0f64, 64.0f64, [1.5, 2.0, 0.5, 3.0]);
    if c.local_rope[layer] {
        return 1.0 / 500.0f64.powf(2.0 * pair as f64 / rot);
    }
    let base = 1.0 / theta.powf(2.0 * pair as f64 / rot);
    match c.kind {
        1 => base / factor,
        2 => {
            let wavelen = std::f64::consts::TAU / base;
            if wavelen > original / low {
                base / factor
            } else if wavelen >= original / high {
                let smooth = (original / wavelen - low) / (high - low);
                (1.0 - smooth) * base / factor + smooth * base
            } else {
                base
            }
        }
        3 => {
            let ramp = ((pair as f64 - low) / (high - low)).clamp(0.0, 1.0);
            ramp * base / factor + (1.0 - ramp) * base
        }
        4 => base / freqs[pair],
        _ => base,
    }
}

fn position(c: &Case, p: i64, pair: usize, meta: &[i32], table: &[i32], stride: i64, slot: i64) -> f64 {
    let Some((sections, interleaved)) = c.mrope else { return p as f64 };
    if p < meta[2 * slot as usize] as i64 {
        let axis = if interleaved {
            if pair % 3 == 1 && pair < 3 * sections[1] {
                1
            } else if pair % 3 == 2 && pair < 3 * sections[2] {
                2
            } else {
                0
            }
        } else if pair < sections[0] {
            0
        } else if pair < sections[0] + sections[1] {
            1
        } else {
            2
        };
        table[((slot * stride + p) * 3 + axis) as usize] as f64
    } else {
        (p + meta[2 * slot as usize + 1] as i64) as f64
    }
}

struct Expected {
    q: Vec<f32>,
    kv: std::collections::BTreeMap<(String, i64, i64, i64), KvRow>,
}

struct Inputs<'a> {
    qkv: &'a [f32],
    q_norm: &'a [f32],
    k_norm: &'a [f32],
    meta: &'a [i32],
    table: &'a [i32],
    stride: i64,
}

fn reference(c: &Case, inputs: &Inputs, layer: usize, row: usize, p: i64, slot: i64) -> Expected {
    let Inputs { qkv, q_norm, k_norm, meta, table, stride } = *inputs;
    let mut out = qkv.to_vec();
    let mut kv = std::collections::BTreeMap::new();
    for head in 0..(HEADS + 2 * KV_HEADS) {
        let at = row * QKV_ROW + head * HEAD_DIM;
        let is_q = head < HEADS;
        let is_k = !is_q && head < HEADS + KV_HEADS;
        let mut v: Vec<f64> = (0..HEAD_DIM).map(|d| qkv[at + d] as f64).collect();
        if c.qk_norm && (is_q || is_k) && !(c.unit_norm && c.nope[layer]) {
            let ms: f64 = v.iter().map(|x| x * x).sum::<f64>() / HEAD_DIM as f64;
            let inv = 1.0 / (ms + 1e-6).sqrt();
            for (d, x) in v.iter_mut().enumerate() {
                let w = if c.unit_norm {
                    1.0
                } else if is_q {
                    q_norm[d] as f64
                } else {
                    k_norm[d] as f64
                };
                *x *= inv * w;
            }
        }
        if (is_q || is_k) && !c.nope[layer] {
            let before = v.clone();
            for d in 0..c.rotary {
                let (pair, partner, first) =
                    if c.interleaved { (d / 2, if d % 2 == 0 { d + 1 } else { d - 1 }, d % 2 == 0) } else { (d % (c.rotary / 2), (d + c.rotary / 2) % c.rotary, d < c.rotary / 2) };
                let angle = position(c, p, pair, meta, table, stride, slot) * inv_freq(c, pair, layer);
                let (cs, sn) = (angle.cos() * 0.9, angle.sin() * 0.9);
                v[d] = if first { before[d] * cs - before[partner] * sn } else { before[d] * cs + before[partner] * sn };
            }
        }
        if is_q {
            for d in 0..HEAD_DIM {
                out[at + d] = v[d] as f32;
            }
            continue;
        }
        let (name, kv_head) = if is_k { ("k_cache", head - HEADS) } else { ("v_cache", head - HEADS - KV_HEADS) };
        let quant = c.fp8 && layer >= c.f16_layers.min(LAYERS);
        let mut entry = KvRow::default();
        if quant {
            let amax = v.iter().fold(0f64, |m, x| m.max(x.abs()));
            let scale = if amax > 0.0 { amax / 448.0 } else { 1.0 };
            entry.quantised = true;
            entry.scale = Some(scale as f32);
            entry.planes = vec![v.iter().map(|x| e4m3_round((x / scale) as f32)).collect()];
        } else {
            let hi: Vec<f32> = v.iter().map(|x| half_round(*x as f32)).collect();
            let lo: Vec<f32> = v.iter().zip(&hi).map(|(x, h)| half_round((*x as f32) - h)).collect();
            entry.planes = if c.planes == 2 { vec![hi, lo] } else { vec![hi] };
        }
        kv.insert((name.to_string(), layer as i64, kv_head as i64, p), entry);
    }
    Expected { q: out, kv }
}

fn kernel(name: &str, shape: &Shape) -> kir::Kernel {
    let text = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../specrt/specs").join(format!("{name}.kir"))).unwrap();
    let m = kirlang::parse(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
    let d: Description = kirlang::describe(&m).unwrap().remove(0);
    d.build(&Target::sm_120(), shape).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn run_qk(c: &Case, layer: usize, seed: u64) -> (Vec<f32>, Memory, Expected) {
    let rows = 3usize;
    let k = kernel("qk_norm_rope", &c.shape());
    let kir::Body::Head(h) = &k.body else { panic!("a head body") };
    let qkv = noise(rows * QKV_ROW, seed);
    let q_norm = noise(HEAD_DIM, seed + 1).iter().map(|x| x.abs() + 0.5).collect::<Vec<_>>();
    let k_norm = noise(HEAD_DIM, seed + 2).iter().map(|x| x.abs() + 0.5).collect::<Vec<_>>();
    let pos: Vec<i32> = vec![5, 9, 2];
    let slots = vec![1i32, 0, 1];
    let stride = 16i64;
    let meta = vec![4i32, 3, 6, 1];
    let table: Vec<i32> = (0..2 * 16 * 3).map(|i| (i * 7 + 3) % 11).collect();
    let mut want_q = qkv.clone();
    let mut want_kv = std::collections::BTreeMap::new();
    let mut mem = Memory::default();
    mem.floats.insert("qkv".into(), qkv.clone());
    mem.floats.insert("q_norm".into(), q_norm.clone());
    mem.floats.insert("k_norm".into(), k_norm.clone());
    mem.ints.insert("pos".into(), pos.clone());
    mem.ints.insert("slots".into(), slots.clone());
    mem.ints.insert("mm_meta".into(), meta.clone());
    mem.ints.insert("mm_table".into(), table.clone());
    mem.ints.insert("block_table".into(), vec![0; 64]);
    for (n, v) in [("layer", layer as f64), ("per_row", 1.0), ("pages", 4.0), ("mm_stride", stride as f64), ("slot_base", 0.0)] {
        mem.values.insert(n.into(), v);
    }
    for row in 0..rows {
        let inputs = Inputs { qkv: &qkv, q_norm: &q_norm, k_norm: &k_norm, meta: &meta, table: &table, stride };
        let exp = reference(c, &inputs, layer, row, pos[row] as i64, slots[row] as i64);
        for r in 0..QKV_ROW {
            want_q[row * QKV_ROW + r] = exp.q[row * QKV_ROW + r];
        }
        want_kv.extend(exp.kv);
        for head in 0..(HEADS + 2 * KV_HEADS) {
            h.run(&k.params, head as i64, row as i64, &mut mem).unwrap();
        }
    }
    (want_q, mem, Expected { q: Vec::new(), kv: want_kv })
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 2e-4 * a.abs().max(b.abs()).max(1.0)
}

fn compare(label: &str, c: &Case, layer: usize, seed: u64) {
    let (want_q, mem, want) = run_qk(c, layer, seed);
    let got_q = &mem.floats["qkv"];
    for (i, (g, w)) in got_q.iter().zip(&want_q).enumerate() {
        assert!(close(*g, *w), "{label} layer {layer}: q[{i}] kernel {g} reference {w}");
    }
    assert_eq!(mem.kv.len(), want.kv.len(), "{label} layer {layer}: rows written");
    for (key, row) in &want.kv {
        let got = mem.kv.get(key).unwrap_or_else(|| panic!("{label} layer {layer}: missing kv row {key:?}"));
        assert_eq!(got.quantised, row.quantised, "{label} {key:?}");
        assert_eq!(got.planes.len(), row.planes.len(), "{label} {key:?}: planes");
        if !row.quantised && row.planes.len() == 2 {
            for d in 0..HEAD_DIM {
                let (g, w) = (got.planes[0][d] + got.planes[1][d], row.planes[0][d] + row.planes[1][d]);
                assert!((g - w).abs() <= 2e-6 * w.abs().max(1.0), "{label} layer {layer} {key:?} dim {d}: hi plus lo kernel {g} reference {w}");
                assert!((got.planes[0][d] - row.planes[0][d]).abs() <= 1e-3 * row.planes[0][d].abs().max(2e-3), "{label} {key:?} hi plane dim {d}");
            }
            continue;
        }
        for (pi, (gp, wp)) in got.planes.iter().zip(&row.planes).enumerate() {
            for (d, (g, w)) in gp.iter().zip(wp).enumerate() {
                let tol = if row.quantised { 0.07 * w.abs().max(0.02) } else { 1e-3 * w.abs().max(2e-3) };
                assert!((g - w).abs() <= tol, "{label} layer {layer} {key:?} plane {pi} dim {d}: kernel {g} reference {w}");
            }
        }
        if let (Some(gs), Some(ws)) = (got.scale, row.scale) {
            assert!(close(gs, ws), "{label} {key:?}: scale kernel {gs} reference {ws}");
        }
    }
}

#[test]
fn every_rope_kind_matches_the_model_math() {
    for kind in 0..=4 {
        for interleaved in [false, true] {
            let mut c = Case::base();
            c.kind = kind;
            c.interleaved = interleaved;
            compare(&format!("kind {kind} interleaved {interleaved}"), &c, 0, 11 + kind as u64);
        }
    }
}

#[test]
fn norm_variants_match_the_model_math() {
    for (qk_norm, unit) in [(false, false), (true, false), (true, true)] {
        let mut c = Case::base();
        c.qk_norm = qk_norm;
        c.unit_norm = unit;
        c.nope = [false, true, false, false];
        for layer in 0..LAYERS {
            compare(&format!("qk_norm {qk_norm} unit {unit}"), &c, layer, 31);
        }
    }
}

#[test]
fn layer_variants_nope_and_local_rope_match_the_model_math() {
    let mut c = Case::base();
    c.kind = 2;
    c.nope = [false, true, false, true];
    c.local_rope = [false, false, true, true];
    for layer in 0..LAYERS {
        compare("layer variants", &c, layer, 41);
    }
}

#[test]
fn mrope_sections_match_the_model_math_split_and_interleaved() {
    for interleaved in [false, true] {
        let mut c = Case::base();
        c.mrope = Some(([2, 1, 1], interleaved));
        for layer in 0..2 {
            compare(&format!("mrope interleaved {interleaved}"), &c, layer, 51);
        }
    }
}

#[test]
fn kv_storage_matches_the_model_math_for_planes_fp8_and_f16_layers() {
    for (planes, fp8, f16_layers) in [(2, false, 0), (1, false, 0), (1, true, 0), (1, true, 2)] {
        let mut c = Case::base();
        c.planes = planes;
        c.fp8 = fp8;
        c.f16_layers = f16_layers;
        for layer in 0..LAYERS {
            compare(&format!("planes {planes} fp8 {fp8} f16_layers {f16_layers}"), &c, layer, 61);
        }
    }
}

#[test]
fn the_kv_norm_rope_kernel_is_the_same_math_with_a_head_offset() {
    let c = Case::base();
    let k = kernel("kv_norm_rope", &c.shape());
    let kir::Body::Head(h) = &k.body else { panic!("a head body") };
    let qkv = noise(2 * QKV_ROW, 71);
    let mut mem = Memory::default();
    mem.floats.insert("qkv".into(), qkv.clone());
    mem.floats.insert("q_norm".into(), vec![1.0; HEAD_DIM]);
    mem.floats.insert("k_norm".into(), vec![1.0; HEAD_DIM]);
    mem.ints.insert("pos_ptr".into(), vec![7]);
    mem.ints.insert("mm_meta".into(), vec![0, 0]);
    mem.ints.insert("mm_table".into(), vec![0; 3]);
    mem.ints.insert("block_table".into(), vec![0; 8]);
    for (n, v) in [("layer", 1.0), ("mm_stride", 8.0), ("slot", 0.0)] {
        mem.values.insert(n.into(), v);
    }
    for row in 0..2 {
        for g in 0..(2 * KV_HEADS) {
            h.run(&k.params, g as i64, row as i64, &mut mem).unwrap();
        }
    }
    let ones = [1.0f32; HEAD_DIM];
    let want = reference(&c, &Inputs { qkv: &qkv, q_norm: &ones, k_norm: &ones, meta: &[0, 0], table: &[0; 3], stride: 8 }, 1, 0, 7, 0);
    for (key, row) in &want.kv {
        let got = &mem.kv[key];
        for (gp, wp) in got.planes.iter().zip(&row.planes) {
            for (g, w) in gp.iter().zip(wp) {
                assert!((g - w).abs() <= 1e-3 * w.abs().max(2e-3), "{key:?}: kernel {g} reference {w}");
            }
        }
    }
    assert_eq!(mem.kv.len(), 2 * 2 * KV_HEADS);
}
