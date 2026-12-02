use kir::Scalar;
use kir::dequant::{Affine, Pack};

fn pack(bits: usize, codes: &[u32]) -> Vec<u8> {
    let mut out = vec![0u8; codes.len() * bits / 8];
    for (i, &c) in codes.iter().enumerate() {
        for b in 0..bits {
            let p = i * bits + b;
            out[p / 8] |= (((c >> b) & 1) as u8) << (p % 8);
        }
    }
    out
}

#[test]
fn validate_lists_the_refusals() {
    let ok = Affine::mlx(4, 64, Scalar::Bf16);
    assert_eq!(ok.validate(128), Ok(()));
    assert!(Affine { bits: 7, ..ok }.validate(128).unwrap_err().contains("7 bits"));
    assert!(Affine { group: 16, ..ok }.validate(128).unwrap_err().contains("group 16"));
    assert!(ok.validate(96).unwrap_err().contains("k 96"));
    assert!(Affine { group: 32, ..ok }.validate(48).unwrap_err().contains("k 48"));
    assert!(Affine { bias: Some(Scalar::F16), ..ok }.validate(128).unwrap_err().contains("one float dtype"));
    assert!(Affine { scale: Scalar::I32, bias: None, ..ok }.validate(128).is_err());
    assert!(Affine { bits: 3, order: Pack::Awq, ..ok }.validate(128).is_err());
}

#[test]
fn row_bytes_follow_the_bit_stream() {
    for (bits, bytes) in [(2, 16), (3, 24), (4, 32), (5, 40), (6, 48), (8, 64)] {
        assert_eq!(Affine::mlx(bits, 32, Scalar::F32).row_bytes(64), bytes);
    }
}

#[test]
fn every_width_reads_back_what_was_packed() {
    let scale = [0.5f32, 1.0, 2.0, 0.25];
    let bias = [-1.0f32, 0.0, 3.0, 0.5];
    for bits in [2usize, 3, 4, 5, 6, 8] {
        let k = 128;
        let codes: Vec<u32> = (0..k as u32).map(|i| (i * 7 + 3) % (1 << bits)).collect();
        let row = pack(bits, &codes);
        let a = Affine::mlx(bits as u8, 32, Scalar::F32);
        let scales: Vec<u8> = scale.iter().flat_map(|v| v.to_le_bytes()).collect();
        let biases: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
        for (i, &code) in codes.iter().enumerate() {
            let g = i / 32;
            assert_eq!(a.value(&row, &scales, &biases, i), scale[g] * code as f32 + bias[g], "{bits} bits at {i}");
        }
    }
}

#[test]
fn a_bias_free_scale_is_codes_times_scale() {
    let a = Affine { bias: None, ..Affine::mlx(8, 32, Scalar::F32) };
    let row: Vec<u8> = (0..32).collect();
    assert_eq!(a.value(&row, &2.0f32.to_le_bytes(), &[], 5), 10.0);
}

#[test]
fn awq_stores_logical_columns_in_nibble_order_0_2_4_6_1_3_5_7() {
    let a = Affine { order: Pack::Awq, ..Affine::mlx(4, 32, Scalar::F32) };
    let logical: Vec<u32> = (0..32).map(|i| i % 16).collect();
    let order = [0usize, 2, 4, 6, 1, 3, 5, 7];
    let mut slots = vec![0u32; 32];
    for (w, chunk) in logical.chunks(8).enumerate() {
        for (j, &o) in order.iter().enumerate() {
            slots[w * 8 + j] = chunk[o];
        }
    }
    let row = pack(4, &slots);
    for (i, &want) in logical.iter().enumerate() {
        assert_eq!(a.code(&row, i), want);
    }
}

#[test]
fn the_zero_point_spelling_is_bias_minus_scale_times_zero() {
    let a = Affine::mlx(4, 32, Scalar::F32);
    let (scale, zero, q) = (0.125f32, 8.0f32, 11u32);
    let row = pack(4, &[q; 32]);
    assert_eq!(a.value(&row, &scale.to_le_bytes(), &(-scale * zero).to_le_bytes(), 0), scale * (q as f32 - zero));
}

#[test]
fn half_precision_scales_decode() {
    let a = Affine::mlx(8, 32, Scalar::F16);
    let row = vec![2u8; 32];
    assert_eq!(a.value(&row, &0x3800u16.to_le_bytes(), &0xc000u16.to_le_bytes(), 0), 1.0 - 2.0);
    let b = Affine::mlx(8, 32, Scalar::Bf16);
    assert_eq!(b.value(&row, &0x3f00u16.to_le_bytes(), &0x3f80u16.to_le_bytes(), 0), 0.5 * 2.0 + 1.0);
}

#[test]
fn a_real_mlx_community_tensor_matches_the_numpy_unpack_bit_for_bit() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mlx_affine");
    let read = |n: &str| std::fs::read(dir.join(n)).unwrap();
    let (weight, scales, biases, want) = (read("weight.bin"), read("scales.bin"), read("biases.bin"), read("want.f32"));
    let (rows, k) = (16usize, 896usize);
    let a = Affine::mlx(4, 64, Scalar::F16);
    a.validate(k).unwrap();
    let row_bytes = a.row_bytes(k);
    let per_row = a.groups(k) * 2;
    assert_eq!(weight.len(), rows * row_bytes);
    for r in 0..rows {
        for i in 0..k {
            let got = a.value(&weight[r * row_bytes..(r + 1) * row_bytes], &scales[r * per_row..(r + 1) * per_row], &biases[r * per_row..(r + 1) * per_row], i);
            let at = (r * k + i) * 4;
            let w = f32::from_le_bytes(want[at..at + 4].try_into().unwrap());
            assert_eq!(got.to_bits(), w.to_bits(), "row {r} col {i}");
        }
    }
}
