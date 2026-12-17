use specrt::dequant::BlockFormat;

fn f16(v: f32) -> f32 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = (((bits >> 23) & 0xff) as i32) - 127 + 15;
    let man = (bits >> 13) & 0x3ff;
    if exp <= 0 {
        return f32::from_bits(u32::from(sign) << 16);
    }
    f32::from_bits((u32::from(sign) << 16) | ((exp as u32) << 26) | (man << 13))
}

fn quantise_int4_fp16s32(row: &[f32], group: usize) -> (Vec<u8>, Vec<u16>) {
    let mut packed = vec![0u8; row.len() / 2];
    let mut scales = Vec::new();
    for (g, block) in row.chunks(group).enumerate() {
        let absmax = block.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let scale = f16(absmax / 7.5);
        scales.push((scale.to_bits() >> 16) as u16);
        for (i, &v) in block.iter().enumerate() {
            let q = (v / scale).round().clamp(-8.0, 7.0) as i32 + 8;
            let at = g * group + i;
            packed[at / 2] |= (q as u8) << ((at % 2) * 4);
        }
    }
    (packed, scales)
}

#[test]
fn an_int4_row_with_fp16_per_32_scales_decodes_within_one_step_of_what_it_held() {
    const ROWS: usize = 4;
    const HEAD_DIM: usize = 256;
    const GROUP: usize = 32;
    let mut seed = 0x5eed_u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((seed >> 8) as f32 / 8_388_608.0) * 2.0 - 1.0
    };
    let rows: Vec<Vec<f32>> = (0..ROWS).map(|_| (0..HEAD_DIM).map(|_| next() * 300.0).collect()).collect();
    let format = BlockFormat { elem: specrt::dequant::Elem::Int4, scale: specrt::dequant::ScaleKind::F16, group: GROUP };
    let mut out = Vec::new();
    for (r, row) in rows.iter().enumerate() {
        let (packed, scales) = quantise_int4_fp16s32(row, GROUP);
        assert_eq!(packed.len(), HEAD_DIM / 2, "row {r} packs {HEAD_DIM} int4 values into {} bytes", HEAD_DIM / 2);
        assert_eq!(scales.len(), HEAD_DIM / GROUP, "row {r} holds one scale per {GROUP} values");
        let scale_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        format.decode(&packed, &scale_bytes, &mut out).unwrap();
        for (i, &got) in out[r * HEAD_DIM..(r + 1) * HEAD_DIM].iter().enumerate() {
            let g = i / GROUP * GROUP;
            let absmax = row[g..g + GROUP].iter().fold(0f32, |a, &v| a.max(v.abs()));
            let step = f16(absmax / 7.5);
            assert!((got - row[i]).abs() <= step, "row {r} value {i} decoded to {got}, held {}, one step is {step}", row[i]);
        }
    }
}

fn f16_bits_to_f32(b: u16) -> f32 {
    let sign = if b & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((b >> 10) & 0x1f);
    let man = f32::from(b & 0x3ff);
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => sign * f32::INFINITY,
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

#[test]
fn rows_recorded_from_the_real_pack_decode_to_q_times_scale_with_the_absmax_bound() {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let weight = std::fs::read(data.join("engram_int4_weight.bin")).unwrap();
    let scale = std::fs::read(data.join("engram_int4_scale.bin")).unwrap();
    const ROW_BYTES: usize = 128;
    const SCALE_COLS: usize = 8;
    let head_dim = ROW_BYTES * 2;
    let group = head_dim / SCALE_COLS;
    assert_eq!(group, 32);
    let rows = weight.len() / ROW_BYTES;
    assert_eq!(scale.len() / (SCALE_COLS * 2), rows);
    assert!(rows >= 4);
    let format = BlockFormat { elem: specrt::dequant::Elem::Int4, scale: specrt::dequant::ScaleKind::F16, group };
    let mut nonzero = 0;
    for r in 0..rows {
        let codes = &weight[r * ROW_BYTES..(r + 1) * ROW_BYTES];
        let scale_row = &scale[r * SCALE_COLS * 2..(r + 1) * SCALE_COLS * 2];
        let mut got = Vec::new();
        format.decode(codes, scale_row, &mut got).unwrap();
        assert_eq!(got.len(), head_dim);
        for g in 0..SCALE_COLS {
            let s = f16_bits_to_f32(u16::from_le_bytes([scale_row[g * 2], scale_row[g * 2 + 1]]));
            assert!(s.is_finite() && s >= 0.0, "row {r} group {g} scale {s}");
            let mut absmax = 0f32;
            for i in g * group..(g + 1) * group {
                let byte = codes[i / 2];
                let nibble = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                let want = (i32::from(nibble) - 8) as f32 * s;
                assert_eq!(got[i], want, "row {r} value {i}");
                absmax = absmax.max(got[i].abs());
                nonzero += usize::from(nibble != 8);
            }
            assert!(absmax <= 7.5 * s + 0.5 * s + f32::EPSILON * absmax, "row {r} group {g} absmax {absmax} exceeds 7.5 * {s} plus half a step");
        }
    }
    assert!(nonzero > rows * head_dim / 2);
}
