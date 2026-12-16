use specrt::dequant::BlockFormat;

fn f16(v: f32) -> f32 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = (((bits >> 23) & 0xff) as i32) - 127 + 15;
    let man = (bits >> 13) & 0x3ff;
    if exp <= 0 {
        return f32::from_bits(u32::from(sign) << 16);
    }
    f32::from_bits((u32::from(sign) << 16) | ((exp as u32) << 26) | (u32::from(man) << 13))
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