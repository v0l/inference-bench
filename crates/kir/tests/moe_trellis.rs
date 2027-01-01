use kir::Target;
use kir::moe::{Family, MoeKernel, MoeShape};

fn shape() -> MoeShape {
    MoeShape {
        hidden: 128,
        width: 128,
        assign: false,
        experts: 8,
        local: 8,
        top_k: 2,
        pairs: 3,
        inter: 256,
        shared: 1,
        norm_topk: true,
        routed_scale: 1.0,
        out_scale: 1.0,
        shared_gate: false,
        sigmoid: false,
        softplus: false,
        groups: 0,
        topk_group: 0,
        score_bias: false,
        image_bias: false,
        router_bias: false,
        expert_bias: false,
        hash: false,
        block_group: 0,
        mapped: false,
        input_scaled: false,
        input_norm: true,
        split_input: false,
        expert_scale: false,
        fp8_channel: false,
        pair1: false,
        block_shared_bf16: false,
    }
}

fn source(shape: MoeShape) -> String {
    let kernels = [Family::ExpertsTrellis, Family::ExpertTrellisTable].map(|f| MoeKernel::new(&Target::sm_120(), f, shape.clone()).unwrap());
    kir::cuda::emit_moe(&kernels).unwrap().into_string()
}

fn golden(name: &str, got: &str) {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/moe_trellis").join(name);
    if std::env::var_os("KIR_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, got).unwrap();
    }
    assert_eq!(got, std::fs::read_to_string(&path).unwrap(), "{name}");
}

#[test]
fn the_exl3_expert_kernels_are_the_same_text_as_before() {
    golden("exl3.cu", &source(shape()));
}

#[test]
fn row_groups_cover_every_routed_pair_once_and_hold_one_expert_each() {
    use kir::trellis::{GROUP_ROWS, row_groups};
    let idx: Vec<i32> = (0..200).map(|p| if p % 7 == 0 { -1 } else { (p * p) % 5 * 900 }).collect();
    let g = row_groups(&idx);
    let mut seen = g.sorted.clone();
    seen.sort_unstable();
    assert_eq!(seen, (0..200).filter(|&p| idx[p as usize] >= 0).collect::<Vec<i32>>());
    let mut next = 0;
    for [expert, at, rows] in g.tiles {
        assert_eq!(at, next);
        assert!(rows > 0 && rows as usize <= GROUP_ROWS);
        assert!(g.sorted[at as usize..(at + rows) as usize].iter().all(|&p| idx[p as usize] == expert));
        next += rows;
    }
    assert_eq!(next as usize, g.sorted.len());
}

#[test]
fn the_plain_and_table_expert_kernels_share_one_copy_of_their_helpers() {
    for pair1 in [false, true] {
        let got = source(MoeShape { pair1, ..shape() });
        for name in [" tr_h2f(", if pair1 { " tr_lane_states(" } else { " tr_state(" }, " tr_block(", " tr_shared_block("] {
            let defined = got.lines().filter(|l| l.starts_with("__device__") && l.contains(name)).count();
            assert_eq!(defined, 1, "{name} pair1={pair1}");
        }
    }
}

#[test]
fn the_pair1_expert_kernels_take_the_rate_and_place_from_each_expert_slot() {
    let got = source(MoeShape { pair1: true, ..shape() });
    golden("pair1.cu", &got);
    assert!(got.contains("int halves = slot[0] & 255;") && got.contains("gw + tr_tile_at(gs + slot, expert)"));
    assert!(!got.contains("tr_value") && !got.contains("int bits") && !got.contains("tr_tile_bytes"));
    for row in kir::pair1::ROWS {
        assert!(got.contains(&format!("{:#x}u, {}u, {:#x}u, {:#x}u", row.mult, row.rot, row.mask0, row.mask1)));
    }
}
