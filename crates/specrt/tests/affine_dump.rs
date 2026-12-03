use specrt::spec::Spec;
use specrt::weights::{Checkpoint, Matrix, Mixer};
use std::path::PathBuf;

#[test]
#[ignore = "needs the mlx-community/Qwen2.5-0.5B-Instruct-4bit snapshot; MLX_LOADED_DIR names the output folder"]
fn dump_the_loaded_qkv_affine_matrix_for_the_mac_gemv_check() {
    let out = PathBuf::from(std::env::var("MLX_LOADED_DIR").expect("MLX_LOADED_DIR"));
    std::fs::create_dir_all(&out).unwrap();
    let repo = "mlx-community/Qwen2.5-0.5B-Instruct-4bit";
    let config = specrt::weights::find_in_snapshot(repo, "config.json").unwrap();
    let mut spec = Spec::from_hf_config(&std::fs::read_to_string(config).unwrap()).unwrap();
    spec.repo = repo.into();
    let ck = Checkpoint::for_repo(repo).unwrap().renamed(&spec.tensors);
    let layer = ck.layer_at(&spec, 0, 0).unwrap();
    let Mixer::Attention(at) = &layer.mixer else { panic!("attention layer") };
    let Matrix::Affine { affine, cols, words, params } = &at.qkv else { panic!("the fused qkv did not load as affine") };
    let rb = affine.row_bytes(*cols);
    let rows = words.len() / rb;
    let pb = params.len() / rows;
    let half = pb / 2;
    let mut x = Vec::new();
    let mut s = 1377u64;
    for _ in 0..*cols {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        x.push(((s >> 33) as u32) as f32 / (1u64 << 31) as f32 * 2.0 - 1.0);
    }
    let y: Vec<f32> = (0..rows)
        .map(|r| {
            let (row, p) = (&words[r * rb..(r + 1) * rb], &params[r * pb..(r + 1) * pb]);
            (0..*cols).map(|i| affine.value(row, &p[..half], &p[half..], i) as f64 * x[i] as f64).sum::<f64>() as f32
        })
        .collect();
    let bytes = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    std::fs::write(out.join("weight.bin"), words.as_ref()).unwrap();
    std::fs::write(out.join("params.bin"), params).unwrap();
    std::fs::write(out.join("x.f32"), bytes(&x)).unwrap();
    std::fs::write(out.join("y.f32"), bytes(&y)).unwrap();
    let msl = kir::gemv::GemvKernel::new(
        &kir::Target::named("apple7").unwrap(),
        "loaded_qkv",
        kir::gemv::Gemv::Linear { decoder: kir::gemm::WeightFormat::Affine(*affine).decoder_text(), n: rows, k: *cols, bias: false, residual: false },
    )
    .unwrap();
    std::fs::write(out.join("loaded_qkv.metal"), msl.emit().unwrap()).unwrap();
    std::fs::write(out.join("meta.json"), format!("{{\"n\":{rows},\"k\":{cols},\"bits\":{},\"group\":{}}}", affine.bits, affine.group)).unwrap();
}
