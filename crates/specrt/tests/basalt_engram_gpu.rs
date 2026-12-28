use cudarc::driver::{LaunchConfig, PushKernelArg};
use specrt::gguf::GgmlType;
use specrt::spec::Spec;
use std::io::Read;

const DIM: usize = 256;
const ROWS: usize = 156;

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_q6k_gather_kernel_reads_the_rows_the_cpu_decoder_reads() {
    let mut data = Vec::new();
    let packed = std::fs::File::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/basalt/engram-q6k.bin.gz")).unwrap();
    flate2::read::GzDecoder::new(packed).read_to_end(&mut data).unwrap();
    let table: Vec<u8> = data.chunks(210).flat_map(|row| row.iter().copied().chain([0; 14])).collect();
    let mut want = vec![0f32; ROWS * DIM];
    specrt::gguf::dequantize(GgmlType::Q6K, &data, &mut want).unwrap();

    let ctx = cudarc::driver::CudaContext::new(0).expect("a CUDA device");
    let target = specrt::codegen::cuda_target(&ctx).unwrap();
    let mut spec = Spec::from_hf_config_serving(include_str!("fixtures/basalt/checkpoint-config.json")).unwrap();
    let prelude = spec.prelude.as_mut().unwrap();
    prelude.words.insert("engram_table_dtype".into(), "q6k".into());
    prelude.words.insert("engram_table_scale_dtype".into(), "absent".into());
    let kernels = specrt::codegen::prelude_kernels(&spec, 64, &target).unwrap();
    let gather = kernels.iter().find(|k| k.name == "v41_engram_gather").unwrap();
    let source = kir::cuda::emit_module(std::slice::from_ref(gather)).unwrap().into_string();
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(&source, cudarc::nvrtc::CompileOptions { options: vec!["--std=c++17".into()], ..Default::default() }).unwrap();
    let module = ctx.load_module(ptx).unwrap();
    let stream = ctx.default_stream();

    let heads = spec.weight_len("engram_heads").unwrap();
    let rows = 7usize;
    let ids: Vec<i32> = (0..rows * heads).map(|i| ((i * 37 + 3) % ROWS) as i32).collect();
    let (idx, codes) = (stream.clone_htod(&ids).unwrap(), stream.clone_htod(&table).unwrap());
    let scale = stream.clone_htod(&[0u8]).unwrap();
    let emb = stream.alloc_zeros::<f32>(rows * heads * DIM).unwrap();
    let kernel = module.load_function("v41_engram_gather").unwrap();
    let mut b = stream.launch_builder(&kernel);
    b.arg(&idx).arg(&codes).arg(&scale).arg(&emb);
    unsafe { b.launch(LaunchConfig { grid_dim: (heads as u32, rows as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
    let got = stream.clone_dtoh(&emb).unwrap();

    for (slot, &id) in ids.iter().enumerate() {
        let row = &want[id as usize * DIM..(id as usize + 1) * DIM];
        assert!(got[slot * DIM..(slot + 1) * DIM].iter().zip(row).all(|(a, b)| a.to_bits() == b.to_bits()), "slot {slot} row {id}");
    }
}
