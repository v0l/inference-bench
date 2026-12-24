use serde_json::Value;
use specrt::plan::{Op, Phase, Plan};
use specrt::spec::{Block, Quant, Spec};
use std::path::{Path, PathBuf};

const NAME: &str = "tiny-qwen4";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fixture() -> PathBuf {
    root().join(NAME)
}

fn config() -> String {
    std::fs::read_to_string(fixture().join("config.json")).unwrap()
}

fn real_config() -> String {
    std::fs::read_to_string(root().join("popular/Qwen__Qwen4-35B-A3B/config.json")).unwrap()
}

fn floats(file: &str) -> Vec<f32> {
    let bytes = std::fs::read(fixture().join("reference").join(file)).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn meta(file: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture().join("reference").join(file)).unwrap()).unwrap()
}

fn hidden_streams() -> Vec<f32> {
    let m = meta(&format!("{NAME}.hidden.json"));
    let scales: Vec<f32> = m["scales"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    let bytes = std::fs::read(fixture().join("reference").join(format!("{NAME}.hidden.streams.i16"))).unwrap();
    let q: Vec<i16> = bytes.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b)).collect();
    let each = q.len() / scales.len();
    q.iter().enumerate().map(|(i, v)| *v as f32 * scales[i / each]).collect()
}

#[test]
fn the_tiny_qwen4_config_describes_hyper_connections_the_pooled_indexer_and_the_moe_hybrid() {
    let spec = Spec::describe_hf_config(&config()).unwrap();
    assert_eq!(spec.layers.pattern, vec![Block::Linear, Block::Linear, Block::Linear, Block::Full]);
    assert_eq!(Spec::from_hf_config_serving(&config()).unwrap().gated_residual().map(|h| h.streams), Some(4));
    let index = spec.attention.indexer.as_ref().expect("indexer_budget names an indexer");
    assert_eq!((index.heads, index.head_dim, index.topk, index.kpool), (4, 64, 16, 4));
    let moe = spec.moe.as_ref().unwrap();
    assert_eq!((moe.experts, moe.active, moe.expert_intermediate, moe.shared_intermediate), (8, Some(2), 32, 32));
    assert!(spec.attention.output_gate);
}

#[test]
fn the_fixture_checkpoint_has_the_real_tensor_layout_with_sharded_ngram_tables() {
    let bytes = std::fs::read(fixture().join("model.safetensors")).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let shape = |name: &str| st.tensor(name).unwrap_or_else(|_| panic!("{name} missing")).shape().to_vec();
    let p = "model.language_model.";
    assert_eq!(shape(&format!("{p}layers.0.attn_hyper_connection.input_mix_weight_down.weight")), vec![16, 4 * 128]);
    assert_eq!(shape(&format!("{p}layers.3.self_attn.indexer.index_qk_proj.weight")), vec![5 * 64, 128]);
    assert_eq!(shape(&format!("{p}layers.3.mlp.experts.gate_up_proj")), vec![8, 64, 128]);
    assert_eq!(shape(&format!("{p}layers.3.mlp.experts.down_proj")), vec![8, 128, 32]);
    let shards = 4;
    let rows: usize = (0..shards).map(|i| shape(&format!("{p}layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"))[0]).sum();
    assert_eq!(rows, 4096);
    assert_eq!(shape(&format!("{p}layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"))[1], 32);
    let size: u64 = std::fs::read_dir(fixture()).unwrap().flatten().chain(std::fs::read_dir(fixture().join("reference")).unwrap().flatten()).map(|e| e.metadata().unwrap().len()).sum();
    assert!(size < 5 * 1024 * 1024, "{size} bytes");
}

#[test]
fn the_reference_loads_with_finite_prefill_decode_and_hidden_streams() {
    let m = meta(&format!("{NAME}.ref.json"));
    let vocab = m["vocab"].as_u64().unwrap() as usize;
    let tokens = m["tokens"].as_array().unwrap().len();
    let steps = m["decode_steps"].as_u64().unwrap() as usize;
    assert_eq!((vocab, tokens, steps), (512, 30, 4));
    let finite = |v: &[f32]| v.iter().all(|x| x.is_finite()) && v.iter().any(|x| *x != 0.0);
    let prefill = floats(&format!("{NAME}.ref.bin"));
    assert_eq!(prefill.len(), tokens * vocab);
    assert!(finite(&prefill));
    let top = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u64;
    assert_eq!(top(&prefill[(tokens - 1) * vocab..]), m["greedy"][0].as_u64().unwrap());
    let decode = floats(&format!("{NAME}.decode.logits.bin"));
    assert_eq!(decode.len(), steps * vocab);
    for s in 0..steps {
        assert_eq!(top(&decode[s * vocab..(s + 1) * vocab]), m["greedy"][s + 1].as_u64().unwrap(), "decode step {s}");
    }
    let hidden = hidden_streams();
    assert_eq!(hidden.len(), 3 * tokens * 4 * 128);
    assert!(finite(&hidden));
    assert!(m["decode_vs_recompute"].as_f64().unwrap() < 1e-3);
}

#[test]
fn the_engine_serves_qwen4_moe_from_the_shared_family_spec() {
    let s = Spec::from_hf_config(&config()).unwrap_or_else(|e| panic!("{e:#}"));
    s.runnable().unwrap();
    assert_eq!(s.name, "qwen4_moe");
    assert!(s.refused.is_empty());
    let p = s.prelude.as_ref().expect("ple_layer_ids names a prelude");
    assert_eq!((p.module.as_str(), p.layers.clone()), ("ple", vec![1]));
    assert_eq!((p.params["ngram_heads"], p.params["ple_head_dim"], p.params["ple_conv_state"]), (4.0, 32.0, 9.0));
    assert_eq!(p.params["ngram_rows"] as usize % 512, 0, "make_ngram_vocab_size_divisible_by 512 pads the table");
}

#[test]
fn the_real_qwen4_35b_a3b_config_serves_text_with_offload_sized_pieces() {
    let s = Spec::from_hf_config_serving(&real_config()).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!((s.layers.count, s.dims.hidden, (0..s.layers.count).filter(|&i| s.block(i) == Block::Full).count()), (40, 2048, 10));
    let p = s.prelude.as_ref().unwrap();
    assert_eq!((p.layers.clone(), p.params["ngram_heads"], p.params["ple_head_dim"]), (vec![1], 16.0, 128.0));
    let a = &s.attention.params;
    assert_eq!((a["index_groups"], a["index_out"]), (512.0, 2051.0));
    let moe = s.moe.as_ref().unwrap();
    assert_eq!((moe.experts, moe.active, moe.expert_intermediate, moe.shared_intermediate), (256, Some(8), 512, 512));
    assert_eq!(s.gated_residual().map(|h| (h.streams, h.params["hc_lowrank"])), Some((4, 256.0)));
    assert!(s.vision.is_none());
    assert_eq!(s.quant, Quant::Bf16);
    assert!(s.mtp.is_some() && s.streamed_mtp());
    assert_eq!(s.draft_width(), 4 * 2048);
}

#[test]
fn the_planner_counts_the_real_checkpoint_near_the_hub_size() {
    let s = Spec::from_hf_config_serving(&real_config()).unwrap();
    let a = specrt::anatomy::ModelAnatomy::new(&s, 0, None);
    let gb = a.total_bytes as f64 / 1e9;
    eprintln!("{gb:.1} GB counted, hub 113.6 GB");
    assert!(gb > 113.6 * 0.85 && gb < 113.6, "{gb} GB (the hub size also holds the vision tower and the MTP layer)");
}

#[test]
fn the_plan_wraps_every_block_in_the_four_stream_residual_and_runs_the_prelude() {
    let s = Spec::from_hf_config_serving(&config()).unwrap();
    let p = s.prelude.as_ref().unwrap();
    for phase in [Phase::Prefill, Phase::Decode] {
        let plan = Plan::build(&s, phase, true);
        for block in [Block::Linear, Block::Full] {
            let ops = plan.layer_of(block, true);
            assert!(!ops.iter().any(|o| matches!(o, Op::Norm { .. })), "{block:?}");
            assert!(ops.iter().take(p.node.len()).enumerate().all(|(i, o)| *o == Op::Prelude { node: i as u8 }));
        }
        specrt::signature::validate_plan(&plan, &s).unwrap();
    }
}

#[test]
fn the_loader_joins_the_ngram_shards_and_reads_the_fused_experts() {
    let s = Spec::from_hf_config_serving(&config()).unwrap();
    let ck = specrt::weights::Checkpoint::open(&fixture()).unwrap();
    let names: Vec<String> = ck.layer(&s, 1).unwrap().prelude.into_iter().map(|(n, _)| n).collect();
    assert!(names.contains(&"ple_embedding.ngram_embedding.weight".to_string()), "{names:?}");
    ck.layer(&s, 3).unwrap();
}

#[test]
fn the_ngram_table_is_uploaded_in_its_stored_bf16_bytes_and_the_planner_counts_those_bytes() {
    let s = Spec::from_hf_config_serving(&config()).unwrap();
    let ck = specrt::weights::Checkpoint::open(&fixture()).unwrap();
    let mut staged = s.clone();
    ck.complete_prelude(&mut staged, 0).unwrap();
    let stored = ck.stored_prelude(&staged, 1, 1).unwrap();
    let (name, parts) = stored.iter().find(|(n, _)| n == "ple_embedding.ngram_embedding.weight").expect("the table stays stored");
    let uploaded: usize = parts.parts.iter().map(|p| p.len()).sum();
    let pre = staged.prelude.as_ref().unwrap();
    let (_, len) = pre.weights().into_iter().find(|(w, _)| w == name).unwrap();
    let values = staged.prelude_weight_len(&len, 1).unwrap();
    assert_eq!((parts.elem, uploaded), (2, values * 2), "bf16 on the device, never widened to f32");
    assert!(parts.parts.len() > 1, "one part per checkpoint shard, joined only on the device");
    let counted = specrt::anatomy::ModelAnatomy::new(&staged, 0, None).layers[1].params;
    assert!(counted >= values as u64);
    let planned: Vec<String> = specrt::runtime::planned_weight_names(&ck, &staged);
    assert!(planned.iter().all(|n| !n.contains("ngram_embedding.shard_")), "the parts are not planned twice");
}

fn planner_and_loader_table_bytes(spec: &Spec, ck: &specrt::weights::Checkpoint, layer: usize) -> (u64, u64) {
    let mut staged = spec.clone();
    ck.complete_prelude(&mut staged, 0).unwrap();
    let planned: u64 = specrt::anatomy::prelude_weight_bytes(&staged, layer).into_iter().filter(|(w, _)| w.contains("ngram_embedding")).map(|(_, b)| b).sum();
    let stored = ck.stored_prelude(&staged, layer, layer).unwrap();
    let uploaded: u64 = stored.iter().filter(|(n, _)| n.contains("ngram_embedding")).map(|(_, s)| s.parts.iter().map(|p| p.len() as u64).sum::<u64>()).sum();
    (planned, uploaded)
}

#[test]
fn the_planner_counts_the_ngram_table_bytes_the_loader_uploads_on_the_tiny_fixture() {
    let s = Spec::from_hf_config_serving(&config()).unwrap();
    let ck = specrt::weights::Checkpoint::open(&fixture()).unwrap();
    let (planned, uploaded) = planner_and_loader_table_bytes(&s, &ck, 1);
    assert!(planned > 0);
    assert_eq!(planned, uploaded);
}

#[test]
#[ignore = "reads the real Qwen4 safetensors headers from the hub, set HF_HUB_CACHE"]
fn the_planner_counts_the_ngram_table_bytes_the_loader_uploads_on_the_real_headers() {
    let mut s = Spec::from_hf_config_serving(&real_config()).unwrap();
    s.repo = "Qwen/Qwen4-35B-A3B".into();
    let ck = specrt::weights::Checkpoint::for_repo(&s.repo).unwrap();
    let (planned, uploaded) = planner_and_loader_table_bytes(&s, &ck, 1);
    assert_eq!(planned, 40_960_917_504);
    assert_eq!(planned, uploaded);
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

const TOLERANCE: f32 = 1e-3;

fn reference() -> (Vec<u32>, Vec<u32>, usize) {
    let m = meta(&format!("{NAME}.ref.json"));
    let ids = |k: &str| -> Vec<u32> { m[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect() };
    (ids("tokens"), ids("greedy"), m["vocab"].as_u64().unwrap() as usize)
}

fn top(row: &[f32]) -> u32 {
    row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

fn engine() -> Spec {
    let mut s = Spec::from_hf_config_serving(&config()).unwrap_or_else(|e| panic!("{e:#}"));
    s.repo = fixture().display().to_string();
    s.runtime.split_activations = Some(true);
    s
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_four_stream_residual_matches_the_reference_streams_of_layers_0_1_and_3() {
    let s = engine();
    let (tokens, _, _) = reference();
    let width = 4 * s.dims.hidden;
    let mut rt = specrt::runtime::Runtime::load(&s, 256).unwrap();
    let trace = rt.trace_streams(&tokens, &Default::default()).unwrap();
    let want = hidden_streams();
    let n = tokens.len();
    let worst: Vec<f32> =
        [0usize, 1, 3].into_iter().enumerate().map(|(k, layer)| max_diff(&trace.layers[layer * n * width..(layer + 1) * n * width], &want[k * n * width..(k + 1) * n * width])).collect();
    eprintln!("stream diffs {worst:?}");
    assert!(worst.iter().all(|&d| d <= TOLERANCE), "{worst:?}");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_engine_matches_transformers_prefill_logits_and_four_greedy_decode_steps() {
    use specrt::runtime::{DecodeRow, Runtime, Sampling};
    let s = engine();
    let (tokens, greedy, vocab) = reference();
    let mut rt = Runtime::load_batched(&s, 256, 1).unwrap_or_else(|e| panic!("{e:#}"));
    let trace = rt.trace_streams(&tokens, &Default::default()).unwrap();
    let prefill = floats(&format!("{NAME}.ref.bin"));
    let p = max_diff(&trace.logits, &prefill);
    eprintln!("prefill logits max abs {p:e}");
    assert!(p <= TOLERANCE, "prefill logits max abs {p}");
    let decode = floats(&format!("{NAME}.decode.logits.bin"));
    let mut st = rt.stepper().unwrap();
    let first = rt.prefill_slot(&mut st, 0, &tokens, 0, Some((Sampling::GREEDY, 0))).unwrap();
    assert_eq!(first, Some(greedy[0]));
    for step in 0..4 {
        let row = DecodeRow { slot: 0, token: greedy[step], pos: tokens.len() + step, sampling: Sampling::GREEDY, step: step as u32 + 1 };
        let next = rt.decode(&mut st, &[row]).unwrap();
        let got = rt.step_logits(&st, 0, 1).unwrap();
        let d = max_diff(&got, &decode[step * vocab..(step + 1) * vocab]);
        eprintln!("decode step {} logits max abs {d:e}", step + 1);
        assert!(d <= TOLERANCE, "decode step {} max abs {d}", step + 1);
        assert_eq!(next[0], greedy[step + 1]);
        assert_eq!(top(&got), greedy[step + 1]);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn two_served_slots_decode_side_by_side_and_match_greedy() {
    use specrt::runtime::{DecodeRow, Layout, Runtime, Sampling};
    let s = engine();
    let (tokens, greedy, _) = reference();
    let mut other: Vec<u32> = tokens.iter().rev().copied().collect();
    other[5] = 1;
    let max_ctx = 256;
    let pages = max_ctx / specrt::codegen::PAGE;
    let run = |rt: &mut Runtime, prompts: &[(usize, &[u32])]| -> Vec<Vec<u32>> {
        let mut st = rt.stepper().unwrap();
        let mut out: Vec<Vec<u32>> = prompts.iter().map(|_| Vec::new()).collect();
        for (i, (slot, prompt)) in prompts.iter().enumerate() {
            let t = rt.prefill_slot(&mut st, *slot, prompt, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap();
            out[i].push(t);
        }
        for step in 0..4 {
            let rows: Vec<DecodeRow> = prompts
                .iter()
                .zip(&out)
                .map(|((slot, prompt), o)| DecodeRow { slot: *slot, token: *o.last().unwrap(), pos: prompt.len() + o.len() - 1, sampling: Sampling::GREEDY, step: step as u32 + 1 })
                .collect();
            let next = rt.decode(&mut st, &rows).unwrap();
            for (o, t) in out.iter_mut().zip(next) {
                o.push(t);
            }
        }
        out
    };
    let alone = {
        let mut rt = Runtime::load_batched(&s, max_ctx, 1).unwrap();
        run(&mut rt, &[(0, &other)]).remove(0)
    };
    let layout = Layout { max_ctx, slots: 2, kv_blocks: 2 * pages, prefill_chunk: 64, kv_planes: 2, kv_headroom: 0, state_on_demand: false };
    let mut rt = Runtime::load_layout(&s, layout).unwrap();
    rt.set_block_table(0, &(0..pages as u32).rev().collect::<Vec<_>>()).unwrap();
    rt.set_block_table(1, &(pages as u32..2 * pages as u32).collect::<Vec<_>>()).unwrap();
    let both = run(&mut rt, &[(0, &tokens), (1, &other)]);
    assert_eq!(both[0], greedy);
    assert_eq!(both[1], alone);
}

const REAL_NVFP4: &str = "RadixArk/Qwen4-35B-A3B-NVFP4";
const GREEDY_TOKENS: usize = 64;
const PROMPT: &str = "The capital of France is";

fn real_runtime(slots: usize) -> (Spec, specrt::runtime::Runtime) {
    let mut s = specrt::engine::resolve_spec(REAL_NVFP4).unwrap();
    assert!(s.batched_only());
    s.runtime.split_activations = Some(true);
    let rt = specrt::runtime::Runtime::load_batched(&s, 512, slots).unwrap_or_else(|e| panic!("{e:#}"));
    (s, rt)
}

fn real_prompt() -> Vec<u32> {
    let tok = tokenizers::Tokenizer::from_file(
        specrt::weights::find_in_snapshot(REAL_NVFP4, "tokenizer.json").unwrap_or_else(|_| specrt::weights::find_in_snapshot(REAL_NVFP4, "tokenizer-compat/tokenizer.json").unwrap()),
    )
    .unwrap();
    tok.encode(PROMPT, false).unwrap().get_ids().to_vec()
}

fn greedy_run(rt: &mut specrt::runtime::Runtime, tokens: &[u32], slot: usize, forced: Option<&[u32]>) -> (Vec<u32>, Vec<f32>) {
    use specrt::runtime::{DecodeRow, Sampling};
    let vocab = rt.spec().dims.vocab;
    let mut st = rt.stepper().unwrap();
    let first = rt.prefill_slot(&mut st, slot, tokens, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap();
    let mut out = vec![first];
    let mut logits = Vec::new();
    for step in 0..GREEDY_TOKENS - 1 {
        let token = forced.map_or(*out.last().unwrap(), |f| f[step]);
        let row = DecodeRow { slot, token, pos: tokens.len() + step, sampling: Sampling::GREEDY, step: step as u32 + 1 };
        out.push(rt.decode(&mut st, &[row]).unwrap()[0]);
        logits.extend(rt.step_logits(&st, 0, 1).unwrap());
    }
    assert_eq!(logits.len(), (GREEDY_TOKENS - 1) * vocab);
    (out, logits)
}

#[test]
#[ignore = "needs a CUDA GPU with 50 GB free, run by scripts/qwen4_real_gate.sh"]
fn the_real_nvfp4_checkpoint_decodes_deterministically_and_one_slot_agrees_with_two() {
    let tokens = real_prompt();
    let (_, mut one) = real_runtime(1);
    let (a, la) = greedy_run(&mut one, &tokens, 0, None);
    let (b, lb) = greedy_run(&mut one, &tokens, 0, None);
    eprintln!("prompt {tokens:?} greedy {a:?}");
    assert!(la.iter().all(|v| v.is_finite()), "logits are not finite");
    assert_eq!(a, b, "two runs on one slot differ");
    let rerun = max_diff(&la, &lb);
    eprintln!("two runs on one slot: max abs logit difference {rerun:e}");
    drop(one);
    let (_, mut two) = real_runtime(2);
    let (c, lc) = greedy_run(&mut two, &tokens, 1, None);
    let across = max_diff(&la, &lc);
    let first_split = a.iter().zip(&c).position(|(x, y)| x != y);
    eprintln!("one slot against two slots (slot 1): max abs logit difference {across:e}, first divergent greedy token {first_split:?}");
    assert_eq!(a[0], c[0], "top token differs between one slot and two slots");
    assert_eq!(first_split, None, "greedy tokens differ between one slot and two slots");
}

#[test]
#[ignore = "needs a CUDA GPU with 50 GB free and QWEN4_REAL_REF_DIR from scripts/qwen4_real_reference.py"]
fn the_real_nvfp4_checkpoint_agrees_with_the_transformers_bf16_reference() {
    let dir = PathBuf::from(std::env::var("QWEN4_REAL_REF_DIR").expect("QWEN4_REAL_REF_DIR"));
    let m: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("real.ref.json")).unwrap()).unwrap();
    let ids = |k: &str| -> Vec<u32> { m[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect() };
    let (tokens, greedy) = (ids("tokens"), ids("greedy"));
    assert_eq!(tokens, real_prompt());
    assert_eq!(greedy.len(), GREEDY_TOKENS);
    let read = |f: &str| -> Vec<f32> { std::fs::read(dir.join(f)).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect() };
    let (want, want_final) = (read("real.logits.bin"), read("real.final.bin"));
    let (s, mut rt) = real_runtime(1);
    let vocab = s.dims.vocab;
    let width = 4 * s.dims.hidden;
    let trace = rt.trace_streams(&tokens, &Default::default()).unwrap();
    let n = tokens.len();
    let layers = s.layers.count;
    let final_stream = &trace.layers[(layers - 1) * n * width + (n - 1) * width..(layers - 1) * n * width + n * width];
    let dot: f64 = final_stream.iter().zip(&want_final).map(|(a, b)| *a as f64 * *b as f64).sum();
    let norm = |v: &[f32]| v.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
    let cosine = dot / (norm(final_stream) * norm(&want_final));
    let prefill = max_diff(&trace.logits[(n - 1) * vocab..n * vocab], &want[..vocab]);
    let (ours, logits) = greedy_run(&mut rt, &tokens, 0, Some(&greedy));
    let rows = |v: &[f32], i: usize| v[i * vocab..(i + 1) * vocab].to_vec();
    let teacher_top1 = (0..GREEDY_TOKENS - 1).filter(|&i| top(&rows(&logits, i)) == greedy[i + 1]).count();
    let decode = (0..GREEDY_TOKENS - 1).map(|i| max_diff(&rows(&logits, i), &rows(&want, i + 1))).fold(0.0f32, f32::max);
    let free = run_free(&mut rt, &tokens);
    let diverged = free.iter().zip(&greedy).position(|(a, b)| a != b);
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    eprintln!("final stream cosine {cosine}");
    eprintln!("prefill last row max abs logit difference {prefill:e} of max abs logit {scale}");
    eprintln!("decode max abs logit difference {decode:e}");
    eprintln!("teacher forced top 1 {teacher_top1} of {}", GREEDY_TOKENS - 1);
    eprintln!("first divergent greedy token {diverged:?}");
    let _ = ours;
    assert!(teacher_top1 * 10 >= (GREEDY_TOKENS - 1) * 9, "teacher forced top 1 {teacher_top1}");
    assert_eq!(top(&trace.logits[(n - 1) * vocab..n * vocab]), greedy[0]);
}

fn run_free(rt: &mut specrt::runtime::Runtime, tokens: &[u32]) -> Vec<u32> {
    greedy_run(rt, tokens, 0, None).0
}
