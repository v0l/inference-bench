#[path = "common/basalt_packs.rs"]
mod packs;
#[path = "common/drafter_tensors.rs"]
mod tensors;

use specrt::draft_block::{BlockDraftConfig, Tensors};
use specrt::engine::resolve_spec;
use specrt::runtime::block_device::DeviceBlockDrafter;
use specrt::runtime::block_draft::{BlockDrafter, HostDrafter};
use specrt::runtime::step::DecodeRow;
use specrt::runtime::{Layout, Runtime, Sampling, SpecRow};
use specrt::spec::Spec;
use std::path::Path;

const CONTEXT: usize = 256;
const NEW_TOKENS: usize = 32;
const CONFIDENCE_BOUND: f32 = 2e-2;

fn drafting(path: &Path) -> Spec {
    let mut spec = resolve_spec(path.to_str().unwrap()).unwrap_or_else(|e| panic!("{e:#}"));
    let mtp = spec.mtp.as_mut().expect("the pack carries a drafter");
    mtp.speculate = true;
    mtp.draft_tokens = mtp.max_draft_tokens();
    spec
}

fn runtime(spec: &Spec) -> Runtime {
    let pages = CONTEXT.div_ceil(specrt::codegen::PAGE);
    let layout = Layout { max_ctx: CONTEXT, slots: 1, kv_blocks: pages, prefill_chunk: 128, kv_planes: 1, kv_headroom: 0, state_on_demand: false };
    let mut rt = Runtime::load_layout(spec, layout).unwrap_or_else(|e| panic!("{e:#}"));
    rt.set_block_table(0, &(0..pages as u32).collect::<Vec<_>>()).unwrap();
    rt
}

fn prompt() -> Vec<u32> {
    let reference: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(packs::fixtures().join("greedy.json")).unwrap()).unwrap();
    reference["tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

fn target_only(spec: &Spec, prompt: &[u32]) -> Vec<u32> {
    let mut plain = spec.clone();
    plain.mtp.as_mut().unwrap().speculate = false;
    let mut rt = runtime(&plain);
    assert!(!rt.has_block_drafter());
    let mut st = rt.stepper().unwrap();
    let mut out = vec![rt.prefill_slot(&mut st, 0, prompt, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()];
    while out.len() < NEW_TOKENS {
        let row = DecodeRow { slot: 0, token: *out.last().unwrap(), pos: prompt.len() + out.len() - 1, sampling: Sampling::GREEDY, step: out.len() as u32 };
        out.push(rt.decode(&mut st, &[row]).unwrap()[0]);
    }
    out
}

fn with_drafts(rt: &mut Runtime, prompt: &[u32]) -> Vec<u32> {
    let k = rt.block_draft_tokens().unwrap();
    let mut st = rt.stepper().unwrap();
    let mut out = vec![rt.prefill_slot(&mut st, 0, prompt, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()];
    let (mut rounds, mut accepted) = (0, 0);
    while out.len() < NEW_TOKENS {
        let row = SpecRow { slot: 0, token: *out.last().unwrap(), pos: prompt.len() + out.len() - 1, sampling: Sampling::GREEDY, step: out.len() as u32, max_accept: k };
        let emitted = rt.block_speculate(&[row], k).unwrap().remove(0);
        rounds += 1;
        accepted += emitted.len() - 1;
        out.extend(emitted);
    }
    out.truncate(NEW_TOKENS);
    println!("{rounds} rounds, {accepted} of {} drafted tokens accepted", rounds * k);
    out
}

fn drafts_like_its_host_reference(pack: &str, set: impl FnOnce(&mut Spec)) {
    let (dir, opened) = packs::open("draft", pack);
    let path = packs::with_engram_table(&dir, pack, "f8");
    let mut spec = drafting(&path);
    set(&mut spec);
    let config = BlockDraftConfig::from_hf(&std::fs::read_to_string(packs::fixtures().join("checkpoint-config.json")).unwrap()).unwrap();
    let mut host = HostDrafter::new(config.clone(), host_tensors(&opened, &spec, &config, &path));
    let prompt = prompt();
    let plain = target_only(&spec, &prompt);
    let mut rt = runtime(&spec);
    assert_eq!(with_drafts(&mut rt, &prompt), plain, "{pack}: drafting changes the greedy output");

    let pos = prompt.len() - 1;
    let first = specrt::draft_block::window_start(&config, pos);
    let mut st = rt.stepper().unwrap();
    rt.prefill_slot(&mut st, 0, &prompt, 0, Some((Sampling::GREEDY, 0))).unwrap();
    let taps: Vec<Vec<Vec<f32>>> = (first..=pos).map(|p| (0..config.targets.len()).map(|t| rt.tap_row_host(0, p, t).unwrap()).collect()).collect();
    for token in [plain[0], plain[1], prompt[0]] {
        let want = host.draft(0, &taps, pos, token).unwrap();
        let got = DeviceBlockDrafter { rt: &mut rt }.draft(0, &taps, pos, token).unwrap();
        let scale = want.confidence.iter().fold(1f32, |m, v| m.max(v.abs()));
        let worst = got.confidence.iter().zip(&want.confidence).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
        println!("{pack} token {token}: {:?} want {:?}, confidence worst {worst:e}", got.tokens, want.tokens);
        assert_eq!(got.tokens, want.tokens, "{pack} after token {token}");
        assert!(worst < CONFIDENCE_BOUND, "{pack} after token {token}: confidence {worst}");
    }
}

fn host_tensors(pack: &specrt::basalt::Pack, spec: &Spec, config: &BlockDraftConfig, path: &Path) -> Tensors {
    let mut out = tensors::drafter_tensors(pack);
    let ck = specrt::weights::Checkpoint::open(path).unwrap();
    let shape = [config.vocab_size, config.hidden_size];
    out.insert("embed.weight".into(), ck.f32_values("model.embed_tokens.weight", &shape).unwrap());
    out.insert("head.weight".into(), ck.f32_values("lm_head.weight", &shape).unwrap());
    assert_eq!(spec.dims.vocab, config.vocab_size);
    out
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_parked_drafter_lends_its_memory_and_drafts_the_same_after_waking() {
    use specrt::drafts::Wake;
    let (dir, _) = packs::open("parked", packs::PACKS[0]);
    let path = packs::with_engram_table(&dir, packs::PACKS[0], "f8");
    let mut spec = drafting(&path);
    let prompt = prompt();
    let mut fixed = runtime(&spec);
    assert!(!fixed.block_experts_paged());
    let want = with_drafts(&mut fixed, &prompt);
    let row = SpecRow { slot: 0, token: want[0], pos: prompt.len(), sampling: Sampling::GREEDY, step: 1, max_accept: 5 };
    let first = |rt: &mut Runtime| {
        let mut st = rt.stepper().unwrap();
        rt.prefill_slot(&mut st, 0, &prompt, 0, Some((Sampling::GREEDY, 0))).unwrap();
        rt.block_drafts(&[row]).unwrap().remove(0).tokens
    };
    let drafts = first(&mut fixed);
    drop(fixed);

    spec.runtime.offload.vram_budget = u64::MAX / 4;
    spec.runtime.offload.policy = specrt::offload::Policy::Lru;
    let pages = CONTEXT.div_ceil(specrt::codegen::PAGE);
    let layout = Layout { max_ctx: CONTEXT, slots: 1, kv_blocks: pages, prefill_chunk: 128, kv_planes: 1, kv_headroom: 0, state_on_demand: true };
    let mut rt = Runtime::load_layout(&spec, layout).unwrap_or_else(|e| panic!("{e:#}"));
    rt.set_block_table(0, &(0..pages as u32).collect::<Vec<_>>()).unwrap();
    rt.acquire_state(0).unwrap();
    assert!(rt.block_experts_paged());
    assert!(rt.block_drafts(&[row]).is_err(), "drafted without its experts");
    let whole = rt.usable_expert_slots();
    let free = || cudarc::driver::CudaContext::new(0).unwrap().mem_get_info().unwrap().0;
    let mut parked = Vec::new();
    for _ in 0..3 {
        assert_eq!(rt.wake_block_drafter(true).unwrap(), Wake::Ready);
        assert_eq!(first(&mut rt), drafts);
        rt.park_block_drafter().unwrap();
        assert!(rt.usable_expert_slots() >= whole);
        parked.push((rt.usable_expert_slots(), free()));
    }
    assert_eq!(parked[1], parked[2], "a cycle keeps memory or loses slots");
    assert_eq!(with_drafts(&mut rt, &prompt), want);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn an_mxfp4_pack_drafts_like_its_host_reference_and_keeps_the_greedy_output() {
    drafts_like_its_host_reference(packs::PACKS[0], |_| {});
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn an_stq_pack_with_cached_experts_drafts_like_its_host_reference_and_keeps_the_greedy_output() {
    drafts_like_its_host_reference(packs::PACKS[1], |spec| {
        spec.runtime.offload.vram_budget = u64::MAX / 4;
        spec.runtime.offload.expert_slots = 2;
    });
}
