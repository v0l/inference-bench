use crate::basalt::packs;
use crate::storage_pack::sized_pack;
use specrt::graph::Graph;
use specrt::options::Profile;
use specrt::placement::{DeviceConfig, LinkConfig};
use specrt::plan::{Buf, Op, Phase};
use specrt::solve::{PIN_POOL, PIN_SLOTS, PIN_TP, PlacementRequest, Target, solve_on};
use specrt::spec::Spec;
use specrt::storage::{OPT_HOST_BUDGET, TierSource};
use specrt::tp::{RankCut, rank_spec_of, supports};
use specrt::weights::{Checkpoint, Matrix, Mixer, MoeWeights, Stacked};
use std::path::Path;

const CHECKPOINTS: [&str; 4] = ["tiny-deepseek-v4", "tiny-deepseek-v41", "tiny-deepseek-v41-ue8m0", "tiny-deepseek-v41-int4s32"];
const TP: usize = 2;

fn resolved(path: &Path) -> Spec {
    let mut s = specrt::engine::resolve_spec(path.to_str().unwrap()).unwrap_or_else(|e| panic!("{}: {e:#}", path.display()));
    s.vision = None;
    s
}

fn checkpoint_spec(name: &str) -> Spec {
    resolved(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name))
}

fn join_cols<T: Copy>(parts: &[&[T]], rows: usize) -> Vec<T> {
    (0..rows).flat_map(|r| parts.iter().flat_map(move |p| p[r * (p.len() / rows)..(r + 1) * (p.len() / rows)].iter().copied())).collect()
}

fn values(m: &Matrix) -> Vec<u16> {
    match m {
        Matrix::Bf16(w) => w.to_vec(),
        Matrix::Mxfp8 { codes, scales } => specrt::dequant::MXFP8.decode_bf16(codes, scales).unwrap(),
        _ => panic!("a format this test does not decode"),
    }
}

fn assert_cols_join(what: &str, full: &Matrix, own: &[&Matrix], rows: usize) {
    let parts: Vec<Vec<u16>> = own.iter().map(|m| values(m)).collect();
    assert!(join_cols(&parts.iter().map(Vec::as_slice).collect::<Vec<_>>(), rows) == values(full), "{what}");
}

fn same_matrix(a: &Matrix, b: &Matrix) -> bool {
    match (a, b) {
        (Matrix::Bf16(a), Matrix::Bf16(b)) => a == b,
        (Matrix::Mxfp8 { codes: a, scales: x }, Matrix::Mxfp8 { codes: b, scales: y }) => a == b && x == y,
        _ => false,
    }
}

fn expert_bytes(s: &Stacked, entries: usize) -> Vec<Vec<u8>> {
    fn cut<T: Copy>(v: &[T], n: usize, raw: impl Fn(T) -> Vec<u8>) -> Vec<Vec<u8>> {
        assert!(v.len().is_multiple_of(n));
        v.chunks(v.len() / n).map(|c| c.iter().flat_map(|x| raw(*x)).collect()).collect()
    }
    let half = |v: u16| v.to_le_bytes().to_vec();
    let glue = |a: Vec<Vec<u8>>, b: Vec<Vec<u8>>| a.into_iter().zip(b).map(|(a, b)| [a, b].concat()).collect::<Vec<_>>();
    match s {
        Stacked::Bf16(w) => cut(w, entries, half),
        Stacked::Block { packed, scales } => glue(cut(packed, entries, |b| vec![b]), cut(scales, entries, |b| vec![b])),
        Stacked::Trellis { tiles, slots, shared } => {
            let mut out = glue(cut(tiles, entries - 1, |b| vec![b]), cut(slots, entries - 1, half));
            out.push(shared.iter().flat_map(|v| half(*v)).collect());
            out
        }
        Stacked::Filed(f) => expert_bytes(&f.materialize().unwrap(), entries),
        _ => panic!("an expert format this test does not cut"),
    }
}

fn assert_experts_split(what: &str, full: &MoeWeights, own: &[&MoeWeights], experts: usize) {
    let local = experts / TP;
    assert!(own.iter().all(|m| m.router == full.router && m.score_bias == full.score_bias), "{what}: every rank routes over all experts");
    for (name, pick) in [("gate", (|m| &m.gate) as fn(&MoeWeights) -> &Stacked), ("up", |m| &m.up), ("down", |m| &m.down)] {
        let all = expert_bytes(pick(full), experts + 1);
        for (rank, m) in own.iter().enumerate() {
            let part = expert_bytes(pick(m), local + 1);
            assert!(part[..local] == all[rank * local..(rank + 1) * local], "{what} {name}: rank {rank} holds its own experts");
            assert!(part[local] == all[experts], "{what} {name}: rank {rank} shared expert");
        }
    }
}

fn check_rank_weights(name: &str, mut spec: Spec) {
    let full = Checkpoint::for_repo(&spec.repo).unwrap().renamed(&spec.tensors);
    full.complete_prelude(&mut spec, 0).unwrap();
    let spec = &spec;
    supports(spec, TP).unwrap_or_else(|e| panic!("{name}: {e:#}"));
    let ranks: Vec<Spec> = (0..TP).map(|r| rank_spec_of(spec, TP, r).unwrap()).collect();
    let own: Vec<Checkpoint> = (0..TP).map(|r| full.for_rank(RankCut::new(spec, Graph::decoder(), TP, r).unwrap()).unwrap()).collect();
    let experts = spec.moe.as_ref().unwrap().experts;
    let mut split = std::collections::BTreeSet::new();
    for i in 0..spec.layers.count {
        let whole = full.layer_at(spec, i, i).unwrap_or_else(|e| panic!("{name} layer {i}: {e:#}"));
        let parts: Vec<_> = own.iter().zip(&ranks).map(|(c, s)| c.layer_at(s, i, i).unwrap_or_else(|e| panic!("{name} layer {i} on a rank: {e:#}"))).collect();
        let Mixer::Attention(a) = &whole.mixer else { panic!("{name} layer {i} has no attention") };
        let attn: Vec<_> = parts.iter().map(|p| if let Mixer::Attention(a) = &p.mixer { a } else { panic!("no attention on a rank") }).collect();
        let what = format!("{name} layer {i}");
        assert!(attn.iter().all(|r| same_matrix(&r.qkv, &a.qkv)), "{what}: the latent projections stay whole");
        assert_cols_join(&format!("{what} o"), &a.o, &attn.iter().map(|r| &r.o).collect::<Vec<_>>(), spec.dims.hidden);
        for (k, (weight, v)) in a.extra.iter().enumerate() {
            let joined: Vec<f32> = attn.iter().flat_map(|r| r.extra[k].1.iter().copied()).collect();
            if attn[0].extra[k].1.len() == v.len() {
                assert!(attn.iter().all(|r| r.extra[k].1 == *v), "{what} {weight} is the same on every rank");
            } else {
                assert!(joined == *v, "{what} {weight} joins back to the whole tensor");
                split.insert(weight.clone());
            }
        }
        for (k, (weight, v)) in a.packed.iter().enumerate() {
            if attn[0].packed[k].1.len() == v.len() {
                assert!(attn.iter().all(|r| r.packed[k].1 == *v), "{what} {weight} is the same on every rank");
            } else {
                assert!(attn.iter().flat_map(|r| r.packed[k].1.iter().copied()).collect::<Vec<_>>() == v[..], "{what} {weight} blocks join back");
                split.insert(weight.clone());
            }
        }
        assert!(parts.iter().all(|p| p.hyper == whole.hyper && p.gated == whole.gated && p.prelude == whole.prelude), "{what}: residual streams and prelude stay whole");
        if let Some(m) = &whole.moe {
            assert_experts_split(&what, m, &parts.iter().map(|p| p.moe.as_ref().unwrap()).collect::<Vec<_>>(), experts);
        }
    }
    assert_eq!(split.iter().map(String::as_str).collect::<Vec<_>>(), ["o_a_proj.weight", "q_b_proj.weight", "sinks"], "{name}");
}

fn latent_output(spec: &Spec, a: &specrt::weights::Attn, latent: &[f64]) -> Vec<f64> {
    let param = |n: &str| spec.attention.params[n] as usize;
    let extra = |n: &str| &a.extra.iter().find(|(w, _)| w == n).unwrap().1;
    let dot = |w: &[f32], x: &[f64]| w.iter().zip(x).map(|(w, x)| *w as f64 * x).sum::<f64>();
    let (groups, width) = (param("o_groups"), spec.q_dim() / param("o_groups"));
    let heads: Vec<f64> = extra("q_b_proj.weight").chunks(param("q_lora_rank")).map(|row| dot(row, latent)).collect();
    assert_eq!(heads.len(), spec.q_dim());
    let per_group = param("o_lora_rank") * width;
    let grouped: Vec<f64> =
        (0..groups).flat_map(|g| extra("o_a_proj.weight")[g * per_group..(g + 1) * per_group].chunks(width).map(|row| dot(row, &heads[g * width..(g + 1) * width])).collect::<Vec<_>>()).collect();
    assert_eq!(grouped.len(), spec.o_dim());
    let o: Vec<f32> = values(&a.o).into_iter().map(specrt::weights::bf16_to_f32).collect();
    o.chunks(spec.o_dim()).map(|row| dot(row, &grouped)).collect()
}

#[test]
fn rank_partials_of_the_latent_output_path_sum_to_the_whole_output() {
    for name in CHECKPOINTS {
        let mut spec = checkpoint_spec(name);
        let full = Checkpoint::for_repo(&spec.repo).unwrap().renamed(&spec.tensors);
        full.complete_prelude(&mut spec, 0).unwrap();
        let latent: Vec<f64> = (0..spec.attention.params["q_lora_rank"] as usize).map(|i| ((i * 37 % 19) as f64 - 9.0) / 7.0).collect();
        for layer in 0..spec.layers.count {
            let whole = latent_output(&spec, &full.layer_attention(&spec, layer).unwrap(), &latent);
            let mut sum = vec![0.0; whole.len()];
            for rank in 0..TP {
                let own = full.for_rank(RankCut::new(&spec, Graph::decoder(), TP, rank).unwrap()).unwrap();
                let r = rank_spec_of(&spec, TP, rank).unwrap();
                let partial = latent_output(&r, &own.layer_attention(&r, layer).unwrap(), &latent);
                assert!(partial.iter().zip(&whole).any(|(p, w)| (p - w).abs() > 1e-6), "{name} layer {layer}: rank {rank} alone is not the output");
                sum.iter_mut().zip(partial).for_each(|(s, p)| *s += p);
            }
            let scale = whole.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(scale > 0.0 && sum.iter().zip(&whole).all(|(s, w)| (s - w).abs() <= 1e-12 * scale), "{name} layer {layer}");
        }
    }
}

#[test]
fn every_v4_checkpoint_format_splits_by_head_group_and_expert_and_joins_back() {
    for name in CHECKPOINTS {
        check_rank_weights(name, checkpoint_spec(name));
    }
}

#[test]
fn every_v41_pack_splits_by_head_group_and_expert_and_joins_back() {
    for pack in packs::PACKS {
        let (dir, _open) = packs::open("tp-latent", pack);
        check_rank_weights(pack, resolved(&dir.file(pack, 0)));
    }
}

#[test]
fn rank_specs_halve_heads_and_groups_and_keep_the_latent_widths() {
    for name in CHECKPOINTS {
        let s = checkpoint_spec(name);
        for rank in 0..TP {
            let r = rank_spec_of(&s, TP, rank).unwrap();
            assert_eq!((r.attention.heads * TP, r.attention.kv_heads), (s.attention.heads, s.attention.kv_heads), "{name}");
            assert_eq!((r.q_dim() * TP, r.o_dim() * TP, r.qkv_rows()), (s.q_dim(), s.o_dim(), s.qkv_rows()), "{name}");
            assert_eq!(r.state, s.state, "{name}: the shared latent KV is whole on every rank");
            assert_eq!(specrt::runtime::kv_block_bytes(&r, 1), specrt::runtime::kv_block_bytes(&s, 1), "{name}");
            r.validate().unwrap_or_else(|e| panic!("{name} rank {rank}: {e:#}"));
            for k in specrt::codegen::described_kernels(&r, 1, 512, &kir::Target::sm_120()).unwrap_or_else(|e| panic!("{name}: {e:#}")).iter().flatten() {
                k.validate().unwrap_or_else(|e| panic!("{name} {}: {e}", k.name));
            }
        }
    }
}

#[test]
fn a_split_param_that_tp_does_not_divide_is_refused_by_name() {
    let mut s = checkpoint_spec("tiny-deepseek-v41");
    s.attention.params.insert("o_groups".into(), 1.0);
    let e = format!("{:#}", supports(&s, TP).unwrap_err());
    assert!(e.contains("o_groups"), "{e}");
    let mut s = checkpoint_spec("tiny-deepseek-v41");
    s.attention.tp_split.clear();
    let e = format!("{:#}", supports(&s, TP).unwrap_err());
    assert!(e.contains("tp_split"), "{e}");
}

#[test]
fn both_v41_residual_sites_reduce_before_the_streams_take_them() {
    let s = checkpoint_spec("tiny-deepseek-v41");
    let r = rank_spec_of(&s, TP, 0).unwrap();
    for phase in [Phase::Prefill, Phase::Decode] {
        let plan = Graph::decoder().plan(&r, phase, true).unwrap();
        let plan = specrt::compile::compile(&r, plan, &kir::Target::sm_120(), &specrt::compile::Options::ranked(Graph::decoder().shards().unwrap(), true, 512)).unwrap();
        for b in &plan.blocks {
            let ops = specrt::plan::flatten(&b.ops);
            let reduces: Vec<usize> = ops.iter().enumerate().filter(|(_, o)| **o == Op::AllReduce).map(|(i, _)| i).collect();
            assert_eq!(reduces.len(), 2, "{:?}", b.layers);
            for i in reduces {
                assert!(matches!(ops[i - 1], Op::Linear { output: Buf::Partial, .. } | Op::MoeCombine), "{:?} before the reduce", ops[i - 1]);
                assert_eq!(ops[i + 1], Op::HyperPost, "{:?}", b.layers);
            }
        }
    }
}

fn card(ordinal: usize) -> DeviceConfig {
    DeviceConfig {
        name: format!("box/gpu{ordinal}"),
        host: Some("box".into()),
        ordinal: Some(ordinal),
        memory_gib: 94.0,
        bandwidth_gbs: 1800.0,
        tflops: 1000.0,
        peer: Some(LinkConfig { latency_ms: 0.01, bandwidth_gbs: 50.0 }),
        reserve_gib: None,
        address: None,
        link: LinkConfig::default(),
        offload: None,
        wgpu: false,
    }
}

#[test]
fn the_1214_pack_solves_to_one_tensor_parallel_group_when_tp_is_asked_for() {
    let pack = sized_pack::SizedPack::new("tp-latent");
    let spec = resolved(&pack.file);
    supports(&spec, TP).unwrap_or_else(|e| panic!("{e:#}"));
    let devices = [card(0), card(1)];
    let source = TierSource { ram_available: 60 << 30, nvme_free: 4 << 40, nvme_path: Some("/tmp".into()), profile: None, structure: None };
    let pins = [(PIN_TP.to_string(), 2.into()), (PIN_SLOTS.to_string(), 4.into()), (PIN_POOL.to_string(), 4_000_000_000u64.into())].into();
    let target = Target { context: Some(65536), memory: None, slots: Some(4) };
    let s = solve_on(&PlacementRequest { mode: Profile::MaxPerformance, target, pins, devices: &devices, spec: &spec, tiers: Some(&source) }, &[]).unwrap_or_else(|e| panic!("{e:#}"));
    println!("{}\n{}\n{:?}", s.strategy, s.placement.render(), s.options);
    assert!(s.shortfall.is_none(), "{:?}", s.shortfall);
    s.placement.ensure_runnable().unwrap();
    let [stage] = s.placement.stages.as_slice() else { panic!("{}", s.placement.render()) };
    assert_eq!((s.tp, stage.tp, stage.start, stage.end), (2, 2, 0, spec.layers.count));
    assert_eq!(s.ordinals(), [0, 1]);
    assert!(stage.used_bytes() <= stage.memory_bytes, "{}", s.placement.render());
    if let Some(host) = s.options.get(OPT_HOST_BUDGET).and_then(|v| v.as_u64()) {
        assert!(host <= source.ram_available, "both ranks together pin {host} bytes");
    }
}
