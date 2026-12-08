use specrt::runtime::{DecodeRow, Layout, Runtime, Sampling, SpecRow};
use specrt::spec::Spec;
use std::path::Path;

const STRUCT: &str = "Output a JSON array of 200 objects, no prose, no fence. Keys in order: \"id\" (1..200), \"name\" (\"item_\"+id), \"category\" (cycle alpha,beta,gamma,delta), \"value\" (id*7), \"active\" (true if id even), \"tags\" ([\"t1\",\"t2\"]). Start with [ end with ].";

fn spec(k: usize) -> Spec {
    let name = std::env::var("SPECRT_QUASAR_SPEC").unwrap_or_else(|_| "qwen3.8-27b-quasar-nvfp4".into());
    let path = if name.ends_with(".toml") { Path::new(&name).to_path_buf() } else { Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.toml")) };
    let mut s = Spec::load(&path).unwrap();
    s.mtp.as_mut().unwrap().draft_tokens = k;
    s
}

fn prompt(s: &Spec) -> Vec<u32> {
    let tok = specrt::engine::without_truncation(tokenizers::Tokenizer::from_file(specrt::weights::find_in_snapshot(&s.repo, "tokenizer.json").unwrap()).unwrap()).unwrap();
    let text = format!("<|im_start|>user\n{STRUCT}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    tok.encode(text, false).unwrap().get_ids().to_vec()
}

fn layout() -> Layout {
    let pages = 1024usize.div_ceil(specrt::codegen::PAGE);
    Layout { max_ctx: 1024, slots: 1, kv_blocks: pages, prefill_chunk: 512, kv_planes: 1, kv_headroom: 0, state_on_demand: false }
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn peak(a: &[f32]) -> f32 {
    a.iter().fold(0.0f32, |m, x| m.max(x.abs()))
}

fn top2(row: &[f32]) -> (usize, usize, f32) {
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.select_nth_unstable_by(1, |&a, &b| row[b].total_cmp(&row[a]));
    let (a, b) = if row[idx[0]] >= row[idx[1]] { (idx[0], idx[1]) } else { (idx[1], idx[0]) };
    (a, b, row[a] - row[b])
}

struct Probe {
    window: specrt::runtime::Trace,
    single: Vec<specrt::runtime::Trace>,
    tokens: Vec<u32>,
    vocab: usize,
    hidden: usize,
    layers: usize,
}

fn probe(k: usize, window_tokens: Option<Vec<u32>>) -> Probe {
    let s = spec(k);
    let p = prompt(&s);
    let (vocab, hidden, layers) = (s.dims.vocab, s.dims.hidden, s.layers.count);
    let mut rt = Runtime::load_layout(&s, layout()).unwrap();
    let pages = 1024usize.div_ceil(specrt::codegen::PAGE) as u32;
    rt.set_block_table(0, &(0..pages).collect::<Vec<_>>()).unwrap();
    let mut st = rt.stepper().unwrap();
    st.set_graphs(false);
    let t0 = rt.prefill_slot(&mut st, 0, &p, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap();
    let mut tokens = vec![t0];
    tokens.extend(window_tokens.unwrap_or_else(|| (1..=k as u32).map(|i| 100 + i).collect()));
    tokens.truncate(k + 1);
    let row = SpecRow { slot: 0, token: t0, pos: p.len(), sampling: Sampling::GREEDY, step: 0, max_accept: 0 };
    let window = rt.trace_verify_window(row, &tokens[1..]).unwrap();
    let single = (0..=k)
        .map(|j| rt.trace_decode_row(&mut st, DecodeRow { slot: 0, token: tokens[j], pos: p.len() + j, sampling: Sampling::GREEDY, step: j as u32 }).unwrap())
        .collect();
    Probe { window, single, tokens, vocab, hidden, layers }
}

#[test]
#[ignore = "needs a CUDA GPU with about 30 GB free and the QUASAR NVFP4 checkpoint"]
fn first_op_where_a_window_row_leaves_the_single_row() {
    let k: usize = std::env::var("SPECRT_WINDOW_K").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let upto: usize = std::env::var("SPECRT_TRACE_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let s = spec(k);
    let p = prompt(&s);
    let mut rt = Runtime::load_layout(&s, layout()).unwrap();
    let pages = 1024usize.div_ceil(specrt::codegen::PAGE) as u32;
    rt.set_block_table(0, &(0..pages).collect::<Vec<_>>()).unwrap();
    let mut st = rt.stepper().unwrap();
    st.set_graphs(false);
    let t0 = rt.prefill_slot(&mut st, 0, &p, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap();
    let drafts: Vec<u32> = (1..=k as u32).map(|i| 100 + i).collect();
    let row = SpecRow { slot: 0, token: t0, pos: p.len(), sampling: Sampling::GREEDY, step: 0, max_accept: 0 };
    let win = rt.trace_verify_ops(row, &drafts, upto).unwrap();
    let one = rt.trace_decode_ops(&mut st, DecodeRow { slot: 0, token: t0, pos: p.len(), sampling: Sampling::GREEDY, step: 0 }, upto).unwrap();
    let mut first = None;
    for (a, b) in win.iter().zip(&one) {
        let mut parts = Vec::new();
        for ((name, wv), (_, sv)) in a.buffers.iter().zip(&b.buffers) {
            let d = max_abs(wv, sv);
            if d > 0.0 {
                parts.push(format!("{name} {d:.3e}/{:.3}", peak(sv)));
            }
        }
        eprintln!("layer {} op {} {:28} {:28} {}", a.layer, a.index, a.op, b.op, parts.join(" "));
        if first.is_none() && !parts.is_empty() {
            first = Some((a.layer, a.index, a.op.clone()));
        }
    }
    eprintln!("first divergence {first:?}");
}

#[test]
#[ignore = "needs a CUDA GPU with about 30 GB free and the QUASAR NVFP4 checkpoint"]
fn a_verify_window_row_equals_the_single_row_decode_of_the_same_position() {
    let k: usize = std::env::var("SPECRT_WINDOW_K").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let pr = probe(k, None);
    let (v, h) = (pr.vocab, pr.hidden);
    let win_logits = &pr.window.logits[..v];
    let one_logits = &pr.single[0].logits[..v];
    let (a, b, gap) = top2(one_logits);
    let (wa, wb, wgap) = top2(win_logits);
    eprintln!("tokens {:?}", pr.tokens);
    eprintln!("single row top1 {a} top2 {b} gap {gap:.5}; window row 0 top1 {wa} top2 {wb} gap {wgap:.5}");
    eprintln!("logits max abs diff {:.6} (peak {:.3})", max_abs(win_logits, one_logits), peak(one_logits));
    let per = (k + 1) * h;
    for l in 0..pr.layers {
        let w = &pr.window.layers[l * per..l * per + h];
        let s = &pr.single[0].layers[l * h..(l + 1) * h];
        eprintln!("layer {l:2} row 0 max abs diff {:.6} peak {:.3}", max_abs(w, s), peak(s));
    }
    for j in 0..=k {
        let w = &pr.window.logits[j * v..(j + 1) * v];
        let s = &pr.single[j].logits[..v];
        eprintln!("row {j} logits max abs diff {:.6} top1 same {}", max_abs(w, s), top2(w).0 == top2(s).0);
        assert_eq!(w, s, "row {j} of the window differs from the single row decode");
    }
    assert_eq!(win_logits, one_logits, "row 0 of the window differs from the single row decode");
}
