use proc_macro2::{Delimiter, TokenStream, TokenTree};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const COMPUTE_LINES: &[(&str, usize)] = &[
    ("kir/src/compose.rs", 108),
    ("kir/src/cuda/affine.rs", 75),
    ("kir/src/cuda/allreduce.rs", 96),
    ("kir/src/cuda/allreduce/prim.rs", 62),
    ("kir/src/cuda/attention/combine.rs", 58),
    ("kir/src/cuda/attention/common.rs", 49),
    ("kir/src/cuda/attention/decode.rs", 179),
    ("kir/src/cuda/attention/decode_common.rs", 29),
    ("kir/src/cuda/attention/flash_legacy.rs", 91),
    ("kir/src/cuda/attention/flash_mma.rs", 231),
    ("kir/src/cuda/attention/mma.rs", 13),
    ("kir/src/cuda/attention/prim.rs", 145),
    ("kir/src/cuda/attention/scan_tile.rs", 192),
    ("kir/src/cuda/attention/split.rs", 143),
    ("kir/src/cuda/bandwidth.rs", 13),
    ("kir/src/cuda/conv.rs", 596),
    ("kir/src/cuda/debug.rs", 5),
    ("kir/src/cuda/dequant.rs", 22),
    ("kir/src/cuda/duplex.rs", 62),
    ("kir/src/cuda/gemm.rs", 52),
    ("kir/src/cuda/gemm/core.rs", 191),
    ("kir/src/cuda/gemm/fp4.rs", 148),
    ("kir/src/cuda/gemm/fp4_act.rs", 372),
    ("kir/src/cuda/gemm/fp4_batch.rs", 85),
    ("kir/src/cuda/gemm/fp4_head.rs", 10),
    ("kir/src/cuda/gemm/fp8_act.rs", 84),
    ("kir/src/cuda/gemm/fp8_batch.rs", 91),
    ("kir/src/cuda/gemm/ggml_batch.rs", 61),
    ("kir/src/cuda/gemm/ggml_gemv.rs", 25),
    ("kir/src/cuda/gemm/prim.rs", 251),
    ("kir/src/cuda/gemm/swap.rs", 175),
    ("kir/src/cuda/ggml/dec.rs", 30),
    ("kir/src/cuda/ggml/decode.rs", 7),
    ("kir/src/cuda/ggml/dequant.rs", 125),
    ("kir/src/cuda/ggml/iq.rs", 102),
    ("kir/src/cuda/ggml/rowmath.rs", 81),
    ("kir/src/cuda/ggml/rows.rs", 25),
    ("kir/src/cuda/head.rs", 32),
    ("kir/src/cuda/linear.rs", 3),
    ("kir/src/cuda/linear/chunk_lib.rs", 68),
    ("kir/src/cuda/linear/chunk_prep.rs", 210),
    ("kir/src/cuda/linear/chunk_scan.rs", 44),
    ("kir/src/cuda/linear/common.rs", 11),
    ("kir/src/cuda/linear/conv.rs", 37),
    ("kir/src/cuda/linear/draft.rs", 116),
    ("kir/src/cuda/linear/draft_streams.rs", 42),
    ("kir/src/cuda/linear/prim.rs", 189),
    ("kir/src/cuda/linear/ssd.rs", 185),
    ("kir/src/cuda/linear/step.rs", 16),
    ("kir/src/cuda/linear/verify.rs", 151),
    ("kir/src/cuda/mel.rs", 58),
    ("kir/src/cuda/mod.rs", 84),
    ("kir/src/cuda/moe/gemv.rs", 144),
    ("kir/src/cuda/moe/mma.rs", 265),
    ("kir/src/cuda/moe/mma8.rs", 124),
    ("kir/src/cuda/moe/mma_bf16.rs", 122),
    ("kir/src/cuda/moe/prim.rs", 36),
    ("kir/src/cuda/moe/route.rs", 212),
    ("kir/src/cuda/nest.rs", 17),
    ("kir/src/cuda/ops.rs", 32),
    ("kir/src/cuda/paged.rs", 22),
    ("kir/src/cuda/prelude.cu", 494),
    ("kir/src/cuda/quant.rs", 77),
    ("kir/src/cuda/topk.rs", 16),
    ("kir/src/cuda/trellis.rs", 409),
    ("kir/src/cuda/vision.rs", 13),
    ("kir/src/cuda/vision/kernels.rs", 390),
    ("kir/src/cuda/vision/prim.rs", 231),
    ("kir/src/cuda/weight_quant.rs", 134),
    ("kir/src/gemv.rs", 121),
    ("kir/src/group.rs", 71),
    ("kir/src/hash.rs", 43),
    ("kir/src/hip.rs", 25),
    ("kir/src/linear.rs", 35),
    ("kir/src/msl.rs", 36),
    ("kir/src/msl_flash.rs", 123),
    ("kir/src/msl_gemm.rs", 158),
    ("kir/src/msl_gemv.rs", 161),
    ("kir/src/msl_ops.rs", 201),
    ("kir/src/prims.rs", 314),
    ("kir/src/recur.rs", 158),
    ("kir/src/rope.rs", 45),
    ("kir/src/rows.rs", 1135),
    ("kir/src/scan.rs", 325),
    ("kir/src/wgsl.rs", 1023),
    ("specrt/tests/fixtures/fp4_gemv_reference.cu", 62),
    ("specrt/tools/cuda/bw_q6k_head.cu", 77),
    ("specrt/tools/cuda/fp4_gemv_bench.cu", 269),
    ("specrt/tools/cuda/p2p658.cu", 114),
];

const RUST_FAMILIES: &[&str] = &[
    "add",
    "add_rmsnorm",
    "block_gather",
    "block_pool",
    "block_res",
    "confidence_head",
    "flash_mma",
    "flash_scalar",
    "gated_activation",
    "group_map",
    "group_norm",
    "group_pool",
    "group_sum",
    "group_topk",
    "group_update",
    "grouped_decode",
    "head",
    "head_matvec",
    "head_rms",
    "hyper_expand",
    "hyper_head",
    "hyper_mean",
    "hyper_post",
    "hyper_pre",
    "hyper_tap",
    "index_topk",
    "layernorm_segment",
    "markov_bias",
    "norm_add",
    "pointwise",
    "pool_topk",
    "recurrence",
    "ring_write",
    "rmsnorm",
    "rmsnorm_segment",
    "scan_attention",
    "seq_conv",
    "span_rope",
    "split_decode",
    "state_write",
    "token_hash",
];

const GENERAL_FAMILIES: [&str; 2] = ["compose", "nest"];

const MARKERS: [&str; 7] = ["threadIdx", "__shared__", "__syncthreads", "__device__", "@compute", "var<workgroup>", "kernel void"];

fn has_marker(text: &str) -> bool {
    MARKERS.iter().any(|m| text.contains(m)) || text.split(|c: char| !(c.is_alphanumeric() || c == '_')).any(|word| word == "asm")
}

fn literals(tokens: TokenStream, out: &mut Vec<String>) {
    let mut attribute = false;
    let mut test_only = false;
    for t in tokens {
        match t {
            TokenTree::Punct(p) if p.as_char() == '#' => attribute = true,
            TokenTree::Punct(p) if p.as_char() == '!' && attribute => {}
            TokenTree::Group(g) => {
                if attribute && g.delimiter() == Delimiter::Bracket {
                    test_only |= g.stream().to_string().replace(' ', "") == "cfg(test)";
                } else if test_only && g.delimiter() == Delimiter::Brace {
                    test_only = false;
                } else {
                    literals(g.stream(), out);
                }
                attribute = false;
            }
            TokenTree::Literal(l) => {
                attribute = false;
                if let Ok(s) = syn::parse_str::<syn::LitStr>(&l.to_string()) {
                    out.push(s.value());
                }
            }
            _ => attribute = false,
        }
    }
}

fn is_code_line(line: &str) -> bool {
    let line = line.trim();
    has_marker(line)
        || line.contains(';')
        || line.contains("{{")
        || line.contains("}}")
        || line.ends_with('{')
        || line == "}"
        || ["#define", "#include", "#if", "#endif", "#else", "#pragma"].iter().any(|d| line.starts_with(d))
}

fn emitted_lines(path: &str, text: &str) -> Option<usize> {
    if [".cu", ".cuh", ".wgsl", ".metal"].iter().any(|x| path.ends_with(x)) {
        return Some(text.lines().count());
    }
    if !(path.ends_with(".rs") && path.split('/').nth(1) == Some("src")) {
        return None;
    }
    let mut strings = Vec::new();
    literals(text.parse().unwrap_or_else(|e| panic!("{path}: {e}")), &mut strings);
    let bare_word = |s: &str| s.chars().all(|c| c.is_alphanumeric() || c == '_');
    let emits = strings.iter().any(|s| has_marker(s) && !bare_word(s)) || path.starts_with("kir/src/cuda/");
    let lines = strings.iter().flat_map(|s| s.lines()).filter(|l| is_code_line(l)).count();
    (emits && lines > 0).then_some(lines)
}

fn compute_lines(files: &[(String, String)]) -> BTreeMap<String, usize> {
    files.iter().filter_map(|(f, text)| emitted_lines(f, text).map(|n| (f.clone(), n))).collect()
}

fn line_offenders(found: &BTreeMap<String, usize>, pinned: &[(&str, usize)]) -> Vec<String> {
    let pinned: BTreeMap<&str, usize> = pinned.iter().copied().collect();
    let mut out = Vec::new();
    for (f, &n) in found {
        match pinned.get(f.as_str()) {
            None => out.push(format!("{f}: new compute text outside .kir ({n} lines), write it in a .kir file")),
            Some(&p) if n > p => out.push(format!("{f}: compute text grew from {p} to {n} lines, write the new code in a .kir file")),
            Some(&p) if n < p => out.push(format!("{f}: compute text shrank from {p} to {n} lines, write (\"{f}\", {n}) back")),
            Some(_) => {}
        }
    }
    out.extend(pinned.keys().filter(|f| !found.contains_key(**f)).map(|f| format!("{f}: has no compute text any more, delete its entry")));
    out
}

fn is_family(e: &syn::Expr) -> bool {
    match e {
        syn::Expr::Field(f) => matches!(&f.member, syn::Member::Named(n) if n == "family"),
        syn::Expr::MethodCall(m) => is_family(&m.receiver),
        syn::Expr::Reference(r) => is_family(&r.expr),
        _ => false,
    }
}

fn pattern_strings(p: &syn::Pat, out: &mut BTreeSet<String>) {
    match p {
        syn::Pat::Lit(l) => {
            if let syn::Lit::Str(s) = &l.lit {
                out.insert(s.value());
            }
        }
        syn::Pat::Or(o) => o.cases.iter().for_each(|p| pattern_strings(p, out)),
        _ => {}
    }
}

#[derive(Default)]
struct Families(BTreeSet<String>);

impl<'a> syn::visit::Visit<'a> for Families {
    fn visit_expr_match(&mut self, m: &'a syn::ExprMatch) {
        if is_family(&m.expr) {
            m.arms.iter().for_each(|a| pattern_strings(&a.pat, &mut self.0));
        }
        syn::visit::visit_expr_match(self, m);
    }

    fn visit_expr_binary(&mut self, b: &'a syn::ExprBinary) {
        if matches!(b.op, syn::BinOp::Eq(_) | syn::BinOp::Ne(_))
            && is_family(&b.left)
            && let syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Str(s), .. }) = &*b.right
        {
            self.0.insert(s.value());
        }
        syn::visit::visit_expr_binary(self, b);
    }

    fn visit_item_const(&mut self, c: &'a syn::ItemConst) {
        if c.ident.to_string().ends_with("_FAMILIES")
            && let syn::Expr::Array(a) = &*c.expr
        {
            for e in &a.elems {
                if let syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Str(s), .. }) = e {
                    self.0.insert(s.value());
                }
            }
        }
        syn::visit::visit_item_const(self, c);
    }
}

fn rust_families(desc: &str) -> BTreeSet<String> {
    let mut families = Families::default();
    syn::visit::Visit::visit_file(&mut families, &syn::parse_file(desc).unwrap());
    families.0.retain(|f| !GENERAL_FAMILIES.contains(&f.as_str()));
    families.0
}

fn family_offenders(found: &BTreeSet<String>, pinned: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = found.iter().filter(|f| !pinned.contains(&f.as_str())).map(|f| format!("family {f}: a new family with a Rust body, write it in a .kir file")).collect();
    out.extend(pinned.iter().filter(|f| !found.contains(**f)).map(|f| format!("family {f}: gone, delete its entry")));
    out
}

#[test]
fn compute_in_rust_only_shrinks() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let found = compute_lines(&super::codegen::crate_files(&crates));
    let mut offenders = line_offenders(&found, COMPUTE_LINES);
    let desc = std::fs::read_to_string(crates.join("kir/src/desc.rs")).unwrap();
    offenders.extend(family_offenders(&rust_families(&desc), RUST_FAMILIES));
    let table: String = found.iter().map(|(f, n)| format!("    (\"{f}\", {n}),\n")).collect();
    assert!(offenders.is_empty(), "{}\nfound now:\n{table}families now: {:?}", offenders.join("\n"), rust_families(&desc));
}

#[test]
fn the_compute_guard_catches_a_planted_kernel() {
    let file = |f: &str, t: &str| (f.to_string(), t.to_string());
    let planted = "const K: &str = \"void k() {\\n    int i = threadIdx.x;\\n}\";";
    let files = [
        file("core/src/planted.rs", planted),
        file("core/src/word.rs", "fn f() { asm_like(\"the plasma asmr\"); }"),
        file("core/src/names.rs", "const N: [&str; 2] = [\"threadIdx\", \"__syncthreads\"];"),
        file("core/src/tested.rs", "#[cfg(test)]\nmod tests { const K: &str = \"__shared__ float s[4];\"; }"),
        file("core/src/doc.rs", "/// __shared__ float s[32];\nfn f() {}"),
        file("core/src/inline.rs", "fn f() { format!(\"asm volatile(\\\"nop\\\");\"); }"),
        file("core/tests/t.rs", planted),
        file("core/src/k.metal", "kernel void k() {}\n"),
    ];
    let found = compute_lines(&files);
    assert_eq!(found.iter().map(|(f, n)| (f.as_str(), *n)).collect::<Vec<_>>(), [("core/src/inline.rs", 1), ("core/src/k.metal", 1), ("core/src/planted.rs", 3)]);
    let pinned = [("core/src/inline.rs", 1), ("core/src/k.metal", 1), ("core/src/planted.rs", 3)];
    assert!(line_offenders(&found, &pinned).is_empty());
    assert!(line_offenders(&found, &pinned[..2])[0].contains("new compute text"));
    let with = |n| [pinned[0], pinned[1], ("core/src/planted.rs", n)];
    assert!(line_offenders(&found, &with(2))[0].contains("grew from 2 to 3"));
    assert!(line_offenders(&found, &with(4))[0].contains("write (\"core/src/planted.rs\", 3) back"));
    assert!(line_offenders(&BTreeMap::new(), &pinned[..1])[0].contains("delete its entry"));

    let desc = "pub const ROW_FAMILIES: [&str; 1] = [\"rows\"];\nfn b(s: &S) { if s.family != \"compose\" && s.family == \"head\" {} match s.family.as_str() { \"nest\" | \"planted\" => {} _ => {} } match s.op { \"add\" => {} _ => {} } }";
    let families = rust_families(desc);
    assert_eq!(families.iter().map(String::as_str).collect::<Vec<_>>(), ["head", "planted", "rows"]);
    assert!(family_offenders(&families, &["head", "rows"])[0].contains("family planted"));
    assert!(family_offenders(&families, &["head", "planted", "rows", "old"])[0].contains("family old: gone"));
}
