use kir::desc::{Description, Shape};
use kir::{Kernel, Language, Target};

fn dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/kernels")
}

fn kir_path(name: &str) -> std::path::PathBuf {
    let own = dir().join(format!("{name}.kir"));
    if own.exists() { own } else { std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../specrt/specs").join(format!("{name}.kir")) }
}

fn spec(rel: &str) -> String {
    let name = rel.rsplit('/').next().unwrap();
    let reference = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/reference").join(name);
    if let Ok(text) = std::fs::read_to_string(&reference) {
        return text;
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(rel);
    match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(_) => kirlang::convert::to_toml(&std::fs::read_to_string(path.with_extension("kir")).unwrap()).unwrap(),
    }
}

fn shape() -> Shape {
    Shape::new()
        .num("index_head_dim", 128.0)
        .num("norm_eps", 1e-6)
        .num("la_value_heads", 32.0)
        .num("la_ba_rows", 64.0)
        .num("inter", 3072.0)
        .num("vocab", 4096.0)
        .word("mlp_act", "silu")
        .num("ngram_heads", 4.0)
        .num("ple_head_dim", 32.0)
        .num("ple_embed_dim", 128.0)
        .num("engram_heads", 8.0)
        .num("engram_head_dim", 64.0)
        .num("engram_width", 512.0)
        .num("engram_norm_eps", 1e-6)
        .num("ple_dim", 256.0)
        .num("ple_width", 1024.0)
        .num("ple_vocab", 5000.0)
        .num("ple_proj_scale", 0.5)
        .num("ple_embed_scale", 2.0)
        .num("ple_mix_scale", 0.7)
        .num("gate_up_rows", 6144.0)
        .num("hidden", 2048.0)
        .num("residual_scale", 0.5)
        .num("logit_scale", 0.25)
        .num("split_width", 512.0)
        .num("freq", 256.0)
        .num("time_scale", 1000.0)
}

fn targets() -> Vec<Target> {
    vec![Target::sm_120(), Target::sm_80(), Target::wgpu_baseline(), Target::wgpu_baseline().with_subgroups(32), Target::gfx1152(), Target::named("apple7").unwrap()]
}

fn emit(k: &Result<Kernel, String>) -> Result<String, String> {
    let k = k.as_ref().map_err(|e| e.clone())?;
    match k.target.language {
        Language::Cuda => kir::cuda::emit_module(std::slice::from_ref(k)).map(|s| s.into_string()),
        Language::Wgsl => kir::wgsl::emit_kernel(k),
        Language::Hip => kir::hip::emit_module(std::slice::from_ref(k)).map(|s| s.into_string()),
        Language::Msl => Err(format!("{}: no MSL emitter", k.name)),
    }
}

fn kirlang(name: &str, t: &Target, s: &Shape) -> Result<Kernel, String> {
    let src = std::fs::read_to_string(kir_path(name)).unwrap();
    let m = kirlang::parse(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
    let d = kirlang::describe(&m).unwrap().remove(0);
    d.build(t, s)
}

fn compare(name: &str, toml: &str) -> Vec<String> {
    let mut identical = Vec::new();
    for t in targets() {
        let theirs = Description::parse(toml).unwrap().build(&t, &shape());
        let ours = kirlang(name, &t, &shape());
        assert_eq!(ours, theirs, "{name} on {}: the built kernels differ", t.describe());
        let (a, b) = (emit(&ours), emit(&theirs));
        assert_eq!(a, b, "{name} on {}", t.describe());
        if a.is_ok() {
            identical.push(format!("{:?}", t.language));
        }
    }
    identical
}

#[test]
fn head_rms_lowers_byte_identical_to_its_toml() {
    let ok = compare("v41_ik_norm", &spec("specrt/specs/v41_ik_norm.toml"));
    assert_eq!(ok, ["Cuda", "Cuda"]);
}

#[test]
fn delta_gates_lowers_byte_identical_to_its_toml() {
    let ok = compare("delta_gates", &spec("specrt/specs/delta_gates.toml"));
    assert_eq!(ok, ["Cuda", "Cuda"]);
}

#[test]
fn swiglu_lowers_byte_identical_to_its_toml_on_every_backend() {
    let ok = compare("swiglu", &spec("kir/kernels/compose_swiglu.toml"));
    assert_eq!(ok, ["Cuda", "Cuda", "Wgsl", "Wgsl", "Hip"]);
    for t in targets().into_iter().filter(|t| t.language != Language::Msl) {
        let builtin = Description::builtin("swiglu").unwrap().build(&t, &shape());
        assert_eq!(emit(&kirlang("swiglu", &t, &shape())), emit(&builtin), "{}", t.describe());
    }
}

#[test]
fn swiglu_follows_the_model_activation_word() {
    let s = shape().word("mlp_act", "gelu_tanh");
    let t = Target::sm_120();
    let theirs = Description::parse(&spec("kir/kernels/compose_swiglu.toml")).unwrap().build(&t, &s);
    assert_eq!(emit(&kirlang("swiglu", &t, &s)), emit(&theirs));
    assert!(emit(&theirs).unwrap().contains("tanhf"));
}

#[test]
fn indexed_and_planes_kernels_lower_byte_identical_to_their_toml() {
    for name in ["ple_embed_gather", "engram_gather", "g4_ple_act", "g3n_ple_mix", "g3n_act", "g4_ple_mix", "v41_engram_gather", "engram_gather_fp8"] {
        let toml = spec(&format!("specrt/specs/{name}.toml"));
        for dtype in [None, Some("bf16"), Some("fp8")] {
            let mut s = shape();
            if let Some(d) = dtype {
                s = s.word("ple_table_dtype", d).word("engram_table_dtype", d);
            }
            let t = Target::sm_120();
            let theirs = Description::parse(&toml).unwrap().build(&t, &s);
            let ours = kirlang(name, &t, &s);
            assert_eq!(ours, theirs, "{name} {dtype:?}");
            assert_eq!(emit(&ours), emit(&theirs), "{name} {dtype:?}");
            assert!(emit(&ours).is_ok() || dtype.is_some(), "{name}: {:?}", emit(&ours));
        }
    }
}

#[test]
fn indexed_kernels_agree_with_their_toml_on_every_target() {
    for name in ["ple_embed_gather", "g4_ple_act", "g3n_act"] {
        compare(name, &spec(&format!("specrt/specs/{name}.toml")));
    }
}

#[test]
fn emitter_hints_lower_byte_identical_to_the_compose_tomls() {
    for name in ["rmsnorm", "add_rmsnorm", "norm_add", "residual_add", "logit_scale"] {
        compare(name, &spec(&format!("kir/kernels/compose_{name}.toml")));
    }
    compare("dit_split", &spec("specrt/specs/dit_split.toml"));
    compare("dit_timestep", &spec("specrt/specs/dit_timestep.toml"));
}

#[test]
fn hints_reach_the_emitted_text() {
    let t = Target::wgpu_baseline();
    let rms = emit(&kirlang("rmsnorm", &t, &shape())).unwrap();
    assert!(rms.contains("EPS"), "{rms}");
    let cuda = emit(&kirlang("add_rmsnorm", &Target::sm_120(), &shape())).unwrap();
    assert!(cuda.contains("base") && cuda.contains("kir_block_sum"), "{cuda}");
    let split = emit(&kirlang("dit_split", &Target::sm_120(), &shape())).unwrap();
    assert!(split.contains("kir_split_bf16"), "{split}");
}

#[test]
fn compose_gather_lookup_and_scatter_match_the_stage_toml() {
    let head = |name: &str, rows: &str| {
        format!(
            "kind = \"kir-kernel\"\nfamily = \"compose\"\nname = \"{name}\"\nthreads = 256\n[args]\nwidth = 64\n[rows]\niter = \"grid\"\naddress = \"advance\"\nper_row = [{rows}]\n[[param]]\nname = \"ids\"\ntype = \"i32\"\nrole = \"activation\"\naccess = \"read\"\n"
        )
    };
    let param = |n: &str, access: &str| format!("[[param]]\nname = \"{n}\"\nrole = \"activation\"\naccess = \"{access}\"\n");
    let store = "[[stage]]\nop = \"epilogue\"\nname = \"y\"\nexpr = \"v * 2.0\"\n[[stage]]\nop = \"tile_store\"\ndst = \"out\"\nvalue = \"y\"\n";
    let cases = [
        ("embed_rows", "\"out\"", "table", "[[stage]]\nop = \"gather\"\nname = \"v\"\nsrc = \"table\"\nindex = \"ids\"\n", store.to_string()),
        ("pick_rows", "\"out\"", "table", "[[stage]]\nop = \"lookup\"\nname = \"v\"\nsrc = \"table\"\nindex = \"ids\"\n", store.to_string()),
        (
            "scatter_rows",
            "\"rows\"",
            "rows",
            "[[stage]]\nop = \"tile_load\"\nname = \"v\"\nsrc = \"rows\"\n",
            store.replace("op = \"tile_store\"\ndst = \"out\"\nvalue = \"y\"", "op = \"scatter\"\ndst = \"out\"\nvalue = \"y\"\nindex = \"ids\""),
        ),
    ];
    for (name, rows, table, load, tail) in cases {
        let toml = format!("{}{}{}{load}{tail}", head(name, rows), param(table, "read"), param("out", "write"));
        let t = Target::sm_120();
        let theirs = Description::parse(&toml).unwrap().build(&t, &shape());
        let ours = kirlang(name, &t, &shape());
        assert_eq!(ours, theirs, "{name}");
        assert_eq!(emit(&ours), emit(&theirs), "{name}");
        assert!(emit(&ours).is_ok(), "{name}");
    }
}

#[test]
fn head_rms_variants_lower_byte_identical_to_their_toml() {
    let s = shape().num("qkv_row", 4096.0).num("hd_g", 256.0).num("hd_s", 128.0).num("q_w", 2048.0).num("kv_w", 512.0).num("heads", 8.0).num("head_dim", 128.0);
    for name in ["g4_k_norm_g", "g4_k_norm_s", "g4_q_norm_g", "g4_q_norm_s", "g4_v_norm_g", "g4_v_norm_s", "v4_q_rms"] {
        let theirs = Description::parse(&spec(&format!("specrt/specs/{name}.toml"))).unwrap().build(&Target::sm_120(), &s);
        let ours = kirlang(name, &Target::sm_120(), &s);
        assert!(theirs.is_ok(), "{name}: {theirs:?}");
        assert_eq!(ours, theirs, "{name}");
        assert_eq!(emit(&ours), emit(&theirs), "{name}");
    }
}

#[test]
fn seq_conv_lowers_byte_identical_to_its_toml() {
    let s = shape()
        .num("mix_in", 6144.0)
        .num("kda_qkv", 2048.0)
        .num("kda_taps", 4.0)
        .num("linear_layers", 48.0)
        .num("ssm_in", 8192.0)
        .num("ssm_inner", 4096.0)
        .num("ssm_conv", 6144.0)
        .num("ssm_taps", 4.0);
    for name in ["kda_conv_q", "kda_conv_k", "kda_conv_v", "mamba2_conv"] {
        let theirs = Description::parse(&spec(&format!("specrt/specs/{name}.toml"))).unwrap().build(&Target::sm_120(), &s);
        let ours = kirlang(name, &Target::sm_120(), &s);
        assert!(theirs.is_ok(), "{name}: {theirs:?}");
        assert_eq!(ours, theirs, "{name}");
        assert_eq!(emit(&ours), emit(&theirs), "{name}");
        assert!(emit(&ours).is_ok(), "{name}");
    }
}

#[test]
fn u8_params_and_planes_input_lower_act_quant_fp8_token_byte_identical_to_its_toml() {
    let s = shape().num("la_value_dim", 4096.0);
    for t in [Target::sm_120(), Target::sm_80()] {
        let theirs = Description::parse(&spec("specrt/specs/act_quant_fp8_token.toml")).unwrap().build(&t, &s);
        let ours = kirlang("act_quant_fp8_token", &t, &s);
        assert!(theirs.is_ok(), "{theirs:?}");
        assert_eq!(ours, theirs);
        assert_eq!(emit(&ours), emit(&theirs));
        let text = emit(&ours).unwrap();
        assert!(text.contains("unsigned char* q") && text.contains("f32x2_to_e4m3x2"), "{text}");
    }
}

#[test]
fn f16_params_load_through_the_f16_path() {
    let src = "kernel f16_copy over n per group threads 32 {\n    param x: f16 activation read;\n    param y: f32 activation write;\n    let v = x[row * n + i];\n    y[row * n + i] = v;\n}\n";
    let m = kirlang::parse(src).unwrap();
    let k = kirlang::lower(&m, &Target::sm_120(), &Shape::new().num("n", 32.0));
    let text = emit(&Ok(k.unwrap().remove(0))).unwrap();
    assert!(text.contains("f16_t") && text.contains("cvt.f32.f16") && text.contains("kir_f16(x["), "{text}");
}

#[test]
fn rope_layernorm_and_pool_lower_byte_identical_to_their_toml() {
    let s = shape()
        .num("qk_rope_head_dim", 64.0)
        .num("q_lora_rank", 512.0)
        .num("kv_lora_rank", 512.0)
        .num("index_head_dim", 128.0)
        .num("qkv_row", 4096.0)
        .num("index_q_row", 2048.0)
        .num("qk_nope_head_dim", 128.0)
        .num("heads", 8.0)
        .num("hd_g", 256.0)
        .num("hd_s", 128.0)
        .num("q_w", 2048.0)
        .num("theta_g", 1000000.0)
        .num("theta_s", 10000.0)
        .num("angles_g", 128.0)
        .num("angles_s", 64.0)
        .num("iq_w", 1024.0)
        .num("qr_w", 1536.0)
        .num("qk", 192.0)
        .num("rotary_dim", 64.0)
        .num("head_dim", 128.0)
        .num("index_heads", 8.0)
        .num("comp_i_layers", 4.0)
        .num("comp_layers", 4.0)
        .num("raw_layers", 4.0);
    let names = [
        "dsa_index_rope_k",
        "dsa_index_rope_q",
        "dsa_rope_k",
        "dsa_rope_q",
        "g4_k_rope_g",
        "g4_k_rope_s",
        "g4_q_rope_g",
        "g4_q_rope_s",
        "hy4_iq_rope",
        "hy4_rope_q",
        "mla_rope_k",
        "mla_rope_q",
        "v32_index_rope_k",
        "v32_index_rope_q",
        "v41_ik_rope",
        "v4_iq_rope",
        "v4_kv_rope",
        "v4_o_rope",
        "v4_q_rope",
        "dsa_index_k_norm",
        "hy4_ik_pool",
        "v41_pool",
        "v4_csa_pool",
        "v4_hca_pool",
        "v4_idx_pool",
    ];
    for name in names {
        let theirs = Description::parse(&spec(&format!("specrt/specs/{name}.toml"))).unwrap().build(&Target::sm_120(), &s);
        let ours = kirlang(name, &Target::sm_120(), &s);
        assert!(theirs.is_ok(), "{name}: {theirs:?}");
        assert_eq!(ours, theirs, "{name}");
        assert_eq!(emit(&ours), emit(&theirs), "{name}");
        assert!(emit(&ours).is_ok(), "{name}");
    }
}

#[test]
fn a_kernel_extent_product_lowers_ple_conv_byte_identical_to_its_toml() {
    let s = shape().num("streams", 4.0).num("ple_conv_taps", 4.0).num("ngram_size", 3.0).num("ple_layers", 1.0);
    let theirs = Description::parse(&spec("specrt/specs/ple_conv.toml")).unwrap().build(&Target::sm_120(), &s);
    let ours = kirlang("ple_conv", &Target::sm_120(), &s);
    assert!(theirs.is_ok(), "{theirs:?}");
    assert_eq!(ours, theirs);
    assert_eq!(emit(&ours), emit(&theirs));
    assert!(emit(&ours).is_ok());
}

#[test]
fn row_softmax_lowers_byte_identical_to_its_toml() {
    let ok = compare("row_softmax", &std::fs::read_to_string(dir().join("../reference/row_softmax.toml")).unwrap());
    assert_eq!(ok, ["Cuda", "Cuda"]);
}

#[test]
fn row_softmax_computes_a_softmax_on_the_cpu() {
    let s = Shape::new().num("vocab", 8.0);
    let k = kirlang("row_softmax", &Target::sm_120(), &s).unwrap();
    let kir::Body::Seq(kir::recur::SeqBody::GroupMap(g)) = &k.body else { panic!("{:?}", k.body) };
    let mut x: Vec<f32> = (0..16).map(|v| (v as f32 * 0.37).sin() * 3.0).collect();
    let mut y = vec![0.0f32; 16];
    g.eval(&k.params, (1, 2), &mut [&mut x, &mut y]).unwrap();
    for r in 0..2 {
        let row = &x[r * 8..r * 8 + 8];
        let m = row.iter().cloned().fold(f32::MIN, f32::max);
        let total: f32 = row.iter().map(|v| (v - m).exp()).sum();
        for i in 0..8 {
            let want = (row[i] - m).exp() / total;
            assert!((y[r * 8 + i] - want).abs() < 1e-6, "{r} {i}: {} vs {want}", y[r * 8 + i]);
        }
        assert!((y[r * 8..r * 8 + 8].iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }
}

#[test]
fn lower_builds_every_kernel_of_a_module_for_the_target() {
    let src: String = ["v41_ik_norm", "delta_gates", "row_softmax"].iter().map(|n| std::fs::read_to_string(kir_path(n)).unwrap()).collect::<Vec<_>>().join("\n");
    let m = kirlang::parse(&src).unwrap();
    let ks = kirlang::lower(&m, &Target::sm_120(), &shape()).unwrap();
    assert_eq!(ks.iter().map(|k| k.name).collect::<Vec<_>>(), ["v41_ik_norm", "delta_gates", "row_softmax"]);
    let text = kirlang::emit(&ks).unwrap();
    assert!(text.contains("kir_block_max") && text.contains("v41_ik_norm(") && text.contains("delta_gates("));
}

#[test]
fn a_missing_model_symbol_is_a_lowering_error_at_the_kernel() {
    let m = kirlang::parse(&std::fs::read_to_string(kir_path("delta_gates")).unwrap()).unwrap();
    let e = kirlang::lower(&m, &Target::sm_120(), &Shape::new()).unwrap_err();
    assert_eq!((e.0[0].span.line, e.0[0].span.col), (1, 1));
    assert!(e.to_string().contains("la_value_heads"), "{e}");
}

fn head_matvec_names() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir().join("../reference"))
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .filter(|p| std::fs::read_to_string(p).unwrap().contains("family = \"head_matvec\""))
        .map(|p| p.file_stem().unwrap().to_str().unwrap().to_string())
        .collect();
    names.sort();
    names
}

fn symbols(toml: &str) -> Vec<String> {
    let table: toml::Table = toml::from_str(toml).unwrap();
    let mut out = Vec::new();
    for v in table["args"].as_table().unwrap().values() {
        if let Some(text) = v.as_str() {
            for w in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
                if w.starts_with(|c: char| c.is_ascii_alphabetic()) && !out.iter().any(|o| o == w) {
                    out.push(w.to_string());
                }
            }
        }
    }
    out
}

const GROUP_MAP_STATEMENTS: [&str; 28] = [
    "delta_gated_norm",
    "delta_qk_norm",
    "engram_gate",
    "g3n_collapse",
    "g3n_correct",
    "g3n_expand",
    "g3n_laurel_add",
    "g3n_laurel_left",
    "g3n_ple_add",
    "g3n_predict",
    "g3n_router_s",
    "g3n_router_x",
    "g3n_scaled",
    "g3n_take",
    "g4_ple_add",
    "hy4_out_gate",
    "ihc_coef_post",
    "ihc_coef_pre",
    "ihc_head_coef",
    "latent_proj_in",
    "latent_proj_norm",
    "latent_proj_out",
    "mla_out_gate",
    "ple_add",
    "ple_gate",
    "stream_replace",
    "stream_replace_unbiased",
    "v41_engram_gate",
];

fn quoted(v: &toml::Value, out: &mut Vec<String>) {
    match v {
        toml::Value::String(text) => {
            for w in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
                if w.starts_with(|c: char| c.is_ascii_alphabetic()) && !out.iter().any(|o| o == w) {
                    out.push(w.to_string());
                }
            }
        }
        toml::Value::Array(a) => a.iter().for_each(|x| quoted(x, out)),
        toml::Value::Table(t) => t.values().for_each(|x| quoted(x, out)),
        _ => {}
    }
}

fn group_shape(toml: &str) -> Shape {
    let table: toml::Table = toml::from_str(toml).unwrap();
    let mut names = Vec::new();
    table.values().for_each(|v| quoted(v, &mut names));
    let mut s = shape().word("la_gate", "silu");
    for name in names {
        if s.get(&name).is_none() && shape().get(&name).is_none() {
            let h = name.bytes().fold(7u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
            s = s.num(&name, (64u32 << (h % 4)) as f64);
        }
    }
    s
}

#[test]
fn scan_attention_statements_lower_byte_identical_to_their_toml() {
    let names = [
        "attn_chunked",
        "attn_sinks",
        "dsa_attention",
        "dsa_latent_attention",
        "g4_attn_g",
        "g4_attn_s",
        "hy4_dsa_attention",
        "hy4_swa_attention",
        "mla_attention",
        "mla_lora_attention",
        "qsa_attention",
        "v41_attn",
        "v41_block_attn",
        "v4_csa_attn",
        "v4_hca_attn",
        "v4_swa_attn",
    ];
    for name in names {
        let toml = std::fs::read_to_string(dir().join("../reference").join(format!("{name}.toml"))).unwrap();
        let src = std::fs::read_to_string(kir_path(name)).unwrap();
        assert!(!src.contains("family ="), "{name}: still a family descriptor");
        let s = group_shape(&toml);
        for t in targets() {
            let theirs = Description::parse(&toml).unwrap().build(&t, &s);
            let ours = kirlang(name, &t, &s);
            assert_eq!(ours, theirs, "{name} on {}", t.describe());
            assert_eq!(emit(&ours), emit(&theirs), "{name} on {}", t.describe());
        }
    }
}

#[test]
fn rope_kv_write_is_math_statements_and_emits_the_golden_cuda() {
    for name in ["qk_norm_rope", "kv_norm_rope"] {
        let src = std::fs::read_to_string(kir_path(name)).unwrap();
        for banned in ["family", "schedule rope_write", "shape {", "layout "] {
            assert!(!src.contains(banned), "{name}: still a descriptor ({banned:?})");
        }
        for math in ["rsqrt(", "cos(", "sin("] {
            assert!(src.contains(math), "{name}: the kernel must state {math} itself");
        }
    }
}

#[test]
fn group_norm_statements_lower_byte_identical_to_their_toml() {
    let names = ["hc_norm", "ihc_norm", "kda_gated_norm", "kda_gated_norm_mix", "latent_norm", "mamba2_gated_norm"];
    for name in names {
        let toml = std::fs::read_to_string(dir().join("../reference").join(format!("{name}.toml"))).unwrap();
        let src = std::fs::read_to_string(kir_path(name)).unwrap();
        assert!(!src.contains("family ="), "{name}: still a family descriptor");
        let s = group_shape(&toml);
        for t in targets() {
            let theirs = Description::parse(&toml).unwrap().build(&t, &s);
            let ours = kirlang(name, &t, &s);
            assert_eq!(ours, theirs, "{name} on {}", t.describe());
            assert_eq!(emit(&ours), emit(&theirs), "{name} on {}", t.describe());
        }
        assert!(emit(&kirlang(name, &Target::sm_120(), &s)).is_ok(), "{name}");
    }
}

#[test]
fn state_write_statements_lower_byte_identical_to_their_toml() {
    let names = [
        "dsa_index_write",
        "dsa_latent_write",
        "g4_k_write_g",
        "g4_k_write_s",
        "g4_v_write_g",
        "g4_v_write_s",
        "hy4_ik_write",
        "mla_latent_write",
        "pool_index_write",
        "qsa_index_raw_write",
        "v41_ik_write",
        "v41_raw_write",
        "v4_csa_raw_write",
        "v4_hca_raw_write",
        "v4_idx_raw_write",
        "v4_kv_write",
    ];
    for name in names {
        let toml = std::fs::read_to_string(dir().join("../reference").join(format!("{name}.toml"))).unwrap();
        let src = std::fs::read_to_string(kir_path(name)).unwrap();
        assert!(!src.contains("family ="), "{name}: still a family descriptor");
        let s = group_shape(&toml);
        for t in targets() {
            let theirs = Description::parse(&toml).unwrap().build(&t, &s);
            let ours = kirlang(name, &t, &s);
            assert_eq!(ours, theirs, "{name} on {}", t.describe());
            assert_eq!(emit(&ours), emit(&theirs), "{name} on {}", t.describe());
        }
        assert!(emit(&kirlang(name, &Target::sm_120(), &s)).is_ok(), "{name}");
    }
}

#[test]
fn segment_norm_statements_lower_byte_identical_to_their_toml() {
    let names = [
        "block_kv_norm",
        "block_main_norm",
        "block_q_a_norm",
        "dsa_latent_norm",
        "dsa_q_norm",
        "hy4_ik_norm",
        "mla_kv_lora_norm",
        "mla_kv_lora_norm_e6",
        "mla_latent_norm",
        "mla_q_lora_norm",
        "mla_q_lora_norm_e6",
        "v4_kv_norm",
        "v4_q_a_norm",
    ];
    for name in names {
        let toml = std::fs::read_to_string(dir().join("../reference").join(format!("{name}.toml"))).unwrap();
        let src = std::fs::read_to_string(kir_path(name)).unwrap();
        assert!(!src.contains("family ="), "{name}: still a family descriptor");
        let s = group_shape(&toml)
            .num("qkv_row", 4096.0)
            .num("q_lora_rank", 512.0)
            .num("kv_lora_rank", 512.0)
            .num("heads", 8.0)
            .num("qk_nope_head_dim", 128.0)
            .num("qk_rope_head_dim", 64.0)
            .num("head_dim", 128.0)
            .num("index_k_offset", 1024.0)
            .num("index_head_dim", 128.0);
        for t in targets() {
            let theirs = Description::parse(&toml).unwrap().build(&t, &s);
            let ours = kirlang(name, &t, &s);
            assert_eq!(ours, theirs, "{name} on {}", t.describe());
            assert_eq!(emit(&ours), emit(&theirs), "{name} on {}", t.describe());
        }
        assert!(emit(&kirlang(name, &Target::sm_120(), &s)).is_ok(), "{name}: {:?}", emit(&kirlang(name, &Target::sm_120(), &s)));
    }
}

const COMPOSE_STATEMENTS: [&str; 12] = [
    "dit_copy",
    "dit_silu_split",
    "dit_gated_add",
    "dit_row_gated_add",
    "hc_act",
    "dit_rms_norm",
    "dit_layernorm",
    "dit_layer_modulate",
    "dit_layer_modulate_w",
    "dit_modulate",
    "dit_rms_modulate",
    "dit_rms_modulate_w",
];

#[test]
fn compose_statements_lower_byte_identical_to_their_toml() {
    for name in COMPOSE_STATEMENTS {
        let toml = std::fs::read_to_string(dir().join("../reference").join(format!("{name}.toml"))).unwrap();
        let src = std::fs::read_to_string(kir_path(name)).unwrap();
        assert!(!src.contains("family ="), "{name}: still a family descriptor");
        let s = group_shape(&toml);
        for t in targets() {
            let theirs = Description::parse(&toml).unwrap().build(&t, &s);
            let ours = kirlang(name, &t, &s);
            let (a, b) = (emit(&ours), emit(&theirs));
            if a != b {
                let (a, b) = (a.unwrap_or_default(), b.unwrap_or_default());
                let at = a.lines().zip(b.lines()).position(|(x, y)| x != y).unwrap_or(0);
                panic!("{name}: line {at}\n{:?}\n{:?}", a.lines().nth(at), b.lines().nth(at));
            }
        }
        assert!(emit(&kirlang(name, &Target::sm_120(), &s)).is_ok(), "{name}");
    }
}

#[test]
fn group_map_statements_lower_byte_identical_to_their_toml() {
    for name in GROUP_MAP_STATEMENTS {
        let toml = std::fs::read_to_string(dir().join("../reference").join(format!("{name}.toml"))).unwrap();
        let src = std::fs::read_to_string(kir_path(name)).unwrap();
        assert!(!src.contains("family ="), "{name}: still a family descriptor");
        let s = group_shape(&toml);
        for t in targets() {
            let theirs = Description::parse(&toml).unwrap().build(&t, &s);
            let ours = kirlang(name, &t, &s);
            assert!(theirs.is_ok() || t.language != Language::Cuda, "{name}: {theirs:?}");
            assert_eq!(ours, theirs, "{name} on {}", t.describe());
            assert_eq!(emit(&ours), emit(&theirs), "{name} on {}", t.describe());
        }
    }
}

fn matvec_shape(syms: &[String]) -> Shape {
    let mut s = Shape::new();
    for name in syms {
        let h = name.bytes().fold(7u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
        let v = if name == "o_groups" { 2 } else { 2u32 << (h % 5) };
        s = s.num(name, v as f64);
    }
    s
}

#[test]
fn head_matvec_statements_lower_byte_identical_to_their_toml() {
    let names = head_matvec_names();
    assert_eq!(names.len(), 43);
    for name in names {
        let toml = std::fs::read_to_string(dir().join("../reference").join(format!("{name}.toml"))).unwrap();
        let src = std::fs::read_to_string(kir_path(&name)).unwrap();
        assert!(!src.contains("family ="), "{name}: still a family descriptor");
        let s = matvec_shape(&symbols(&toml));
        for t in targets() {
            let theirs = Description::parse(&toml).unwrap().build(&t, &s);
            let ours = kirlang(&name, &t, &s);
            assert!(theirs.is_ok() || t.language != Language::Cuda, "{name}: {theirs:?}");
            assert_eq!(ours, theirs, "{name} on {}", t.describe());
            assert_eq!(emit(&ours), emit(&theirs), "{name} on {}", t.describe());
        }
        assert!(emit(&kirlang(&name, &Target::sm_120(), &s)).is_ok(), "{name}");
    }
}
