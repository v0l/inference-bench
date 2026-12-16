use kir::Target;
use kir::desc::{Description, Shape};

fn build(text: &str, shape: &Shape) -> Result<String, String> {
    let k = Description::parse(text)?.build(&Target::sm_120(), shape)?;
    Ok(kir::cuda::emit_module(std::slice::from_ref(&k)).map_err(|e| e.to_string())?.to_string())
}

const HEAD: &str = r#"
kind = "kir-kernel"
family = "group_map"
name = "probe"
threads = 32

[args]
width = 8
"#;

fn param(name: &str, ty: &str, role: &str, access: &str) -> String {
    format!("\n[[param]]\nname = \"{name}\"\ntype = \"{ty}\"\nrole = \"{role}\"\naccess = \"{access}\"\n")
}

#[test]
fn a_stepped_load_reads_one_stream_column_at_a_time() {
    let text = format!(
        "{HEAD}{}{}\n[[stage]]\nop = \"load\"\nname = \"v\"\nsrc = \"x\"\nrow = 32\nhead = 1\nstep = 4\n\n[[stage]]\nop = \"store\"\ndst = \"y\"\nvalue = \"v\"\nrow = 8\n",
        param("x", "f32", "activation", "read"),
        param("y", "f32", "activation", "write")
    );
    let src = build(&text, &Shape::new()).unwrap();
    assert!(src.contains("x[(size_t)row * 32 + (size_t)grp * 1 + (size_t)i * 4]"), "{src}");
}

#[test]
fn a_pick_reads_one_scalar_per_row_and_group() {
    let text = format!(
        "{HEAD}{}{}\n[[stage]]\nop = \"pick\"\nname = \"c\"\nsrc = \"x\"\nrow = 16\nhead = 4\noffset = 1\n\n[[stage]]\nop = \"store\"\ndst = \"y\"\nvalue = \"c * 2.0\"\nrow = 8\n",
        param("x", "f32", "activation", "read"),
        param("y", "f32", "activation", "write")
    );
    let src = build(&text, &Shape::new()).unwrap();
    assert!(src.contains("const float c = x[(size_t)row * 16 + (size_t)grp * 4 + 1];"), "{src}");
    assert!(src.contains("y[(size_t)row * 8 + i] = c * 2.0f;"), "{src}");
}

#[test]
fn a_limited_gather_reads_row_zero_for_ids_past_the_table() {
    let text = format!(
        "{HEAD}{}{}{}\n[[stage]]\nop = \"gather_row\"\nname = \"t\"\nsrc = \"table\"\nindex = \"idx\"\nrow = 8\nlimit = \"cap\"\n\n[[stage]]\nop = \"store\"\ndst = \"y\"\nvalue = \"t\"\nrow = 8\n",
        param("idx", "i32", "activation", "read"),
        param("table", "f32", "weight", "read"),
        param("y", "f32", "activation", "write")
    );
    let src = build(&text, &Shape::new().num("cap", 100.0)).unwrap();
    assert!(src.contains("(idx[row] < 100 ? idx[row] : 0)"), "{src}");
    let bad = text.replace("op = \"gather_row\"", "op = \"load\"").replace("index = \"idx\"\n", "");
    assert!(build(&bad, &Shape::new().num("cap", 100.0)).is_err(), "a limit on a plain load is refused");
}

#[test]
fn a_stepped_load_feeds_the_planes_stage() {
    let text = format!(
        "{HEAD}{}{}{}\n[[stage]]\nop = \"load\"\nname = \"v\"\nsrc = \"x\"\nrow = 16\nstep = 2\n\n[[stage]]\nop = \"planes\"\nvalue = \"v + 1.0\"\nrow = 8\n",
        param("x", "f32", "activation", "read"),
        param("out_hi", "bf16", "activation", "write"),
        param("out_lo", "bf16", "activation", "write")
    );
    let src = build(&text, &Shape::new()).unwrap();
    assert!(src.contains("const float v = live ? x[(size_t)row * 16 + (size_t)i * 2] : 0.0f;"), "{src}");
    assert!(src.contains("split_hi_lo(v + 1.0f, hi, lo);"), "{src}");
    assert!(src.contains("out_hi[(size_t)row * 8 + i] = (bf16_t)hi;"), "{src}");
    let looped = build(&text.replace("threads = 32", "threads = 4"), &Shape::new()).unwrap();
    assert!(looped.contains("split_hi_lo(x[(size_t)row * 16 + (size_t)i * 2] + 1.0f, hi, lo);"), "{looped}");
}

#[test]
fn a_block_as_wide_as_the_group_loads_each_element_once_into_a_register() {
    let text = format!(
        "{HEAD}{}{}\n[[stage]]\nop = \"load\"\nname = \"v\"\nsrc = \"x\"\nrow = 8\n\n[[stage]]\nop = \"sum\"\nname = \"ss\"\nexpr = \"v * v\"\n\n[[stage]]\nop = \"store\"\ndst = \"y\"\nvalue = \"v * rsqrt(ss)\"\nrow = 8\n",
        param("x", "f32", "activation", "read"),
        param("y", "f32", "activation", "write")
    );
    let src = build(&text, &Shape::new()).unwrap();
    assert_eq!(src.matches("x[(size_t)").count(), 1, "{src}");
    assert!(src.contains("const float ss = kir_block_sum(live ? v * v : 0.0f, scratch);"), "{src}");
    assert!(src.contains("if (live) y[(size_t)row * 8 + i] = v * rsqrtf(ss);"), "{src}");
    let body = src.split("probe(").nth(1).unwrap();
    assert!(!body.contains("for (int i"), "{src}");
}

#[test]
fn two_planes_stages_of_neighbouring_columns_store_as_one_pair() {
    let text = format!(
        "{HEAD}{}{}{}\n[[stage]]\nop = \"load\"\nname = \"a\"\nsrc = \"x\"\nrow = 16\nstep = 2\n\n[[stage]]\nop = \"load\"\nname = \"b\"\nsrc = \"x\"\nrow = 16\noffset = 1\nstep = 2\n\n[[stage]]\nop = \"planes\"\nvalue = \"a\"\nrow = 16\nstep = 2\n\n[[stage]]\nop = \"planes\"\nvalue = \"b\"\nrow = 16\noffset = 1\nstep = 2\n",
        param("x", "f32", "activation", "read"),
        param("out_hi", "bf16", "activation", "write"),
        param("out_lo", "bf16", "activation", "write")
    );
    let src = build(&text, &Shape::new()).unwrap();
    assert!(src.contains("if (live) split_store2(out_hi, out_lo, (size_t)row * 16 + (size_t)i * 2, a, b);"), "{src}");
    assert!(!src.contains("split_hi_lo"), "{src}");
}

#[test]
fn log1p_lowers_to_cuda_and_evaluates_on_the_host() {
    let e = kir::expr::Expr::parse("log1p(0.5)").unwrap();
    assert_eq!(e.lower(kir::layout::Dialect::Cuda, &[]).unwrap(), "log1pf(0.5f)");
    assert!(e.lower(kir::layout::Dialect::Wgsl, &[]).is_err());
    let v = kir::expr::Expr::parse("log1p(x)").unwrap().eval(&|n| (n == "x").then_some(1e-8)).unwrap();
    assert!((v - 1e-8).abs() < 1e-15, "{v}");
}

#[test]
fn a_put_stores_one_scalar_per_row_and_group() {
    let text = format!(
        "{HEAD}{}{}{}\n[[stage]]\nop = \"load\"\nname = \"v\"\nsrc = \"x\"\nrow = 8\n\n[[stage]]\nop = \"load\"\nname = \"wv\"\nsrc = \"w\"\nhead = 8\n\n[[stage]]\nop = \"sum\"\nname = \"d\"\nexpr = \"v * wv\"\n\n[[stage]]\nop = \"put\"\ndst = \"y\"\nvalue = \"tanh(d)\"\nrow = 4\nhead = 1\n",
        param("x", "f32", "activation", "read"),
        param("w", "f32", "weight", "read"),
        param("y", "f32", "activation", "write")
    );
    let src = build(&text, &Shape::new()).unwrap();
    assert!(src.contains("if (threadIdx.x == 0) y[(size_t)row * 4 + (size_t)grp * 1] = tanhf(d);"), "{src}");
    let elementwise = text.replace("tanh(d)", "tanh(v)");
    assert!(build(&elementwise, &Shape::new()).is_err(), "a put takes scalars, not elements");
}

#[test]
fn a_group_scaled_fp8_table_gathers_with_its_e8m0_scale_row() {
    let mut text = format!(
        "{HEAD}{}{}{}{}",
        param("idx", "i32", "activation", "read"),
        param("table", "f32", "weight", "read").replace("role = \"weight\"", "role = \"weight\"\nstored = \"t\""),
        param("table_scale", "f32", "weight", "read").replace("access = \"read\"", "access = \"read\"\nscale_of = \"table\""),
        param("emb", "f32", "activation", "write")
    );
    text.push_str("\n[[stage]]\nop = \"gather\"\nname = \"e\"\nsrc = \"table\"\nindex = \"idx\"\nrow = 1\nhead = 8\n\n[[stage]]\nop = \"store\"\ndst = \"emb\"\nvalue = \"e\"\nrow = 8\n");
    let shape = Shape::new().word("t_dtype", "fp8g").num("t_group", 4.0);
    let src = build(&text, &shape).unwrap_or_else(|e| panic!("{e}"));
    assert!(src.contains("kir_e4m3(table[") && src.contains("* kir_e8m0(table_scale[(") && src.contains(") / 4]"), "{src}");
    assert!(src.contains("const unsigned char* table_scale") && src.contains("float kir_e8m0"), "{src}");
    assert!(build(&text, &Shape::new().word("t_dtype", "fp8g")).unwrap_err().contains("t_group"));
}

#[test]
fn an_int4_table_with_fp16_group_scales_gathers_low_nibble_first() {
    let mut text = format!(
        "{HEAD}{}{}{}{}",
        param("idx", "i32", "activation", "read"),
        param("table", "f32", "weight", "read").replace("role = \"weight\"", "role = \"weight\"\nstored = \"t\""),
        param("table_scale", "f32", "weight", "read").replace("access = \"read\"", "access = \"read\"\nscale_of = \"table\""),
        param("emb", "f32", "activation", "write")
    );
    text.push_str("\n[[stage]]\nop = \"gather\"\nname = \"e\"\nsrc = \"table\"\nindex = \"idx\"\nrow = 1\nhead = 8\n\n[[stage]]\nop = \"store\"\ndst = \"emb\"\nvalue = \"e\"\nrow = 8\n");
    let shape = Shape::new().word("t_dtype", "int4s16").num("t_group", 32.0);
    let src = build(&text, &shape).unwrap_or_else(|e| panic!("{e}"));
    assert!(src.contains("((table[(size_t)idx[(size_t)row * 1 + grp] * 8 + 0 + i]) & 0xfu) - 8.0f"), "{src}");
    assert!(src.contains("kir_f16(table_scale["), "{src}");
    assert!(src.contains("const unsigned char* table_scale"), "{src}");
    assert!(build(&text, &Shape::new().word("t_dtype", "int4s16")).unwrap_err().contains("t_group"));
}

#[test]
fn probit_matches_the_normal_quantiles() {
    let p = |x: f64| kir::expr::Expr::parse(&format!("probit({x})")).unwrap().eval(&|_| None).unwrap();
    for (x, want) in [(0.5, 0.0), (0.95, 1.6448536269514722), (0.975, 1.959963984540054), (0.01, -2.3263478740408408), (0.999, 3.090232306167813)] {
        assert!((p(x) - want).abs() < 1e-8, "probit({x}) = {}, want {want}", p(x));
    }
    assert!(kir::expr::Expr::parse("probit(1.0)").unwrap().eval(&|_| None).is_none());
    let cut = kir::expr::Expr::parse("select(v > 0, probit(v), 0)").unwrap();
    assert_eq!(cut.eval(&|n| (n == "v").then_some(0.0)), Some(0.0), "select only evaluates the branch it takes");
}
