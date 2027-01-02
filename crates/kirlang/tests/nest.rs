fn kernel(axes: &str, body: &str) -> String {
    format!("fn twice(v) = v + max(v, 0);\n\nkernel k over {axes} per nest threads 256 {{\n    param x: f32 activation read;\n    param y: f32 activation write;\n    symbol n: i32;\n    {body}\n}}\n")
}

#[test]
fn a_nest_prints_back_to_itself() {
    for (axes, body) in
        [("t < dim(x, 0), c < n", "y[t, c] = twice(sum(i < 4: x[t, i])) + max(i < 4: x[t, i]);"), ("t < (dim(x, 0) + n - 1) / n", "let a = x[min(t * n, 3), 0];\n    y[t] = select(a > 0, a, -a);")]
    {
        let src = kernel(axes, body);
        let m = kirlang::parse(&src).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(m.to_string(), src);
    }
}

#[test]
fn a_function_expands_at_every_use_and_shares_its_reduction() {
    let m = kirlang::parse(&kernel("t < 4", "y[t] = twice(sum(i < 4: x[t, i]));")).unwrap();
    let text = kirlang::toml(&m).unwrap().remove(0);
    assert_eq!(text.matches("[[nest.fold]]").count(), 1, "{text}");
}

#[test]
fn a_bad_nest_names_the_line_and_column() {
    for (axes, body, want) in [
        ("t < 3, t < 4", "y[t] = 1;", "3:22: axis t is defined twice"),
        ("t < 3", "y[t] = sum(j < 2: sum(k < 2: x[j, k]));", "7:23: a sum or max over axes inside another one"),
        ("t < 3", "y[t] = z[t];", "7:12: z is not a read param"),
        ("t < 3", "y[t] = x[t] + x[t, 0];", "7:19: x is read with 2 indices here and 1 before"),
        ("t < m", "y[t] = 1;", "3:19: m is not an axis"),
        ("t < 3", "y[t] = y[t];", "7:12: y is the write param"),
        ("t < 3", "y[t] = twice(1, 2);", "7:12: twice takes 1 arguments, not 2"),
        ("t < 3", "y[t] = x[tanh(t)];", "7:14: tanh does not give an index"),
        ("t < 3", "y[t] = 1;\n    y[t] = 2;", "8:5: a nest stores once"),
        ("t < 3", "x[t] = 1;", "7:5: x is not the write param"),
    ] {
        let e = kirlang::parse(&kernel(axes, body)).unwrap_err().to_string();
        assert!(e.contains(want), "{axes} {body}: {e}");
    }
    let e = kirlang::parse(&kernel("t < 3", "y[t] = 1;").replace("per nest", "per row")).unwrap_err().to_string();
    assert!(e.contains("named axes need per nest"), "{e}");
}
