use kir::nest::{Nest, Scope, Tensor};
use kir::{Body, Kernel, Target};
use std::collections::BTreeMap;

struct World {
    tensors: BTreeMap<&'static str, Tensor>,
}

impl Scope for World {
    fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    fn symbol(&self, name: &str) -> Option<f64> {
        [("taps", 5.0), ("heads", 2.0), ("gain", 0.75)].iter().find(|s| s.0 == name).map(|s| s.1)
    }
}

fn noise(dims: &[usize], seed: usize) -> Tensor {
    let n: usize = dims.iter().product();
    Tensor::new(dims, (0..n).map(|i| ((i * 37 + seed * 11) % 101) as f32 / 50.0 - 1.0).collect()).unwrap()
}

fn world() -> World {
    let ids = Tensor::new(&[3], vec![-1.0, 2.0, 6.0]).unwrap();
    World {
        tensors: BTreeMap::from([
            ("x", noise(&[70, 12], 1)),
            ("img", noise(&[20, 9, 4], 2)),
            ("w", noise(&[8, 12], 3)),
            ("kw", noise(&[6, 4, 3, 3], 4)),
            ("dw", noise(&[12, 1, 5], 5)),
            ("sq", noise(&[2, 70, 70], 6)),
            ("ids", ids),
            ("b", noise(&[8], 7)),
        ]),
    }
}

const NESTS: [(&str, &str, &str); 17] = [
    ("x w", "t < 9, o < 4", "y[t, o] = sqrt(abs(sum(i < 12: x[t * 2 + i, 3] * w[o, i]) * sum(i < 12: x[t * 2 + i, 3] * w[4 + o, i]))) + sum(i < 7: x[t * 2 + i, 3])"),
    ("x w b", "t < dim(x, 0), o < 8", "y[t, o] = sum(i < 12: x[t, i] * w[o, i]) + b[o]"),
    ("x w", "o < 8", "y[o] = tanh(sum(i < 12: w[o, i] * x[3, i]))"),
    ("img kw", "t < 18, f < (9 + 2 - 3) / 2 + 1, o < 6", "y[t, f, o] = sum(a < 3, c < 3, i < 4: img[t + a, f * 2 + c - 1, i] * kw[o, i, a, c])"),
    ("img kw", "t < 20, f < 9, c < 4", "y[t, f, c] = sum(a < 3, e < 3: img[t + a - 1, f + e - 1, c] * kw[0, c, a, e])"),
    ("x dw", "t < 70, c < 12", "y[t, c] = sum(u < taps: x[t + u - taps / 2, c] * dw[c, 0, u]) * (1 + dw[c, 0, t] + dw[c, 0, t + taps - 70])"),
    ("x", "h < heads, i < 70, j < 70", "y[h, i, j] = sum(d < 4: x[i, h * 4 + d] * x[j, 2 + h * 4 + d])"),
    ("x", "h < heads, i < 9, j < 9", "y[h, i, j] = sum(d < 2: x[i, d + h] * x[9 - 1 - i + j, d])"),
    ("sq x", "t < 70, h < heads, c < 6", "y[t, h * 6 + c] = sum(j < 70: sq[h, t, j] * x[j, h * 6 + c])"),
    ("x", "t < (70 + 4 - 1) / 4, c < 12", "y[t, c] = sum(k < 4: gain * x[min(t * 4 + k, 70 - 1), c])"),
    ("x", "t < 70, c < 20", "y[t, c] = select(c < 9, x[t / 4, c], x[t, c])"),
    ("sq", "h < 2, i < 70", "y[h, i] = max(j < 70: sq[h, i, j]) - exp(-abs(sum(j < 70: sq[h, j, i])))"),
    ("x ids dw", "o < 12", "y[o] = sum(k < 3, g < 4: x[ids[k], o / 4 * 4 + g] * dw[o, 0, k])"),
    ("x", "i < 30", "y[i] = x[select(i < 5, 5 - i, i - 5), 2] * i"),
    ("x", "t < 70, i < 12", "y[t, i] = x[t, 11 - i] - x[t, i - 1]"),
    ("x", "i < 1", "y[i] = sum(t < 70, c < 12: (x[t, c] - gain) * (x[t, c] - gain))"),
    ("x w b", "o < 8, t < 70", "y[o, t] = log1p(exp(sum(i < 12: x[t, i] * w[o, i]))) + atan(b[o])"),
];

fn source((reads, axes, store): (&str, &str, &str)) -> String {
    let params: String = reads.split(' ').map(|r| format!("    param {r}: f32 activation read;\n")).collect();
    format!("kernel k over {axes} per nest threads 256 {{\n{params}    param y: f32 activation write;\n    symbol taps: i32;\n    symbol heads: i32;\n    symbol gain: f32;\n    {store};\n}}\n")
}

fn build(src: &str) -> Kernel {
    let module = kirlang::parse(src).unwrap_or_else(|e| panic!("{src}\n{e}"));
    kirlang::lower(&module, &Target::sm_120(), &kirlang::Shape::new()).unwrap_or_else(|e| panic!("{src}\n{e}")).remove(0)
}

fn nest(k: &Kernel) -> &Nest {
    let Body::Nest(n) = &k.body else { panic!("{} is not a nest", k.name) };
    n
}

#[test]
fn the_fast_cpu_form_of_every_nest_equals_its_plain_meaning() {
    let w = world();
    for case in NESTS {
        let k = build(&source(case));
        let (fast, plain) = (nest(&k).run(&w).unwrap(), nest(&k).eval(&w).unwrap());
        assert_eq!(fast.dims, plain.dims, "{}", case.2);
        let worst = fast.v.iter().zip(&plain.v).map(|(a, b)| (a - b).abs() / b.abs().max(1.0)).fold(0.0, f32::max);
        assert!(worst < 2e-5, "{}: {worst}", case.2);
        assert!(plain.v.iter().any(|v| *v != 0.0), "{}", case.2);
    }
}

#[test]
fn reads_outside_a_buffer_are_zero_and_a_matrix_product_is_the_hand_sum() {
    let w = world();
    let y = nest(&build(&source(("x", "t < 72, c < 13", "y[t, c] = x[t - 1, c]")))).run(&w).unwrap();
    assert!(y.v[..13].iter().all(|v| *v == 0.0) && y.v[13 + 12] == 0.0 && y.v[13] == w.tensors["x"].v[0]);
    let y = nest(&build(&source(NESTS[1]))).run(&w).unwrap();
    let hand: f32 = (0..12).map(|i| w.tensors["x"].v[5 * 12 + i] * w.tensors["w"].v[3 * 12 + i]).sum::<f32>() + w.tensors["b"].v[3];
    assert!((y.v[5 * 8 + 3] - hand).abs() < 1e-5);
}

#[test]
fn every_nest_has_a_cuda_kernel_with_bounds_on_each_read() {
    let w = world();
    for case in NESTS {
        let k = build(&source(case));
        let text = kir::cuda::emit_kernel(&k).unwrap();
        assert!(text.contains("void __launch_bounds__(256) k("), "{}", case.2);
        assert_eq!(text.matches("? b").count(), text.matches(": 0.0f;").count(), "{}", case.2);
        let n = nest(&k);
        let (ints, floats) = n.launch_values(&k.params, &n.bind(&w).unwrap()).unwrap();
        assert!(ints.len() >= 2 + n.out.at.len() && floats == [0.75], "{}", case.2);
    }
}
