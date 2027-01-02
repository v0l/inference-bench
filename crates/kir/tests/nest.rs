use kir::nest::{Nest, Scope, Tensor};
use std::collections::BTreeMap;

struct World {
    tensors: BTreeMap<&'static str, Tensor>,
}

impl Scope for World {
    fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    fn symbol(&self, name: &str) -> Option<f64> {
        [("K", 5.0), ("heads", 2.0), ("gain", 0.75)].iter().find(|s| s.0 == name).map(|s| s.1)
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
            ("k.weight", noise(&[6, 4, 3, 3], 4)),
            ("dw", noise(&[12, 1, 5], 5)),
            ("sq", noise(&[2, 70, 70], 6)),
            ("ids", ids),
            ("b", noise(&[8], 7)),
        ]),
    }
}

const NESTS: [&str; 17] = [
    "for t < 9, o < 4: y[t,o] = sqrt(abs(sum(i < 12: x[t*2+i,3] * w[o,i]) * sum(i < 12: x[t*2+i,3] * w[4+o,i]))) + sum(i < 7: x[t*2+i,3])",
    "for t < dim(x,0), o < 8: y[t,o] = sum(i < 12: x[t,i] * w[o,i]) + b[o]",
    "for o < 8: y[o] = tanh(sum(i < 12: w[o,i] * x[3,i]))",
    "for t < 18, f < (9 + 2 - 3) / 2 + 1, o < 6: y[t,f,o] = sum(a < 3, c < 3, i < 4: img[t+a,f*2+c-1,i] * k.weight[o,i,a,c])",
    "for t < 20, f < 9, c < 4: y[t,f,c] = sum(a < 3, e < 3: img[t+a-1,f+e-1,c] * k.weight[0,c,a,e])",
    "for t < 70, c < 12: y[t,c] = sum(u < K: x[t+u-K/2,c] * dw[c,0,u]) * (1 + dw[c,0,t] + dw[c,0,t+K-70])",
    "for h < heads, i < 70, j < 70: y[h,i,j] = sum(d < 4: x[i,h*4+d] * x[j,2+h*4+d])",
    "for h < heads, i < 9, j < 9: y[h,i,j] = sum(d < 2: x[i,d+h] * x[9-1-i+j,d])",
    "for t < 70, h < heads, c < 6: y[t,h*6+c] = sum(j < 70: sq[h,t,j] * x[j,h*6+c])",
    "for t < (70+4-1)/4, c < 12: y[t,c] = sum(k < 4: gain * x[min(t*4+k,70-1),c])",
    "for t < 70, c < 20: y[t,c] = select(c < 9, x[t/4,c], x[t,c])",
    "for h < 2, i < 70: y[h,i] = max(j < 70: sq[h,i,j]) - exp(-abs(sum(j < 70: sq[h,j,i])))",
    "for o < 12: y[o] = sum(k < 3, g < 4: x[ids[k],(o/4)*4+g] * dw[o,0,k])",
    "for i < 30: y[i] = x[select(i < 5, 5-i, i-5),2] * i",
    "for t < 70, i < 12: y[t,i] = x[t,11-i] - x[t,i-1]",
    "for i < 1: y[i] = sum(t < 70, c < 12: (x[t,c] - gain) * (x[t,c] - gain))",
    "for o < 8, t < 70: y[o,t] = log1p(exp(sum(i < 12: x[t,i] * w[o,i]))) + atan(b[o])",
];

#[test]
fn the_fast_cpu_form_of_every_nest_equals_its_plain_meaning() {
    let w = world();
    for text in NESTS {
        let nest = Nest::parse(text).unwrap();
        let (fast, plain) = (nest.run(&w).unwrap(), nest.eval(&w).unwrap());
        assert_eq!(fast.dims, plain.dims, "{text}");
        let worst = fast.v.iter().zip(&plain.v).map(|(a, b)| (a - b).abs() / b.abs().max(1.0)).fold(0.0, f32::max);
        assert!(worst < 2e-5, "{text}: {worst}");
        assert!(plain.v.iter().any(|v| *v != 0.0), "{text}");
    }
}

#[test]
fn reads_outside_a_buffer_are_zero_and_a_matrix_product_is_the_hand_sum() {
    let w = world();
    let y = Nest::parse("for t < 72, c < 13: y[t,c] = x[t-1,c]").unwrap().run(&w).unwrap();
    assert!(y.v[..13].iter().all(|v| *v == 0.0) && y.v[13 + 12] == 0.0 && y.v[13] == w.tensors["x"].v[0]);
    let y = Nest::parse(NESTS[1]).unwrap().run(&w).unwrap();
    let hand: f32 = (0..12).map(|i| w.tensors["x"].v[5 * 12 + i] * w.tensors["w"].v[3 * 12 + i]).sum::<f32>() + w.tensors["b"].v[3];
    assert!((y.v[5 * 8 + 3] - hand).abs() < 1e-5);
}

#[test]
fn a_bad_nest_says_what_is_wrong() {
    let w = world();
    for (text, want) in [
        ("y[i] = 1", "starts with for"),
        ("for i < 3, i < 4: y[i] = 1", "axis i is used twice"),
        ("for i < 3: y[i] = sum(j < 2: sum(k < 2: x[j,k]))", "inside a reduction"),
        ("for i < 3: y[i] = z[i]", "nothing wrote z"),
        ("for i < 3: y[i] = x[i]", "read with 1 indices"),
        ("for i < n: y[i] = 1", "n is not defined"),
        ("for i < gain: y[i] = 1", "not a whole number"),
    ] {
        let e = Nest::parse(text).and_then(|n| n.run(&w)).unwrap_err();
        assert!(e.contains(want), "{text}: {e}");
    }
}

#[test]
fn a_function_expands_at_every_use_and_shares_its_reduction() {
    let f = BTreeMap::from([("twice".to_string(), "x + max(x, 0)".to_string())]);
    let text = kir::nest::expand("for i < 8: y[i] = twice(sum(j < 12: w[i,j]))", &f).unwrap();
    let nest = Nest::parse(&text).unwrap();
    assert_eq!(nest.reduces.len(), 1, "{text}");
}

#[test]
fn every_nest_has_a_cuda_kernel_with_bounds_on_each_read() {
    let w = world();
    for text in NESTS {
        let nest = Nest::parse(text).unwrap();
        let k = kir::cuda::emit_nest(&nest).unwrap();
        assert!(k.text.contains(&format!("void {}(", k.name)), "{text}");
        assert_eq!(k.text.matches("? b").count(), k.text.matches(": 0.0f;").count(), "{text}");
        let (ints, floats) = k.arguments(&nest.bind(&w).unwrap()).unwrap();
        assert!(ints.len() >= k.ints.len() + nest.out.at.len() && floats.len() == k.floats.len(), "{text}");
    }
}
