use kir::nest::{Scope, Tensor};
use kirlang::block::{Ints, Machine, Runner};
use kirlang::link::{Linked, link};
use std::collections::BTreeMap;

const SRC: &str = "fn relu(v) = max(v, 0);

kernel linear over t < dim(x, 0), o < dim(w, 0) per nest threads 256 {
    param x: f32 activation read;
    param w: f32 weight read;
    param b: f32 weight read;
    param y: f32 activation write;
    act f;
    y[t, o] = f(sum(i < dim(w, 1): x[t, i] * w[o, i]) + b[o]);
}

kernel scale over t < dim(x, 0), c < dim(x, 1) per nest threads 256 {
    param x: f32 activation read;
    param y: f32 activation write;
    symbol by: f32;
    y[t, c] = x[t, c] * by;
}

block twice(x: f32[t, c], m: weights) {
    buffer y: f32[t, dim(m.up.weight, 0)];
    linear(x, m.up.weight, m.up.bias) -> y act relu;
    linear(y, m.down.weight, m.down.bias) -> x;
}

block main(x: f32[t, c], m: weights, layers: i32) {
    for l < layers {
        twice(x, m.layers[l]);
    }
    if has(m.extra.weight) {
        scale(x, 100) -> x;
    } else {
        scale(x, layers + 1) -> x;
    }
}
";

struct Cpu {
    weights: BTreeMap<String, Tensor>,
    kernels: BTreeMap<String, kir::Kernel>,
    ran: Vec<String>,
}

struct World<'a>(&'a [(String, Tensor)], &'a Ints);

impl Scope for World<'_> {
    fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.0.iter().find(|t| t.0 == name).map(|t| &t.1)
    }

    fn symbol(&self, name: &str) -> Option<f64> {
        self.1.get(name).copied()
    }
}

impl Machine for Cpu {
    type Buffer = Tensor;

    fn weight(&self, name: &str) -> Option<Tensor> {
        self.weights.get(name).cloned()
    }

    fn dims(&self, b: &Tensor) -> Vec<usize> {
        b.dims.clone()
    }

    fn launch(&mut self, kernel: &str, reads: &[(String, Tensor)], symbols: &Ints) -> Result<Tensor, String> {
        self.ran.push(kernel.to_string());
        let kir::Body::Nest(n) = &self.kernels[kernel].body else { return Err("not a nest".into()) };
        n.run(&World(reads, symbols))
    }
}

fn linked(src: &str) -> Result<Linked, String> {
    link("m.kir", &|p| (p == "m.kir").then(|| src.to_string()))
}

fn run(src: &str) -> Result<(Tensor, Vec<String>), String> {
    let l = linked(src)?;
    let t = |dims: &[usize], v: &[f32]| Tensor::new(dims, v.to_vec()).unwrap();
    let mut weights = BTreeMap::new();
    for i in 0..2 {
        weights.insert(format!("layers.{i}.up.weight"), t(&[3, 2], &[1.0, 0.0, 0.0, 1.0, -1.0, 0.0]));
        weights.insert(format!("layers.{i}.up.bias"), t(&[3], &[0.0; 3]));
        weights.insert(format!("layers.{i}.down.weight"), t(&[2, 3], &[1.0, 0.0, 5.0, 0.0, 1.0, 0.0]));
        weights.insert(format!("layers.{i}.down.bias"), t(&[2], &[1.0, 0.0]));
    }
    let build = |d: kirlang::Description| d.build(&kir::Target::sm_120(), &kirlang::Shape::new()).map(|k| (k.name.to_string(), k));
    let kernels = l.kernels()?.into_iter().map(build).collect::<Result<_, _>>()?;
    let mut m = Cpu { weights, kernels, ran: Vec::new() };
    let given = BTreeMap::from([("x".to_string(), t(&[1, 2], &[-2.0, 3.0]))]);
    let out = Runner { linked: &l, machine: &mut m }.run("main", &given, &Ints::from([("layers".to_string(), 2.0)]), &BTreeMap::new())?;
    Ok((out["x"].clone(), m.ran))
}

#[test]
fn a_block_calls_kernels_and_blocks_by_name_with_weights_loops_and_an_optional_activation() {
    let (x, ran) = run(SRC).unwrap();
    assert_eq!(ran, ["linear_relu", "linear", "linear_relu", "linear", "scale"]);
    assert_eq!((x.dims, x.v), (vec![1, 2], vec![36.0, 9.0]));
}

#[test]
fn a_bad_block_names_the_line_and_column() {
    for (from, to, want) in [
        ("linear(x, m.up.weight, m.up.bias) -> y", "linear(x, m.up.weight) -> y", "m.kir:21:5: linear takes 3 arguments, not 2"),
        ("act relu;", "act gelu;", "m.kir:21:48: there is no function gelu"),
        ("-> y act relu;", "-> z act relu;", "m.kir:21:42: z is not a buffer"),
        ("twice(x, m.layers[l]);", "thrice(x, m.layers[l]);", "m.kir:27:9: there is no kernel or block thrice"),
        ("m.layers[l]", "m.layers[k]", "m.kir:27:27: k is not defined"),
        ("scale(x, 100) -> x;", "scale(x, 100) -> x act relu;", "m.kir:30:32: kernel scale takes no activation"),
        ("buffer y:", "buffer x:", "m.kir:20:12: x is defined twice"),
    ] {
        let e = linked(&SRC.replacen(from, to, 1)).unwrap_err();
        assert!(e.contains(want), "{to}: {e}");
    }
}

#[test]
fn a_kernel_that_writes_another_shape_than_declared_is_an_error() {
    let e = run(&SRC.replace("f32[t, dim(m.up.weight, 0)]", "f32[t, c]")).unwrap_err();
    assert!(e.contains("y is declared [1, 2], kernel linear writes [1, 3]"), "{e}");
    let e = run(&SRC.replace("m.down.bias", "m.down.missing")).unwrap_err();
    assert!(e.contains("the checkpoint has no layers.0.down.missing"), "{e}");
}
