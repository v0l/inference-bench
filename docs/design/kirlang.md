# kirlang: a small text language for kir kernels

`crates/kirlang` (package `inference-bench-kirlang`) is a text front end for kir. A `.kir` file holds one or more kernels; `kirlang::parse` reads it into a typed AST and checks names, types and index maps, and `kirlang::lower` turns each kernel into a `kir::desc::Description`, the same value a `kind = "kir-kernel"` TOML file parses to, then builds it with `Description::build`. From there every emitter (CUDA, WGSL, HIP) and the fusion engine see an ordinary kir kernel. kirlang is a front end to the one kir, not a second compiler: it adds no IR, no emitter and no kernel text.

## Goals and non goals

Goals:

- Say "a kernel" as text: a header with the launch shape and params, then statements over an element axis, read top to bottom.
- Write index maps as index arithmetic (`ba[row * la_ba_rows + la_value_heads + i]`) and let the lowering find the row, group, offset and step, the way the fusion engine reads index maps.
- Name model sizes by the symbols the model config gives (`hidden`, `inter`, `norm_eps`), so one kernel serves every model of a shape class.
- Lower to the existing description families (`compose`, `group_map`, `head_rms`) so a `.kir` kernel and its TOML emit the same bytes.
- Errors with line and column.

Non goals:

- A new IR, optimiser or emitter. Fusion, vectorise and the other passes stay in kir.
- Naming a GPU: no `blockIdx`, `threadIdx`, warp or lane, no arch or target names. The `Target` decides.
- Naming a model architecture.
- Editor support, a formatter beyond the round trip printer, a package system.

## Grammar

```ebnf
module   = { kernel } ;
kernel   = "kernel" ident "over" size "per" shape "threads" ( int | ident ) "{" { item } "}" ;
shape    = "row" | "element" | "group" ;
item     = param | const | word | stmt ;
param    = "param" ident ":" type role mode ";" ;
type     = "f32" | "bf16" | "i32" | "u32" | "stored" "(" ident ")" | "scale" "(" ident ")" ;
role     = "activation" | "weight" | "value" ;
mode     = "read" | "write" ;
const    = "const" ident "=" ( number | "-" number | ident ) ";" ;
word     = "word" ident "=" ident ";" ;
stmt     = ( "let" | "keep" ) ident "=" rhs ";"
         | access "=" expr ";" ;
rhs      = "reduce" ( "sum" | "max" ) "(" expr ")" | expr ;
access   = ident "[" expr "]" ;
expr     = and { "||" and } ;
and      = cmp { "&&" cmp } ;
cmp      = sum [ ( "<" | ">" | "<=" | ">=" | "==" | "!=" ) sum ] ;
sum      = prod { ( "+" | "-" ) prod } ;
prod     = unary { ( "*" | "/" ) unary } ;
unary    = "-" unary | atom ;
atom     = number | ident | ident "(" [ expr { "," expr } ] ")" | access | "(" expr ")" ;
size     = int | ident ;
ident    = letter { letter | digit | "_" } ;
number   = digit { digit } [ "." { digit } ] [ ( "e" | "E" ) [ "+" | "-" ] digit { digit } ] ;
```

Whitespace separates tokens; `//` starts a comment to the end of the line. Keywords: `kernel over per threads row element group param const word let keep reduce sum max stored scale activation weight value read write`. The names `i`, `row`, `grp` and `width` are the axes and the extent; they cannot be redefined.

## Types

| Type | Stored as | Lowers to | Notes |
|---|---|---|---|
| `f32` | 4 bytes per element | param `type = "f32"` | the default compute type; every value in an expression is f32 |
| `bf16` | 2 bytes, the high half of an f32 | `type = "bf16"` | read as `__uint_as_float(x << 16)` by the emitters |
| `i32` | 4 bytes | `type = "i32"` | index buffers and value params (shifts) |
| `u32` | 4 bytes | `type = "u32"` | value params |
| `stored(p)` | f32, bf16, fp8 e4m3 or fp8 with e8m0 group scales, picked by the model config symbol `p_dtype` | `stored = "p"` | the storage format is model data, not kernel text: `p_scale` is the per tensor fp8 scale, `p_group` the group size of `fp8g` |
| `scale(w)` | u8, one e8m0 per group | `scale_of = "w"` | the group scales of a `stored` weight `w` |

`f16` and the packed `u8` formats (ggml blocks, fp4 e2m1 with e4m3 group scales) are storage types of the GEMM families, decoded by `kir::dequant`; kirlang refuses them as params until a description family reads them (gap 4 below). fp8 and fp4 are never compute types: a load decodes to f32, a store of a quantised form is a family of its own (`planes` bf16 hi and lo is the only split store a description has).

## Kernel header

```
kernel NAME over EXTENT per SHAPE threads N { ... }
```

- `over EXTENT`: the element axis `i` runs over `0 .. EXTENT`. `EXTENT` is an integer or a model symbol; it is `width` inside the body.
- `per SHAPE`: the launch shape, said without naming a GPU.
  - `per row`: one block of threads owns a whole row, so the body may `reduce sum` over `i`. Lowers to `family = "compose"`, `iter = "block"`.
  - `per element`: elementwise over every row, no reductions; the target spreads `i` over the whole grid. Lowers to `compose` with `iter = "grid"`.
  - `per group`: the launch covers `(group, row)`; the axis `grp` names the group, and the body may `reduce sum` and `reduce max`. Lowers to `family = "group_map"`, or to `head_rms` for the norm form below.
- `threads N`: threads per block, an integer or a model symbol. It is a size hint the target validates (power of two, within the target's maximum), not a GPU name.
- `param NAME: TYPE ROLE MODE`: in declaration order, as `[[param]]` today. `ROLE` is `activation`, `weight` or `value`; `MODE` is `read` or `write` (a `write` buffer is written, and for the norm form also read in place).
- `const NAME = 20.0;` or `const eps = norm_eps;`: a scalar constant, literal or model symbol (`[[const]]`).
- `word act = mlp_act;`: a function name taken from the model config (`[args] act = "mlp_act"`); `act(g)` then calls the model's activation (`silu`, `gelu_tanh`, ...).

## Expressions

The expression language is kir's (`crates/kir/src/expr.rs`), so kirlang checks function names and arity by asking `kir::expr::Expr::parse`:

- arithmetic `+ - * /`, unary `-`, comparisons `< > <= >= == !=`, `&&`, `||`;
- `select(c, a, b)`;
- math: `exp log log1p sqrt rsqrt abs tanh erf sin cos floor ceil min max e4m3`;
- macros that expand in kir: `sigmoid silu gelu gelu_tanh softplus elu`.

Names in a value expression are `let` and `keep` names, `const` names, value params and `width`. Names in an index or an extent that kirlang does not know are model symbols, resolved when the kernel is built for a model.

## Statements

| Statement | Meaning | `per row` / `per element` (compose) | `per group` (group_map) |
|---|---|---|---|
| `let v = x[INDEX];` | load one element per `i` | `tile_load` | `load` (index has `i`) or `pick` (no `i`: one scalar per group and row) |
| `keep v = x[INDEX];` | load and hold in a register on every target | `tile_load` with `materialize = "both"` | refused: group_map decides itself |
| `let y = EXPR;` | per element map | `epilogue` (kir hoists one that reads only scalars) | `value`, or `scalar` when it reads no element value |
| `keep y = EXPR;` | map held in a register | `epilogue` with `materialize = "both"` | refused |
| `let s = reduce sum(EXPR);` | row reduce with the block sum | `block_sum` (`per row` only) | `sum` |
| `let m = reduce max(EXPR);` | row max | refused (no compose stage) | `max` |
| `y[INDEX] = EXPR;` | store | `tile_store` (an expression gets an `epilogue` named `y_value` first) | `store` (index has `i`) or `put` (no `i`) |
| `x[INDEX] = rms_norm(x[INDEX], EPS) * w[i];` | in place rms norm over `i` | refused | the whole body: `family = "head_rms"` |
| `keep cuda v = ...;` and `keep wgsl v = ...;` | hold in a register on one backend only | `materialize = "cuda"` or `"wgsl"` | refused |
| `address base;` | rows addressed from a `base` offset | `[rows] address = "base"` | refused |
| `const c = V fold;` and `const c = V wgsl;` | fold identity values away; name the constant in WGSL | `fold = true`, `wgsl_const = true` | not used |
| `planes[INDEX] = EXPR;` | bf16 hi and lo split store into `out_hi` and `out_lo` | `split_store` | `planes` |
| `let col = i;` | the column index as a value | `index` stage (only a kernel name `col`) | refused |
| `let s = x[row];` | a value broadcast along `i` | `tile_load` with layout `(width):(0)` | `pick` |

A buffer read is the whole right side of a `let` or `keep`, or the argument of `rms_norm`; it does not appear inside a larger expression. Statements run in order and each name is defined once.

### Index maps

An index is index arithmetic over the axes `i`, `row` and `grp`, integers and model symbols. kirlang expands it into a sum of terms, one coefficient per axis, and refuses anything that is not affine in the axes (`i * i`, `row * grp`, an axis under `/` or inside a function).

| Kernel shape | Term | Becomes |
|---|---|---|
| group | `row * R` | `row = R` |
| group | `grp * G` | `head = G` |
| group | no axis | `offset` |
| group | `S * i` | `step = S` (a plain load or store) |
| compose | `row * M * width` | the param advances `M * width` per row (`per_row = ["x*M"]`) |
| compose | `row * R`, `R` not a multiple of `width` | `[rows.stride] x = R` |
| compose | `S * i + c`, integers, `c < S` | a tile `(width,S):(S,1)` at `[i, c]` |
| compose | `i` | no tile |
| compose | other constant | `[rows.offset] x = C` |

In a compose kernel every access to one param must agree on its row term and offset, because the row step is a pointer bump per param; kirlang says which access disagrees. Gathers (an index that reads another buffer) are not in the scaffold (gap 1).

### What the launch shape does not say

The language never names `blockIdx`, `threadIdx`, `blockDim`, `gridDim`, a warp, a lane or a subgroup; those identifiers are errors. Which thread computes which `i`, whether a row fits one pass of the block, the block sum strategy (warp shuffle on CUDA and HIP, subgroup or shared tree on WGSL) and vector widths come from the `Target` through the existing kir builders and passes.

## Lowering

`kirlang::toml(&Module)` writes one description per kernel in its TOML form and `kirlang::describe(&Module)` parses it with `Description::parse`, so the fields are filled exactly as the TOML loader fills them: `family`, `name`, `threads`, `[args]` (`width`, the words, and for the norm form `row`, `head`, `offset`, `eps`), `[[param]]`, `[[const]]`, `[rows]` and `[[stage]]`. `kirlang::lower(&Module, &Target, &Shape)` calls `Description::build` on each, so the size checks, `Kernel::validate` and the emitters are the TOML path's. The `Shape` carries the model symbols, as `codegen::kir_shape` builds it for a spec; kir errors without a position are reported at the kernel's header.

## Errors

Every diagnostic carries a line and column (1 based) and prints as `LINE:COL: message`.

| Class | Example |
|---|---|
| lex | `3:12: unexpected character '$'` |
| parse | `5:9: expected ';', found '}'` |
| unknown name | `7:20: unknown name "q"` |
| duplicate name | `6:9: "a" is defined twice` |
| function | `8:18: unknown function "expf"` or `exp takes 1 arguments` |
| access | `9:5: store to "x", which is a read param` |
| index | `4:17: index is not affine in i, row and grp: row * grp` |
| shape | `4:22: grp is only an axis of a per group kernel` |
| refused | `4:9: threadIdx names the GPU; the target decides the launch` |
| missing store | `1:1: kernel "k" stores nothing` |
| build | `1:1: kernel "k": group_map name ...` (a kir error from `Description::build`) |

## What is refused, and why

- GPU names (`blockIdx`, `threadIdx`, `blockDim`, `gridDim`, `warp`, `lane`, `subgroup`) and target names: the target picks the launch.
- `reduce` in a `per element` kernel, `reduce max` in a `per row` kernel: compose has only the block sum.
- `keep` in a `per group` kernel: group_map holds an element in a register when the block covers the row and inlines it otherwise; there is no per stage switch.
- A read of a `write` param or a store to a `read` param, outside the norm form.
- A buffer read inside a larger expression: the stage lists read buffers only in a load stage.
- Target specific materialisation (`materialize = "cuda"` or `"wgsl"`), `address = "base"`, `fold` and `wgsl_const`: they change emitted text for one target and are emitter choices; a kernel that needs them stays TOML (gap 3).

## Examples

Each `.kir` kernel below is in `crates/kirlang/tests/kernels/` and lowers to kir that emits the same text as its TOML (`crates/kirlang/tests/golden.rs`).

### Head rms (`v41_ik_norm`)

```
kernel v41_ik_norm over index_head_dim per group threads 128 {
    param x: f32 activation write;
    param w: f32 weight read;
    x[row * index_head_dim + grp * index_head_dim + i] = rms_norm(x[row * index_head_dim + grp * index_head_dim + i], norm_eps) * w[i];
}
```

```toml
kind = "kir-kernel"
family = "head_rms"
name = "v41_ik_norm"
threads = 128

[args]
row = "index_head_dim"
head = "index_head_dim"
offset = 0
width = "index_head_dim"
eps = "norm_eps"

[[param]]
name = "x"
type = "f32"
role = "activation"
access = "write"

[[param]]
name = "w"
type = "f32"
role = "weight"
access = "read"
```

(`crates/kirlang/tests/reference/v41_ik_norm.toml`.)

### Delta rule gates (`delta_gates`)

```
kernel delta_gates over la_value_heads per group threads 64 {
    param ba: f32 activation read;
    param neg_a: f32 weight read;
    param dt_bias: f32 weight read;
    param g: f32 activation write;
    param beta: f32 activation write;
    const linear = 20.0;
    let a = ba[row * la_ba_rows + la_value_heads + i];
    let b = ba[row * la_ba_rows + i];
    let na = neg_a[i];
    let db = dt_bias[i];
    let x = a + db;
    g[row * la_value_heads + i] = na * select(x > linear, x, log1p(exp(x)));
    beta[row * la_value_heads + i] = 1.0 / (1.0 + exp(-b));
}
```

```toml
kind = "kir-kernel"
family = "group_map"
name = "delta_gates"
threads = 64
args = { width = "la_value_heads" }
const = [{ name = "linear", value = 20.0 }]
# [[param]] ba (activation read), neg_a and dt_bias (weight read), g and beta (activation write)
stage = [
  { op = "load", name = "a", src = "ba", row = "la_ba_rows", offset = "la_value_heads" },
  { op = "load", name = "b", src = "ba", row = "la_ba_rows" },
  { op = "load", name = "na", src = "neg_a" },
  { op = "load", name = "db", src = "dt_bias" },
  { op = "value", name = "x", expr = "a + db" },
  { op = "store", dst = "g", value = "na * select(x > linear, x, log1p(exp(x)))", row = "la_value_heads" },
  { op = "store", dst = "beta", value = "1.0 / (1.0 + exp(-b))", row = "la_value_heads" },
]
```

(`crates/kirlang/tests/reference/delta_gates.toml`, here in inline table form.)

### Gated activation (`swiglu`)

```
kernel swiglu over inter per element threads 256 {
    word act = mlp_act;
    param gate_up: f32 activation read;
    param out: f32 activation write;
    keep g = gate_up[row * 2 * width + 2 * i];
    keep a = act(g);
    let u = gate_up[row * 2 * width + 2 * i + 1];
    let y = a * u;
    out[row * width + i] = y;
}
```

```toml
kind = "kir-kernel"
family = "compose"
name = "swiglu"
threads = 256
args = { width = "inter", act = "mlp_act" }
rows = { iter = "grid", address = "advance", per_row = ["gate_up*2", "out"] }
# [[param]] gate_up (activation read), out (activation write)
stage = [
  { op = "tile_load", name = "g", src = "gate_up", layout = "(width,2):(2,1)", at = ["i", "0"], materialize = "both" },
  { op = "epilogue", name = "a", expr = "${act}(g)", materialize = "both" },
  { op = "tile_load", name = "u", src = "gate_up", layout = "(width,2):(2,1)", at = ["i", "1"] },
  { op = "epilogue", name = "y", expr = "a * u" },
  { op = "tile_store", dst = "out", value = "y" },
]
```

(`crates/kir/kernels/compose_swiglu.kir`; the spec's `crates/kir/kernels/swiglu.kir` is `family = "gated_activation"`, which `kir::desc::lowered` turns into this one.)

### Row softmax (`row_softmax`)

No spec ships a standalone row softmax (attention keeps its softmax inside `online_softmax`), so the TOML is written for this proof as `crates/kirlang/tests/reference/row_softmax.toml`.

```
kernel row_softmax over vocab per group threads 256 {
    param x: f32 activation read;
    param y: f32 activation write;
    let v = x[row * vocab + i];
    let m = reduce max(v);
    let e = exp(v - m);
    let s = reduce sum(e);
    y[row * vocab + i] = e / s;
}
```

```toml
kind = "kir-kernel"
family = "group_map"
name = "row_softmax"
threads = 256
args = { width = "vocab" }
# [[param]] x (activation read), y (activation write)
stage = [
  { op = "load", name = "v", src = "x", row = "vocab" },
  { op = "max", name = "m", expr = "v" },
  { op = "value", name = "e", expr = "exp(v - m)" },
  { op = "sum", name = "s", expr = "e" },
  { op = "store", dst = "y", value = "e / s", row = "vocab" },
]
```

## Proof and gaps

`crates/kirlang/tests/golden.rs` builds each `.kir` kernel and its TOML for the same model symbols and compares the built `kir::Kernel` and the emitted text through `kir::cuda::emit_module` (sm_120, sm_80), `kir::wgsl::emit_kernel` and `kir::hip::emit_module`. All four are byte identical on CUDA. `swiglu` is also byte identical on WGSL (with and without subgroups) and HIP. The `group_map` and `head_rms` bodies have no WGSL or HIP lowering in kir today, and the TOML and the `.kir` kernel fail with the same error there.

Gaps, constructs a TOML kernel uses that kirlang does not express yet:

1. Indexed access is closed: `gather`, `gather_row` with `limit`, `load` with `shift` (per group, proven on `ple_embed_gather`, `engram_gather`, `g4_ple_mix`, `g3n_ple_mix`, `v41_engram_gather`, `engram_gather_fp8`) and compose `gather`, `lookup`, `scatter` (`embed_rows`, `pick_rows`, `scatter_rows` in `golden.rs`). The compose forms take `idx[row]` with no `limit`.
2. Other description families, partly closed: `head_rms` (all seven variants) and `seq_conv` (`conv(x[INDEX], taps, dilation, layers)` in a per element kernel; `kda_conv_q`, `kda_conv_k`, `kda_conv_v`, `mamba2_conv`) are byte identical to their TOMLs in `golden.rs`. `ple_conv` waits for a kernel extent that is a product (`streams * hidden`). Still open: the row families besides `head_rms` (`span_rope`, `layernorm_segment`, `block_pool`, ...), `recurrence`, `group_norm`, `group_sum`, `group_update`, `token_hash`, `scan_attention` (a `scan` statement over KV rows with `online_softmax`) and the attention families. Each is a named parametric prim; a statement form per family, like `rms_norm` for `head_rms`, is the path.
3. Emitter hints are all source, written as annotations: `keep cuda` and `keep wgsl` (materialize), `address base`, `const ... fold` and `const ... wgsl`, `planes` (split store) and `let col = i` (index stage). None is derived yet: deriving `fold` from an identity value and `materialize` from use counts is the compiler pass work of the kir fusion issue, and removing the annotation needs the golden to show the same text. `rmsnorm`, `add_rmsnorm`, `norm_add`, `residual_add`, `logit_scale` and `dit_split` are byte identical to their TOMLs on every target in `golden.rs`.
4. Storage types: no TOML in the repo declares `f16`, `u8` or fp4 params. Quantised storage is already `stored(prefix)` and `scale(param)`, which cover the packed and fp4 tables. `f16` and `u8` params wait for a kir `Scalar` that a TOML can name (`kir::Scalar::U8` exists, the description parser does not accept it yet).
5. `planes` (the bf16 hi and lo split store of a group_map).

## Module level forms

A `.kir` file is one module: either one kernel (the `kernel NAME over ...` form above) or one spec, graph or family written as a nested block. The block form maps the TOML data model one to one, so a loaded `.kir` file is equal, as data, to the TOML it replaced. `kirlang convert` writes it and checks that equality; `kir::module` reads it.

```ebnf
module   = kind name "{" { entry } "}" ;
kind     = ident ;
name     = ident | string ;
entry    = key "{" { entry } "}"
         | key "=" value ";" ;
value    = string | int | float | "true" | "false"
         | "[" [ value { "," value } [ "," ] ] "]"
         | "{" [ key "=" value { "," key "=" value } [ "," ] ] "}" ;
key      = ident | string ;
```

Strings take the escapes `\" \\ \n \t \r \u{hex}`. Keys that are not plain words (`"weights.num_bits"`, `"table.weight"`) are written as strings. A comment is `//` to the end of the line. A key is defined once per block.

### Headers

| TOML | `.kir` |
|---|---|
| `name = "qwen3-0.6b"` with no `kind` (a model spec) | `spec "qwen3-0.6b" {` |
| `kind = "family"`, `name = "qwen3"` | `family qwen3 {` |
| `kind = "graph"`, `"denoiser-graph"`, `"encoder-graph"`, `"flow-head-graph"`, `"pipeline-graph"` | `graph NAME {`, `denoiser-graph NAME {`, and so on: the kind is the first word |
| `kind = "kir-kernel"` | `kir-kernel NAME {` for a description written as data, or `kernel NAME over ... {` for the text form, which lowers to the same description |
| `kind = "banded"`, `"rope_kind"`, `"gqa"`, `"hybrid"`, ... (tables inside a spec file that name their own kind) | the same word as the header kind |

`kind` and `name` are the header, never entries. The file name is not read; the name in the header is the identity, as `name` was.

### Tables and keys

| TOML form | `.kir` form |
|---|---|
| `key = value` | `key = value;` |
| `[table]`, `[a.b]` | `table { ... }`, `a { b { ... } }` |
| `[[array]]` of tables | `array = [ { ... }, { ... } ];` one inline table per element, one per line |
| inline table `{ a = 1 }` | `{ a = 1 }` |
| arrays of scalars | `["a", "b"]` |
| dotted or quoted key | a string key |

Each spec level table of the current files reads the same way:

| TOML | `.kir` |
|---|---|
| `extends = "base"` | `extends = "base";` |
| `[match]` with `model_types`, `architectures`, `gguf` | `match { model_types = [...]; architectures = [...]; gguf = [...]; }` |
| `[[quantization.group_rules]]`, `flat_rules`, `tensor_rules`, `act_rules`, `expert_block_rules` with `quant` and `when` | `quantization { group_rules = [ { quant = "fp8_channel", when = { format = "float-quantized" } }, ... ]; }` |
| `[quantization]` scalar keys, `[quantization.keep]` | `quantization { method_key = "quant_method"; keep { first_layers = 2; } }` |
| `[layers]`, `[blocks]`, `[blocks.layer_types]` (layer kinds) | `layers { count = 28; pattern = ["dense"]; }`, `blocks { ... }` |
| `[mixer]`, `[[mixer.x]]`, `[mixer.node.x]` | `mixer { ... }`, arrays of nodes, `node { x { ... } }` |
| `[attention]`, `[attention.node.x]`, `[[attention.x]]` | the same nesting |
| `[inputs.node.x]`, `[[inputs.x]]` (kernels a graph node runs) | `inputs { node { x { kernel = "..."; } } }` |
| `[runtime]` (graphs, fuse, tile, gemm_fp32, cache_dir) | `runtime { graphs = true; ... }` |
| `[[state]]`, `[[refuse]]`, `[[query]]`, `[[int]]` | `state = [ { ... } ];` and so on |
| graph files: `[[head]]`, `[[block]]`, `[[block.node]]`, `[[tail]]`, `[[mtp]]`, `[[window]]`, `[[vision_block]]`, `[[encoder]]` | `head = [ { op = "embed", out = "x" }, ... ];`, `block = [ ... ];`; a `[[block.node]]` array inside a `[[block]]` element is a `node = [ ... ]` key inside that inline table |
| `[[param]]`, `[[stage]]`, `[[const]]`, `[args]`, `[rows]` of a description | `param = [ ... ]; stage = [ ... ]; const = [ ... ]; args { ... } rows { ... }` |

Every key of every current file has this form; there is no key without a `.kir` spelling. Entries print in sorted key order, so a converted file is stable: converting the output again gives the same text (`conversion_is_stable`).

### Keys the compiler derives

None of the spec level keys is derived in this phase: the family and graph files carry data the engine reads, not kernel text, so the module form is a pure re-spelling and the loaded data is equal. What the text form already derives, as the Statements and Index maps sections say, is the description of a kernel written as `kernel NAME over ...`: `family` (`compose`, `group_map`, `head_rms` from the launch shape and body), the `[[param]]` roles, `[rows]`, `[[stage]]` lists, `per_row` and tile layouts from index arithmetic, and the `[args]` symbols. These stay source in the `kir-kernel` data form and become derived when the same kernel is written as text. The annotations of gap 3 (`materialize`, `fold`, `address`) are the next keys to derive; that is the fusion pass issue and needs identical goldens.

### Loading

`specrt::spec::check` and every graph, family and kernel registry call `kirlang::convert::normalize`, which turns a `.kir` module into the TOML data model and leaves TOML text alone, so the engine has one data model and two spellings. The embedded set (`build.rs`) is the `.kir` files in `crates/specrt/specs`, the graphs are `crates/specrt/graphs/*.kir` and the kir builtins `crates/kir/kernels/*.kir`. The specs updater lists and fetches `name.kir` (and `name.toml` for one release), and the library lists both. A TOML spec loads with a warning in this release; `TOML_SPECS_ACCEPTED` in `crates/specrt/src/spec.rs` is the switch that makes it refuse with `TOML specs are no longer read: convert this file with kirlang convert`, and it is turned off in the release after.

```
inference-bench kirlang convert [--write] FILE.toml
```

`convert` prints the `.kir` text, or with `--write` writes `FILE.kir` beside it, and fails when the converted text does not load back equal.

## Code

| File | What |
|---|---|
| `crates/kirlang/src/lib.rs` | `parse`, `toml`, `describe`, `lower`, `emit`, `Diagnostic` |
| `crates/kirlang/src/lex.rs` | tokens with line and column |
| `crates/kirlang/src/ast.rs` | the AST and the round trip printer |
| `crates/kirlang/src/parse.rs` | the recursive descent parser |
| `crates/kirlang/src/check.rs` | names, types, access modes, shapes, refusals |
| `crates/kirlang/src/index.rs` | affine index analysis |
| `crates/kirlang/src/lower.rs` | lowering to `kir::desc::Description` and build |
| `crates/kirlang/src/cli.rs` | `inference-bench kirlang check` and `emit` |
| `crates/kirlang/src/convert.rs` | `convert`, `normalize`, `to_toml`: TOML to `.kir` with the equal data check |
| `crates/kir/src/module.rs` | the module level block form: lexer, parser, printer |

```
inference-bench kirlang check FILE.kir
inference-bench kirlang emit --target sm_120|sm_80|wgsl|wgsl-nosubgroups|gfx1152|gfx1100|apple7|apple10 [--set NAME=VALUE ...] FILE.kir
```

`emit` needs a value for each model symbol the kernel names (`--set inter=3072 --set mlp_act=silu`) and prints the emitted source on the CPU. `--target` defaults to `sm_120`; `wgsl` is the wgpu baseline with 32 wide subgroups. A body kir has no lowering for on the target fails with kir's error (a `group_map` on `wgsl` or `gfx1152`). The Metal targets (`apple7`, `apple10`) are accepted, and kir refuses the build by name until it has an MSL lowering (`compose has no MSL lowering yet`).
