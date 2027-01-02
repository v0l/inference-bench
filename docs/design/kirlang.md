# kirlang: the language compute is written in

A `.kir` file is to kir what a `.cu` file is to nvcc: the source of a kernel's compute. Anything a kernel does (loops, loads and stores, shared memory, sync, reductions, tiling) belongs in `.kir`, and Rust holds only the compiler: parsing, checks, passes and the spelling of single instructions for a target. When the language cannot say what a kernel needs, the language and the kir IR grow a general form; the kernel does not move to Rust.

The language does not cover all of that yet. Kernels written `per row`, `per element` and `per group` carry their own code, except for the named forms (`rope`, `rms_norm`, `layer_norm`, `block_pool`, `conv`), whose loops are in `crates/kir/src`. `per scan` and `per head` kernels state the score, mask and bindings, and the attention loop is in `crates/kir/src/scan.rs` and `crates/kir/src/cuda/attention/`. A `kir-kernel` block with a `family` and no `stage` list only names a Rust body. A `per block` kernel holds all of its own compute. GEMM, MoE, convolution, vision and allreduce kernels have no `.kir` source. #4723 holds the inventory and the ordered issues that move them.

`crates/kirlang` (package `inference-bench-kirlang`) is a text front end for kir. A `.kir` file holds one or more kernels; `kirlang::parse` reads it into a typed AST and checks names, types and index maps, and `kirlang::lower` turns each kernel into a `kir::desc::Description`, the same value a `kind = "kir-kernel"` TOML file parses to, then builds it with `Description::build`. From there every emitter (CUDA, WGSL, HIP) and the fusion engine see an ordinary kir kernel. There is one compiler: kirlang is its language and kir its IR, passes and emitters, so a form the language gains is a form of kir, never a second IR or emitter beside it.

## Goals and non goals

Goals:

- Say "a kernel" as text: a header with the launch shape and params, then statements over an element axis, read top to bottom.
- Write index maps as index arithmetic (`ba[row * la_ba_rows + la_value_heads + i]`) and let the lowering find the row, group, offset and step, the way the fusion engine reads index maps.
- Name model sizes by the symbols the model config gives (`hidden`, `inter`, `norm_eps`), so one kernel serves every model of a shape class.
- Lower to the existing description families (`compose`, `group_map`, `head_rms`) so a `.kir` kernel and its TOML emit the same bytes.
- Errors with line and column.

Non goals:

- A second IR, optimiser or emitter beside kir's. New forms extend `kir::ir`; fusion, vectorise and the other passes stay in kir.
- Naming a GPU: no `blockIdx` or `threadIdx`, no arch or target names. A `per block` kernel says how an axis is spread (`per block, warp, lane, thread`); which registers and syncs that takes is the compiler's.
- Naming a model architecture.
- Editor support, a formatter beyond the round trip printer, a package system.

## Grammar

```ebnf
module   = { import | function | kernel | nest | block } ;
import   = "import" string ";" ;
function = "fn" ident "(" ident { "," ident } ")" "=" expr ";" ;
nest     = "kernel" ident "over" axes "per" "nest" "threads" ( int | ident ) "{" { item | "act" ident ";" } "}" ;
axes     = ident "<" sum { "," ident "<" sum } ;
block    = "block" ident "(" [ arg { "," arg } ] ")" body ;
arg      = ident ":" ( "weights" | "table" | "i32" | "f32" [ "[" ident { "," ident } "]" ] ) ;
body     = "{" { "buffer" ident ":" "f32" "[" sum { "," sum } "]" ";" | call | "for" ident "<" sum body
         | "if" ( "has" "(" path ")" | expr ) body [ "else" body ] } "}" ;
call     = ident "(" [ ( path | sum ) { "," ( path | sum ) } ] ")" [ "->" ident ] [ "act" ident ] ";" ;
path     = ident { "." ident | "[" sum "]" } ;
kernel   = "kernel" ident "over" size "per" shape "threads" ( int | ident ) "{" { item } "}" ;
shape    = "row" | "element" | "group" ;
item     = param | const | word | stmt ;
param    = "param" ident ":" type role mode ";" ;
type     = "f32" | "bf16" | "f16" | "i32" | "u32" | "u8" | "stored" "(" ident ")" | "scale" "(" ident ")" ;
role     = "activation" | "weight" | "value" ;
mode     = "read" | "write" ;
const    = "const" ident "=" ( number | "-" number | ident ) ";" ;
word     = "word" ident "=" ident ";" ;
stmt     = ( "let" | "keep" ) ident "=" rhs ";"
         | access "=" expr ";" ;
rhs      = "reduce" ( "sum" | "max" ) "(" expr ")" | expr ;
access   = ident "[" expr { "," expr } "]" ;
expr     = and { "||" and } ;
and      = cmp { "&&" cmp } ;
cmp      = sum [ ( "<" | ">" | "<=" | ">=" | "==" | "!=" ) sum ] ;
sum      = prod { ( "+" | "-" ) prod } ;
prod     = unary { ( "*" | "/" ) unary } ;
unary    = "-" unary | atom ;
atom     = number | ident | ident "(" [ expr { "," expr } ] ")" | access | "(" expr ")"
         | ( "sum" | "max" ) "(" axes ":" expr ")" ;
size     = int | ident ;
ident    = letter { letter | digit | "_" } ;
number   = digit { digit } [ "." { digit } ] [ ( "e" | "E" ) [ "+" | "-" ] digit { digit } ] ;
```

Whitespace separates tokens; `//` starts a comment to the end of the line. Keywords: `kernel over per threads row element group param const word let keep reduce sum max stored scale activation weight value read write`. The names `i`, `row`, `grp` and `width` are the axes and the extent; they cannot be redefined.

A `per nest` kernel names its own axes, reads buffers with one index per axis (a read outside a buffer is zero), folds with `sum(i < n: ...)` or `max(...)`, and stores once. `act f;` names an activation the caller may give with `act`; without one it is left out. A block declares buffers and calls kernels and blocks by name. An import path is relative to the importing file and may not leave the spec root; a missing file, a cycle and a name defined twice are errors. Kernels of every shape may call imported functions. A spec file read from disk takes an import from beside it first, then from the embedded set.

## Types

| Type | Stored as | Lowers to | Notes |
|---|---|---|---|
| `f32` | 4 bytes per element | param `type = "f32"` | the default compute type; every value in an expression is f32 |
| `bf16` | 2 bytes, the high half of an f32 | `type = "bf16"` | read as `__uint_as_float(x << 16)` by the emitters |
| `i32` | 4 bytes | `type = "i32"` | index buffers and value params (shifts) |
| `u32` | 4 bytes | `type = "u32"` | value params |
| `f16` | 2 bytes, IEEE half | `type = "f16"` | read by `kir_f16` (`cvt.f32.f16`) in a per group kernel, activation read only |
| `u8` | 1 byte | `type = "u8"` | written by `pack_e4m3(a, b)`, two e4m3 bytes per store |
| `stored(p)` | f32, bf16, fp8 e4m3 or fp8 with e8m0 group scales, picked by the model config symbol `p_dtype` | `stored = "p"` | the storage format is model data, not kernel text: `p_scale` is the per tensor fp8 scale, `p_group` the group size of `fp8g` |
| `scale(w)` | u8, one e8m0 per group | `scale_of = "w"` | the group scales of a `stored` weight `w` |

The packed formats (ggml blocks, fp4 e2m1 with e4m3 group scales) are storage types of the GEMM families, decoded by `kir::dequant`; kirlang has them only as `stored(...)` and `scale(...)`. fp8 and fp4 are never compute types: a load decodes to f32, a store of a quantised form is a family of its own (`planes` bf16 hi and lo is the only split store a description has).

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

### Primitives added for the statement forms

| Form | Meaning | Lowers to |
|---|---|---|
| `let acc = sum(k < N) x[..] * w[..];` then `y[..] = acc;` (or `y[..] = y[..] + acc;`) | matvec series over the axis `k`, `per group` | `head_matvec` |
| `dst[paged(LAYERS, ROWS[, STRIDE])] = src[..];` | write one row into the paged cache | `state_write` |
| `size(S)` inside an index | a model size that is not the row width | the size symbol in a stride |
| `kernel k over N per scan threads T { .. }` with `query SRC head H offset O row R width W;`, `keys W rows N layers L;`, `values W stride S offset O;`, `output ROW head H offset O;`, `blocks CACHE index I layers L ratio R slot S topk K;`, `peers KEYS count C rows R skip S paged P;`, `select IDX row R;`, `mask EXPR;`, `softmax NAME [sink S];` and `let` scores over the builtins `s`, `scale`, `q_pos`, `k_pos` | one online softmax attention scan over a paged kv cache | `scan_attention` |

### Attention statement forms

`kernel k over N per head threads T { .. }` states a kernel that owns one head of one row, in kernel language: model sizes and tables are typed `symbol` lines, the body is `let`, `reduce sum`, `reduce max`, `when COND:` guards, `require`, plain stores and one paged kv store. It lowers to `family = "head"`, which kir builds as a `Body::Head` of typed statements (`crates/kir/src/stmt.rs`) and prints with one generic CUDA printer; the same statements run on a CPU interpreter.

| Form | Meaning |
|---|---|
| `symbol NAME: i32 \| f32 \| bool;` | a model size, flag or constant bound from the model shape; `default V` gives a value when the model has none |
| `symbol NAME: T table [pad N];` | a per layer or per pair list; `len(NAME)` is its length, `pad N` fills missing entries to N |
| `let x = EXPR;` | a per thread value over `i` (thread in the head), `row` and `grp` (the head index) |
| `when COND: let x = EXPR;` | the value is computed only where COND holds, and is zero elsewhere |
| `let s = reduce sum(EXPR);` and `reduce max` | block reduction over the head |
| `let o = at(v, J);` | the value `v` held by thread `J`, through shared memory |
| `buf[INDEX] = EXPR;` | a store, guarded by an optional `when COND:` |
| `kv_buf[paged(TABLE, BASE, LAYER, HEAD, POS)] = kv(V, SCALE, QUANT, PLANES);` | write element `i` of one head to the paged kv cache: fp8 with `SCALE` when `QUANT`, else f16 hi and lo planes |
| `require COND;` | a build time check on the model symbols |

Functions are `sin cos rsqrt abs pow min max select not mod len f32 size`. `qk_norm_rope.kir` and `kv_norm_rope.kir` are written this way: the rms norm, the frequency of each rope kind, the mrope axis, the pair rotation and the fp8 scale are all in the `.kir` text. Only the paged address (`kv_row`, `kv_scale_ptr`) and the fp8 and f16 conversion helpers stay in the CUDA library in `crates/kir/src/cuda/attention/`.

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

## Kernels made of statements

`kernel k per block (row) threads N { ... }` is a kernel that carries all of its compute. It lowers straight to `kir::ir` stages (`crates/kirlang/src/flow/`, `crates/kir/src/ir/flow.rs`), with no description in between; `crates/kir/src/cuda/ir.rs` prints them and `crates/kir/src/ir/typed.rs` runs them on the CPU. `crates/specrt/kernels/draft.kir` and `sampling.kir` are the largest examples.

| Form | Meaning |
|---|---|
| `per block (row, e: 8)` | names for up to three grid axes; `e` counts in steps of 8, `_` skips an axis that a `per block` loop takes |
| `threads N`, `threads launch`, `threads (t)` | a fixed count, the launch's count, or the launch's count with every thread named `t`; a reduction needs a fixed count |
| `param x: f32[_, n] activation read;` | a buffer with its sizes, outermost first, `_` for the open one; types `f32 f64 bf16 f16 i32 u32 u64 i8 u8` |
| `let`, `var v = ..;`, `v = ..;`, `v += ..;` | a value, a value that changes, its change |
| `view row = x[i];` | the rest of the buffer from there; `select(c, x[i], y[j])` picks one |
| `for i < n per thread { }`, `for i in a to b step s { }` | `per` spreads the axis over `block`, `warp`, `lane`, `thread` or a list of them; without it every thread runs the whole loop |
| `if c { } else { }`, `while c { }` | conditions and loops |
| `sum(i < n per thread: E)`, `max`, `min` | a fold over one axis; kir takes the scope of the join from `per`. `{ let v = ..; give E when C; }` folds only what `C` lets through |
| `let (best, at) = argmax(i < n per thread: E);` | the value and its index, the first of equal values; `argmin` too |
| `let s = reduce sum(v);` | joins a value the threads already hold |
| `scan sum(i < n per thread: E) -> y[i];` | prefix sum |
| `unroll 4` after the extent | four steps per pass, loads first; for bodies that only load and compute |
| `shared s: f32[n];`, `barrier;` | an array the block shares, and the wait before others read it |
| `atomic add h[i], v;`, `let old = atomic add ..` | `add`, `max`, `min` |
| `let v = x[i .. +4];`, `y[i .. +2] = a, b;`, `stream x[..]` | one wide access; `v[0]` picks a value |
| `& \| ^ << >> %` | whole numbers only; types never mix without a cast such as `i64(x)` |
| `fn f(v: f32, row: f32[_]) -> (f32, i32) { ... return a, b; }` | a function of statements, `per block` after the types when the whole block runs it together |

The compiler tracks which values differ by thread. A store outside a spread loop is done by one thread, and storing a value that differs there is an error, as is a barrier or reduction that only some threads reach.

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

- GPU names (`blockIdx`, `threadIdx`, `blockDim`, `gridDim`, `warp`, `lane`, `subgroup`) and target names: the target picks the launch. `warp` and `lane` are words only after `per`, in a `per block` kernel.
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
2. Other description families, partly closed: `head_rms` (all seven variants) and `seq_conv` (`conv(x[INDEX], taps, dilation, layers)` in a per element kernel; `kda_conv_q`, `kda_conv_k`, `kda_conv_v`, `mamba2_conv`, and `ple_conv` whose extent is the product `streams * hidden`) are byte identical to their TOMLs in `golden.rs`. A kernel extent is one size or a product of sizes. A per group kernel whose one store is `x[IDX] = rope(x[IDX], span, pairs|halves[, theta, angles])` (or `rope_inverse`) is `span_rope`, `x[IDX] = layer_norm(x[IDX], eps) * w[i] + b[i]` is `layernorm_segment` and `dst[row] = block_pool(rot, layers, raw_width, gate_offset, eps)` is `block_pool`; all 25 of their TOMLs are byte identical in `golden.rs`. Still open: `recurrence`, `group_norm`, `group_sum`, `group_update`, `token_hash`, `scan_attention` (a `scan` statement over KV rows with `online_softmax`) and the attention families. Each is a named parametric prim; a statement form per family, like `rms_norm` for `head_rms`, is the path.
3. Emitter hints are all source, written as annotations: `keep cuda` and `keep wgsl` (materialize), `address base`, `const ... fold` and `const ... wgsl`, `planes` (split store) and `let col = i` (index stage). None is derived yet: deriving `fold` from an identity value and `materialize` from use counts is the compiler pass work of the kir fusion issue, and removing the annotation needs the golden to show the same text. `rmsnorm`, `add_rmsnorm`, `norm_add`, `residual_add`, `logit_scale` and `dit_split` are byte identical to their TOMLs on every target in `golden.rs`.
4. Storage types are closed: `f16` and `u8` are param types (`param q: u8 activation write;`), `f16` loads through `kir_f16` (a `cvt.f32.f16`) and `stored(p)` also takes `p_dtype = f16`. `act_quant_fp8_token` is the golden for `u8`: `planes[...]` on the right of a let reads the `in_hi` and `in_lo` bf16 pair, `pack_e4m3(a, b)` stores two e4m3 bytes, and a kernel extent may divide (`la_value_dim / 2`). Packed fp4 and ggml blocks stay `stored(...)` and `scale(...)`.
5. `planes` (the bf16 hi and lo split store of a group_map).

## Module level forms

Specs, families and graphs are `.kir` modules in a block form that maps the TOML data model one to one, with the table of every TOML key against its `.kir` form, the loaders and `kirlang convert`: see [kirlang-modules.md](kirlang-modules.md).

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
