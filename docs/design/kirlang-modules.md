# kirlang module level forms

A `.kir` file is one module: either one kernel (the `kernel NAME over ...` form of [kirlang.md](kirlang.md)) or one spec, graph or family written as a nested block. The block form maps the TOML data model one to one, so a loaded `.kir` file is equal, as data, to the TOML it replaced. `kirlang convert` writes it and checks that equality; `kir::module` reads it.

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

## Headers

| TOML | `.kir` |
|---|---|
| `name = "qwen3-0.6b"` with no `kind` (a model spec) | `spec "qwen3-0.6b" {` |
| `kind = "family"`, `name = "qwen3"` | `family qwen3 {` |
| `kind = "graph"`, `"denoiser-graph"`, `"encoder-graph"`, `"flow-head-graph"`, `"pipeline-graph"` | `graph NAME {`, `denoiser-graph NAME {`, and so on: the kind is the first word |
| `kind = "kir-kernel"` | `kir-kernel NAME {` for a description written as data, or `kernel NAME over ... {` for the text form, which lowers to the same description |

`kind` and `name` are the header, never entries. The file name is not read; the name in the header is the identity, as `name` was.

## Tables and keys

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

## Keys the compiler derives

None of the spec level keys is derived in this phase: the family and graph files carry data the engine reads, not kernel text, so the module form is a pure re-spelling and the loaded data is equal. What the text form already derives is the description of a kernel written as `kernel NAME over ...`: `family` (`compose`, `group_map`, `head_rms` from the launch shape and body), the `[[param]]` roles, `[rows]`, `[[stage]]` lists, `per_row` and tile layouts from index arithmetic, and the `[args]` symbols. In the `kir-kernel` data form these stay source. The emitter annotations (`materialize`, `fold`, `address`) are the next keys to derive; that is the fusion pass issue and needs identical goldens.

## Loading

`specrt::spec::check` and every graph, family and kernel registry call `kirlang::convert::normalize`, which turns a `.kir` module, in either form, into the TOML data model and leaves TOML text alone, so the engine has one data model and several spellings. A kernel written as real kirlang text keeps that form; a file the module form wrote is never converted over it. The embedded set (`build.rs`) is the `.kir` files in `crates/specrt/specs`, the graphs are `crates/specrt/graphs/*.kir` and the kir builtins `crates/kir/kernels/*.kir`. The specs updater lists and fetches `name.kir` (and `name.toml` for one release), and the library lists both. A TOML spec loads with a warning in this release; `TOML_SPECS_ACCEPTED` in `crates/specrt/src/spec.rs` is the switch that makes it refuse with `TOML specs are no longer read: convert this file with kirlang convert`, and it is turned off in the release after.

```
inference-bench kirlang convert [--write] FILE.toml
```

`convert` prints the `.kir` text, or with `--write` writes `FILE.kir` beside it, and fails when the converted text does not load back equal.

## Code

| File | What |
|---|---|
| `crates/kir/src/module.rs` | the block form: lexer, parser, printer |
| `crates/kirlang/src/convert.rs` | `convert`, `normalize`, `to_toml` |
| `crates/kirlang/tests/convert.rs` | every spec, graph and kernel TOML converts and loads back equal |
