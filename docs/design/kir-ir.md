# kir IR: one block-level IR down to the mainloop

Plan for #1587 and its slices (#1590 to #1593, #1615). Slices 2 (#1590), 3 (#1591), 4 (#1592) and 5 (#1593) are built: `crates/kir/src/ir/` holds the types of section 2, the CPU interpreter, the GEMV and GEMM lowering rules, the `Recompute` attach of the fuse pass and the `stage`, `pipeline`, `fragment` and `reduce` passes, and `crates/specrt/src/fusion.rs` decides every edge by the footprints of section 3; section 8 says what is built and what each later slice adds. Names in sections 3 to 5 that section 8 does not list as built are planned. Today's plan passes, fusion engine and kernel slots are in [kir-compiler.md](kir-compiler.md), the GEMM families in [gemm.md](gemm.md).

The target, in the user's words: a basic config driven kernel shape goes in, and the compiler produces the compiled kernel with all the fusing and optimisation, like C source to ASM. Every fused kernel is the output of passes over one IR. There is no library kernel per fusion and no builder per family.

## 1. Where kir is today

| Piece | What it is | Why it is not yet a compiler |
|---|---|---|
| `Compose`, `Scan` (`crates/kir/src/compose.rs`, `scan.rs`) | stage lists (`TileLoad`, `BlockSum`, `Gather`, `Scatter`, `TileStore`) over `Expr` trees and `Layout`s | already IR; fusing two is joining stage lists. No K loop, no fragments, one row schedule (`Rows`) |
| `Heavy` (`crates/kir/src/heavy.rs`) | a `Family` enum, a `Problem`, an optional `Tile`, and prologue and epilogue stage lists | the mainloop is opaque: `Heavy::build` calls one builder per family. `Heavy::lower` matches the epilogue against four spelt epilogues (`spelled`) and the prologue against one (`norm_prologue`), and refuses anything else |
| GEMV (`crates/kir/src/gemv.rs`, `linear_w`, `linear_norm`, `gate_up_act_norm` in `crates/kir/src/cuda/prelude.cu`) | wrappers around three C++ templates, one per fusion | each fusion is a template; the decoder structs (`DecBf16`, `DecQ8`, `DecFp8`, `DecFp4`) carry both the mainloop atom and tiling facts (`WARPS`, `PAIR`, `STRIDE`) |
| Tile GEMM (`crates/kir/src/cuda/gemm/core.rs`, `gemm_tc`) | text assembled from `prim::` pieces (`cp_async_stage`, `pipeline_prologue`, `mma_tile`), parameters as template arguments | the structure (stages, K loop, epilogue switch on `EPI`) is fixed in the text, so pipelining and TMA (#1162) mean a new builder |
| Fusion legality (`crates/specrt/src/fusion.rs`) | footprint inclusion per edge over unit index maps and the group's grid binding (section 3) | the maps are per column over a unit signature, not stages of one `kir::ir::Kernel`; the fused groups the dry run finds beyond what the passes emit still run as separate kernels |
| Fused ops (`crates/specrt/src/compile.rs`, slice 5) | `Op::Fused`: the member ops of a group and the kernel the passes emitted for it, with its parameter list | the emitted kernels still lower through the GEMV and allreduce templates; the IR emits text from slice 6 on |

## 2. The IR

One `kir::ir::Kernel` per launch. It has axes, buffers, a grid binding and a body of stages. A stage reads and writes buffers through index maps over its iteration space.

### 2.1 Axes

An axis is a named extent bound from the model config or the launch: `n`, `k`, `tokens`, `heads`, `head_dim`, `context`. Extents are `Expr`s over spec constants, so a kernel shape in a spec block names axes, not numbers. Each axis carries what the passes need to know about it: extent (static or launch time), divisibility facts (`k % 256 == 0`), and alignment of its unit stride in bytes.

### 2.2 Buffers and layouts

| Buffer | Lives in | Layout |
|---|---|---|
| global tensor (weights, activations, caches) | device memory | `kir::layout::Layout` over its logical coords, with the storage form (f32, bf16 planes, fp8 or fp4 with scales, paged) |
| staged | shared memory, created by a pass | a `Layout` chosen by the staging pass (swizzle, padding) |
| fragment | registers, created by a pass | a thread value layout (CuTe's TV layout): which lane holds which element |
| scalar | registers | none |

`Layout` already has shape, stride, `compose` and `coalesce`. The IR adds `divide` (CuTe's logical divide: split a mode into tile and rest) and `partition` (map a tile onto threads), so tiling and fragment assignment are layout algebra rather than text.

### 2.3 Stages

| Stage | Meaning | Today's equivalent |
|---|---|---|
| `Loop { axis, range, step, body, schedule }` | a loop over one axis; `schedule` is `Serial`, `Unroll(n)`, `Pipelined { depth }` | the K loop in `gemm_tc`, the row loop in `linear_w` |
| `Load { dst, src, map, via }` | read a tile; `via` is `Plain`, `Stream` (L1 no allocate), `CpAsync { bytes }`, `Tma { box }` | `TileLoad`, `cp_async_stage`, `load_stream` |
| `Decode { dst, src, format }` | weight bytes to values (bf16, q8, fp8 block, fp4 with group scales, ggml blocks), from the dequant descriptions | the `Dec*` structs and `kir::dequant` |
| `Dot { acc, a, b, atom }` | accumulate over the loop's reduction axis; `atom` is `Fma`, `Mma(m16n8k16 bf16)`, `Mma(m16n8k32 e4m3)`, `BlockScaledMma(mxf4nvf4)`; fragments come from the operand layouts | `dot_bf16`, `mma_tile`, `mma_fp4_tile` |
| `Reduce { dst, expr, over, scope, op }` | sum or max over an axis at `Warp`, `Block` or `Grid` scope | `BlockSum`, `warp_sum`, `block_reduce`, split K reduce |
| `Map { dst, expr }` | pointwise `Expr` | `Epilogue` stage |
| `Store { dst, value, map, form }` | write a tile, with the target form (f32, split hi and lo planes, fp8 or fp4 quant) | `TileStore`, `SplitStore`, `split_store2` |
| `Gather`, `Scatter`, `Lookup` | indexed access (embeddings, paged KV, MoE routes) | the `Compose` stages of the same name |
| `Barrier { scope }` | `Block` (`__syncthreads`), `Grid` (only as a launch split or a cooperative grid sync) | `__syncthreads`, a second launch |

The atoms are the only leaves: one lane's decode and dot over a K slice, one mma instruction, one async copy. The IR does not look inside an atom, the way CuTe treats `MMA_Atom` and `Copy_Atom`. Everything above the atoms (loops, staging, ownership, reductions, prologues, epilogues, the grid) is IR that passes rewrite.

### 2.4 Index maps

Every buffer access in a stage carries an index map: a quasi affine function (`+`, `*` by constants, `/` and `%` by constants) from the stage's iteration coords to the buffer's logical coords. The `Layout` then maps logical coords to an offset. Two levels on purpose: the map says what element is read, the layout says where it lives, so a pass can change one without the other.

Examples, with the iteration space of a qkv projection epilogue `(t, c)` for token `t` and column `c`:

| Stage | Reads | Writes |
|---|---|---|
| qkv `Dot` epilogue | `acc(t, c)` | `qkv(t, c)` |
| rope | `qkv(t, c)`, `qkv(t, head(c) * hd + (c % hd + hd / 2) % hd)`, `cos(pos(t), c % hd / 2)` | `qkv(t, c)` |
| kv write, `c` in `[h * hd, (h + 2 g) * hd)` | `qkv(t, c)` | `cache(page(t), slot(t), (c - h * hd) / hd, c % hd)` |

The three stages have different column counts (the kv write covers `2 g hd` of `(h + 2 g) hd` columns) and a different destination layout; today's engine refuses part of this chain (`Readers`, cause A). With index maps it is one question per edge, below.

### 2.5 Grid binding and ownership

A kernel binds axes to the grid (`blockIdx`), to warps and to lanes, by dividing their layouts. From the binding, the footprint `F(v, b)` of block `b` on value `v` is computable: the set of `v`'s coords that block writes. For a stage that reads `v`, `R(v, b)` is the set block `b` reads. Today's `Owner::Tile { cols }`, `Owner::Flat` and `Owner::Split` are three special cases of this footprint.

### 2.6 A GEMV in the IR

`q_proj` with the norm prologue as `kir::ir::Kernel::describe` prints it (`crates/kir/tests/golden/ir/q_proj_norm.txt`, fp8 weights, shown without the buffer lines):

```
kernel q_proj_norm  axes n=4096 k=5120 out=4096  grid(blk: ceil(n / 8))  block(warp: 8, lane: 32)
  map total_part = 0
  loop c = thread .. k step threads  thread, owner thread
    load v = x[c]
    map total_part = total_part + v * v
  reduce total = sum(total_part)  scope block
  map inv = rsqrt(total / k + eps)
  loop c = thread .. k step threads  thread, owner thread
    load xv = x[c]
    load w = nw[c]
    map y = w * (xv * inv)
    store xs[c] = y  f32
  barrier block
  loop row = blk * 8 + warp .. n step grid * 8  serial, owner warp
    loop j = 0 .. 1 step 1  unroll 1, owner warp
      map acc = 0
      loop kk = lane * 16 .. k step 512  unroll 2, owner lane
        decode wv = fp8/128(w[row + j, kk .. +16], s[row + j, kk / 128])
        dot acc += wv . xs[kk .. +16]  atom fma
      reduce acc = sum(acc)  scope warp
      store frag[row + j] = acc  f32, lane 0
    loop i = row .. row + 1 step 1  unroll 1, owner warp
      load acc = frag[i]
      store out[i] = acc  f32, lane 0
```

Everything up to the barrier is `heavy::norm_prologue` lifted by `ir::lift::light` and put in front by `ir::fuse::recompute`; the loop nest is what `linear_w` does. The `j` loop holds the rows one warp owns, the `i` loop is the epilogue over the output axis `out`.

## 3. Fusion by index maps

For an edge where a producer `P` writes `v` and a consumer `C` reads it, with the consumer's tiling `b` and the producer's tiling `a`:

| Decision | When | Cost | Today |
|---|---|---|---|
| `InTile` | there is an alignment of the two tilings with `R_C(v, b) ⊆ F_P(v, a(b))` for every `b`: the consumer's block reads only what its own producer block wrote | saving: launch plus the round trip of `v`; `v` stays in registers or shared memory | `Epilogue`, `Light` |
| `Recompute` | `R_C(v, b)` needs more than one producer block, but `P` is light and cheap to redo per consumer block | `(blocks - 1) x` the producer's input bytes times `reread_rate` | `Prologue`, and its reread penalty |
| `GridBarrier` | `R_C(v, b)` depends on every producer block (a grid reduction, a whole row reduce over a column split) | two launches, or one cooperative launch with a grid sync where the target has it and the cost model says so | `GridBarrier`, `Barrier` |
| `Split` | none of the above, or the fused kernel is over the slot budget | none | not fused |

Tile negotiation: when inclusion fails only because the consumer needs a coarser tile (rope needs a whole head, a row norm needs the whole row), the pass tries the producer tilings that `gemm::select` lists for that shape with the tile rounded to the needed multiple, and keeps the cheapest that fits the budget. A GEMV epilogue of rope needs a block that owns `hd` columns: 16 warps of 8 rows at `hd = 128`. That is a cost decision, not a refusal.

This replaces the three refusals:

| Refusal | Is now |
|---|---|
| `Rows` | footprint inclusion on the row axis: a consumer reading `context` rows of a `tokens` row value is not `InTile`; it is `GridBarrier` or `Split` by the same rule as columns |
| `Ownership { owned, row }` | footprint inclusion on the column axis, with tile negotiation instead of a fixed `owned` |
| `TwoHeavy` | two `Dot` stages fuse `InTile` when the second's reduction axis is covered by the first's block footprint (attention's `QK` then `PV`, a small `n` GEMV feeding a GEMV); otherwise `Split`, with the inclusion that failed as the reason |
| `Readers` for a held value | not a legality question: a value with readers outside the group keeps its `Store` as a side output, and the saving loses only that store |

The order dependence of gap causes A, B and C in [kir-compiler.md](kir-compiler.md) shrinks because legality becomes a property of the final group's tilings, not of the merge path: a merge that is legal in one order is legal in the other.

## 4. Pass list

Ordered. Each pass reads and returns `kir::ir::Kernel`s and follows the pass contract of [kir-compiler.md](kir-compiler.md): it changes how a kernel runs, never what it computes.

| # | Pass | Does | Replaces |
|---|---|---|---|
| 1 | `lift` | plan op plus spec block to one IR kernel, through a lowering rule per op class (section 5) | `Heavy::lift`, `lift_gemv`, the family builders |
| 2 | `fuse` | the engine of [kir-compiler.md](kir-compiler.md) over IR kernels, with section 3 legality; a merge concatenates stage lists and rebinds names (`Heavy::attach`, `rename`) | `Rows`, `Ownership`, `TwoHeavy`, `Fit::Kernel` |
| 3 | `fill` | fold constant writes (`Heavy::fill`, `fold_zero`) | the same |
| 4 | `tile` | bind axes to grid, warps and lanes from `gemm::select` geometry (tile, splits, rows per warp); split K becomes a `Grid` reduce, then `GridBarrier` | `MmaShape`, `BatchShape`, `SwapShape`, `gemv_geometry` as fixed per family |
| 5 | `slot_fit` | threads, shared memory and registers from the bound kernel; over budget goes back to `fuse` as a `Split` and the merge rounds run again | `Heavy::budget`, `split_over_budget` (fixes cause C) |
| 6 | `stage` | promote a reused global operand to shared memory, pick the swizzle and the copy (`CpAsync` from `Feature::CpAsync`, `Tma` from a TMA feature) | `cp_async_stage`, `swz` |
| 7 | `pipeline` | turn a K loop with staged loads into `Pipelined { depth }` (multi buffer, `cp_async_wait`), depth from shared memory; then warp specialisation, producer warps issuing TMA and consumer warps on the mma (#1162) | `pipeline_prologue`, `mainloop_head`, `fp4_stages` |
| 8 | `fragment` | lower `Dot` to an atom by target features (`Mma16816`, `Fp8Mma`, `BlockScaledFp4`, else `Fma`), with ldmatrix where the layout allows | `mma_tile`, `LDSM`, `frag` |
| 9 | `vectorise` | widen loads and stores along a unit stride axis to 64 or 128 bits when the layout proves alignment and the extent divides (#1161) | 32-bit loads in the norm and elementwise kernels |
| 10 | `reduce` | lower `Reduce` by scope: warp shuffles, a block tree through shared memory, a grid reduce as a second launch | `warp_sum`, `block_reduce`, `*_reduce` kernels |
| 11 | `emit` | CUDA or WGSL text per `Dialect`; atoms emit as prim calls | `emit_gemm`, `GemvKernel::emit`, `Compose::emit_cuda` |

Passes 1 to 5 exist today in some form; 6 to 10 are the new ones. A pass that cannot apply leaves the kernel as it was, so a new target gets a working kernel first and a fast one later.

### `vectorise` today

It runs on `Compose` stage lists in `crates/kir/src/compose.rs` (`Compose::vector`, `vector_pass`), CUDA only. The hand bodies `RmsNorm`, `AddRmsNorm`, `NormAdd`, `GatedActivation`, `Add` and `Pointwise` lower to their compose descriptions first (`kir::desc::lowered`), so they go through it too.

| Rule | What it means |
|---|---|
| lane map | every `tile_load` and `tile_store` is f32 and its tile layout maps the column `i` to `a * i + c` with `c < a` (no tile is `a = 1`); stores need `a = 1`; a gather, lookup, scatter or split store leaves the kernel scalar |
| lanes | `4 / max(a)`, else `2 / max(a)`, and it must divide the width; so a norm row takes 4 lanes (`float4`), the gate and up pair map `(2 i, 2 i + 1)` takes 2 lanes (one `float4` load of two pairs, one `float2` store) |
| grid rows | a grid kernel is vectorised only when some access has `a > 1`: plain grid elementwise kernels (`residual_add`, `logit_scale`) stay scalar, measured no faster with `float2` or `float4` at the runtime's fixed grid |
| row in registers | a buffer a pass loads or stores and a later pass loads again (`sum` in `add_rmsnorm`, `delta` in `norm_add`, `x` in `rmsnorm`) is kept in a register array `kr_<name>[rounds][floats]`, `rounds = ceil(WIDTH / lanes / threads)`; the first pass fills it, later passes read it instead of global memory. `slot_fit` refuses a row whose slots exceed the registers per thread at the launch width (`65536 / threads`, capped at 255, less 32), and the buffer then reloads from memory. Bits are unchanged. Warm on GPU1, 1024 threads, f32 (`time_the_norm_kernels_warm`): `add_rmsnorm` 5120 x 1 row 3.16 to 2.84 us, x 64 3.66 to 3.35, x 512 10.89 to 9.46; 2560 x 512 6.99 to 6.12; `norm_add` 5120 x 512 9.66 to 8.33 |
| alignment | one runtime guard per kernel, `aligned`, tests every row pointer the vector loops touch against the vector width; the `else` branch is the scalar loop, so a misaligned row is still correct |
| order | each lane computes the same expression per element as the scalar loop; a `block_sum` pass sums the lanes of a thread in order, and the unaligned branch sums in that same order, so both branches give the same bits. The order differs from the old one thread per column loop by a few ulp of the sum of squares (`vectorise.rs` measures at most 5 ulp); `load_normed` in the norm GEMV prologue uses the same 4 lane order so the fused norm GEMVs stay bit identical to `rmsnorm` then the GEMV |

Tests: `crates/kir/tests/compose.rs` (the emitted shapes), the goldens `rmsnorm_*.cu` and `swiglu_*.cu`, and `crates/specrt/tests/vectorise.rs` (the reorder in ulp on the CPU; on GPU1 both branches bit identical and within 2e-7 of an f64 reference). The static dump (`kernel_static.rs`) shows `LDG.E.128` and `STG.E.128` in `rmsnorm` and `add_rmsnorm`, `LDG.E.128` and `STG.E.64` in `swiglu`.

## 5. Builders become lowering rules

A lowering rule maps an op class to IR. It is generic over the axes; the per weight format part is a `Decode` stage and an atom, both from descriptions.

| Today | Lowering rule |
|---|---|
| `Family::Gemv` (`linear_w`), `Gemv::Norm`, `Gemv::GateUpAct` | rows over warps, K over lanes, `Decode` plus `Fma` dot, warp `Reduce`, epilogue stages. The norm is `norm_prologue` attached by `fuse` as `Recompute`; gate and up are an epilogue reading the pair map `(2 r, 2 r + 1)` |
| `Family::GgmlGemv` (`gemv_ggv`) | the same rule with a `ggml` `Decode` and the planes load (`ggv_load_x`) as a staged `Load` of hi plus lo |
| `Family::Fp4Gemv`, `HeadNormFp4` | the same rule with the fp4 `Decode` and the transposed `x` layout (`fp4_t`) as the staged buffer's layout |
| `Family::Tile` (`gemm_tc`) | grid over `(m, n)` tiles, K loop, `Load` of activations and weights, `Decode` in the load, `Dot` with an mma atom, epilogue stages; `stage`, `pipeline` and `fragment` produce today's cp.async, multi stage, ldmatrix mainloop |
| `Family::Fp8Act`, `Family::Fp4Act` | the tile rule with quantised activation operands and the `e4m3` or block scaled atom; the per token scale is an epilogue `Map` |
| `Family::Batch`, `GgmlBatch`, `BatchReduce` | weights on M, tokens on N, split K bound to a grid axis, then a `Grid` reduce, which `reduce` lowers to the reduce launch that applies the epilogue |
| `Family::Swap` | the batch rule with the weight as the mma A operand loaded straight to fragments (`via: Stream`, no staging) |
| `Compose`, `Scan` | already stage lists; they become IR kernels with no K loop, so they fuse with heavy kernels through the same pass |
| `Dec*` structs | `Decode` descriptions per weight format plus the atom that reads them |

## 6. What others do, and what kir takes

| System | What it does | Taken | Not taken |
|---|---|---|---|
| Mirage (arXiv 2405.05751, mirage-project/mirage) | one graph at kernel, block and thread level (the μGraph); each block op has input and output maps from block and loop coords to tensor tiles and a for loop dimension; superoptimisation search over μGraphs, checked by probabilistic equivalence (random inputs over finite fields); the persistent megakernel work (MPK) runs a whole model as one launch | the block level graph with explicit loop axes and per op maps (sections 2.3 to 2.5); equivalence checking as a test: a CPU interpreter of `kir::ir` run on random small inputs before and after every pass | search over μGraphs at load time; the megakernel, until `GridBarrier` costs show it pays |
| Halide, TVM (TensorIR, Ansor, MetaSchedule) | the algorithm apart from the schedule; schedule primitives split, reorder, tile, `compute_at`, `store_at`, vectorise, unroll, bind to threads; TensorIR blocks with iterator bindings and `tensorize` onto hardware intrinsics; learned cost models for auto scheduling | the spec is the algorithm and the passes are the schedule; `compute_at` is the `InTile` or `Recompute` choice; `tensorize` is the `fragment` pass; iterator bindings are the grid binding | learned cost models; the measured `gemm_select` stays the tuner |
| Triton | programs at block level (`tl.load` with masks, `tl.dot`); the compiler picks layouts (blocked, mma, shared with swizzle), coalesces, pipelines by `num_stages`, uses async copies and TMA, and on Hopper and Blackwell warp specialises | the block as the unit of the IR; masks from axis extents; layout assignment, pipelining and warp specialisation as passes rather than kernel text | the Python front end and the MLIR dependency |
| CUTLASS CuTe | layouts as shape and stride with an algebra (composition, complement, logical divide, product); `TiledMMA` and `TiledCopy` built from atoms; tensors partitioned onto threads by TV layouts | `kir::layout::Layout` already follows CuTe; add divide and partition; atoms as the IR's leaves | template metaprogramming; kir builds kernel text from data |
| luminal (luminal-ai/luminal) | 15 primitive ops (`Log2`, `Exp2`, `Sin`, `Sqrt`, `Recip`, `Add`, `Mul`, `Mod`, `LessThan`, `SumReduce`, `MaxReduce`, `Iota`, `Gather`, `Scatter`, `Cast`) on a static graph; egglog rewrites choose kernels, fusions, layouts and schedules that are equal to the definition; search autotuned on sample inputs | a small primitive set is enough: `Expr` plus `Reduce`, `Gather` and `Scatter` cover it; rewrites justified by equality, checked by the interpreter | search on every load; kir keeps the greedy engine with the exhaustive test as its bound |

## 7. Gates

Every slice keeps the CPU gates green: `no_arch_names`, `codegen`, `golden`, `spec`, `linear_unchanged` in `crates/specrt/tests/`, and the kir goldens in `crates/kir/tests/golden/`. A slice that changes emitted text proves it one of two ways:

1. Byte identical: the module text of every fixture equals today's, by `source_dump` (`SOURCE_DUMP=<dir>`) before and after, and the goldens are unchanged.
2. Logits identical: when text must change (an atom replaces a template body), the tiny fixtures' logits are bitwise equal on GPU1 (`~/.agents/bin/gpu-run 1 --min-free 2000 --`), the goldens are re-blessed once with the diff in the commit, and the 27B logits are checked in a supervisor window.

The CPU interpreter of `kir::ir` is a gate from slice 2 on: every pass is run over the fixture kernels at small extents on random inputs and the outputs must match before and after the pass.

## 8. Slices

### What slice 2 built

| Piece | Where | What it does |
|---|---|---|
| types | `crates/kir/src/ir/mod.rs` | `Kernel` (axes with `Expr` extents, consts, buffers, `Grid`, body), `Buffer` with `Space` (`Global`, `Staged`, `Fragment`, `Scalar`), `Layout` and `Form`; `Stage` with every variant of section 2.3; `Ix`, the quasi affine index map per `Access`; `Kernel::describe` |
| layout algebra | `crates/kir/src/layout.rs` | `Layout::divide` (tile and rest per mode), `Layout::partition` (threads by values per thread), `Layout::at` |
| typed stages | `crates/kir/src/ir/flow.rs`, `value.rs`, `typed.rs`, `crates/kir/src/cuda/ir.rs` | `Bind`, `Set`, `View`, `If`, `While`, `Atomic`, `Arg`, `Scan`, `Pack`, `Call` and `Return` over typed expressions: the builder with its per thread rules, fold fusion and unrolling, the CPU interpreter, and the one printer from `Vec<Stage>` to CUDA. kirlang's `per block` kernels and `nest` bodies go through it |
| interpreter | `crates/kir/src/ir/interp.rs` | runs a kernel on the CPU block by block, thread by thread, with warp and block reduces, the bf16, q8, fp8 and fp4 decodes and the `gated` and `mapped` functions; `put` and `get` go through the buffer layouts |
| light lift | `crates/kir/src/ir/lift.rs` | `light` turns a row stage list (`TileLoad`, `Epilogue`, `BlockSum`, `TileStore`) into an IR kernel over `k`; `columns` turns an epilogue stage list into per column stages, a `Tile` becoming an index map (the act pair map `(2 i, 2 i + 1)`) |
| GEMV rule | `crates/kir/src/ir/gemv.rs` | `Rule::for_family` for `Family::Gemv` (bf16, q8, fp8), `GgmlGemv` (planes staged through `xs`) and `Fp4Gemv` (the transposed `fp4_t` layout of `x` and of the act output); `lower` emits rows over warps, K over lanes, `Decode` plus `Dot` atom `Fma`, a warp `Reduce`, the store to the fragment and the epilogue loop over `out` |
| fuse | `crates/kir/src/ir/fuse.rs` | `decide` returns `InTile`, `Recompute { blocks, reread_bytes }` or `Split(reason)` for a light producer of a staged row read whole by every consumer block; `recompute` puts the producer in front with a block barrier and turns the read buffer into a staged one |
| heavy | `crates/kir/src/heavy.rs` | `Heavy::ir`; `lift_gemv`, `lift_fp4` and the `GgmlGemv` lift build the IR; `lower_gemv`, `lower_fp4` and the `GgmlGemv` lowering pick the template (`linear_w`, `linear_norm`, `gate_up_act_norm`, `gemv_ggv`, `head_norm_f4`) whose IR equals the kernel's; `Heavy::recompute` is the prologue attach, called by `gemm::normed` and by `attach(Slot::Prologue)` for the GEMV families |

The gate is `crates/kir/tests/ir.rs`: every GEMV family at `n = 48`, `k = 512` (and `n = 41` for a partial fp4 block), with and without the norm prologue and the act epilogue, against a plain CPU GEMV, and the normed kernel against the bare kernel run on the prologue's output. Emission still goes through the templates, so the goldens and every fixture module text are byte identical to before.

### What slice 3 built

| Piece | Where | What it does |
|---|---|---|
| grid binding | `fusion::Geometry` | `cols` per block, `serial` split K partials, `flat` for the flat split reduce; `Geometry::owner` derives `Owner::{Tile, Flat, Split}` |
| index maps | `fusion::Map`, `Unit::column_maps` | per output column range: the read coords as `kir::ir::Ix` over `c`, the span each read covers, the output, its column map and row map; `Lower::rope` sets the head pair map, the qk norm head window and the kv cache page and slot map, other units get a map from their widths |
| footprints | `Engine::footprints`, `light_footprint` | walk the group from its binding; per value the block of each column (a window, an explicit assignment, a split partial, scattered); per edge `Edge::{InTile, Recompute, GridBarrier}`; a failed inclusion is `Reason::Footprint` with the dim, the window needed and the window owned |
| negotiation | `Engine::negotiate`, `gemm::tilings`, `kir::gemm::tilings` | on a width failure, the producer tilings of the same path cheapest first by `estimate`, within the budget; the extra time is a penalty |
| memo | `Engine::tilings` | the tiling and edges of a group, keyed by its units, so the exhaustive search and greedy share one answer per group |

The gates are `fusion_plan.rs` (cause A groups on decode and prefill, the worst merge order, NeoX rope on a narrow tile, two GEMVs, a whole row norm priced not refused), the unit tests in `fusion.rs` (head pair map with negotiation, scattered cache write, split partial into a row norm, derived owner), and `fusion_exhaustive.rs` (no cause A row left). Every compiled plan (single step, prefill, decode and verify, with and without `[tp]`, sm_120 and sm_80) is identical to before.

### What slice 4 built

| Piece | Where | What it does |
|---|---|---|
| types | `crates/kir/src/ir/mod.rs` | `Stage::When` (a guard `lhs < rhs`) and `Stage::Let` (an index binding), `Ix::Quot` and `Ix::Min` (a runtime divisor, a clamp), `Grid::rest` (more grid axes: the m tile, the split), `Buffer::swizzle`, `Buffer::ring` (a staged buffer per pipeline slot), `Buffer::inside` (staged inside another buffer's row padding), `Region` (the rows and K slice of a global operand one block reads per K tile), `Hints` (the rule's wanted depth and copy) |
| GEMM rule | `crates/kir/src/ir/gemm.rs` | `tile_rule` (`Family::Tile` over bf16, q8, fp8, ggml and fp4 `f4w`, split planes, token major, and the WGSL dequant tile), `fp8_act_rule`, `fp4_act_rule` (cp.async and TMA), `batch_rule` (`Batch`, `GgmlBatch`, `BatchReduce`: weights on M, tokens on N, split K bound to the `split` grid axis, then a `Grid` reduce), `swap_rule` (the batch rule with the weight read straight to registers, `Feed::Streamed`). `lower` emits the accumulator zero, the K loop over k tiles with the `Decode` plus `Dot` per thread and 16 wide K slice, the global scale, and the epilogue over the block's output cells with row and column guards |
| `stage` | `crates/kir/src/ir/pass.rs` | each `Region` becomes a staged buffer: rows by K tile, with a 128 bit swizzle when the operand form and the atom allow ldmatrix, a 16 byte row pad otherwise, the fp4 weight scales inside that pad; copies are `CpAsync` of 16 bytes (or the row when shorter) on `Feature::CpAsync`, `Tma` boxes on `Feature::Tma` when the rule asks, with two mbarriers and the 1024 byte TMA alignment; a TMA scale region widens to a 32 byte box that covers several K tiles, is copied only on the K tiles that start a box, and gets its own `sfull` and `sempty` mbarriers; a ggml weight decodes in the load (`decode_in_load`); reads of the operand move to the staged buffer through the region's row map |
| `pipeline` | same | the K loop becomes `Pipelined { depth }`: the copies issue `depth - 1` tiles ahead into a ring of `depth` slots; depth is the rule's wanted depth capped by shared memory, today's `fp4_stages` and wide bf16 rules; with TMA, one elected thread of a producer warpgroup issues the copies and the consumer warps run the mma; the wide scale buffers ring separately with `scale_slots(depth, bk, span)` slots (2 for 3 to 5 stages of the 27B tiles), indexed by `k / span`, and the depth is the deepest whose data and scale rings fit together |
| `fragment` | same | `Dot` takes the atom for the operand forms and target features (`Mma16816`, `MmaE4m3`, `BlockScaledFp4`, else `Fma`); swizzled operands load `via: Ldmatrix` |
| `reduce` | same | a `Grid` reduce becomes a partial store per split (`part`), the epilogue when there is one split, and a second kernel that sums the splits and applies the epilogue (`BATCH_REDUCE_BLOCK` threads); a `Block` reduce gets its shared scratch |
| builders | `crates/kir/src/gemm.rs` | every family builder reads threads, shared memory, k tile and stages from the lowered and passed kernel (`ir::gemm::geometry`, memoised per rule shape); the old formulas are gone |
| heavy | `crates/kir/src/heavy.rs` | `Heavy::ir_for(target)` for the tile families; `Heavy::lower` spells their epilogue on the IR; a norm prologue on `Tile` is `ir::fuse::recompute` over the operand's row region (each block normalises its own rows into a staged buffer), priced in `Heavy::budget` |

The gate is `crates/kir/tests/ir_gemm.rs`: each rule at small extents (n 64, k 128 to 512, 19 rows, 1 or 3 splits) against a plain CPU GEMM after the rule and after each pass, the tile norm prologue against the GEMM of the normed rows, the mainloop geometry independent of the columns and the epilogue, and the pass outputs that give today's mainloops (bf16 ldmatrix swizzle, fp8 padded rows, fp4 scales in the pad, the 3 stage TMA ring at 384 threads, swap without shared memory, the batch reduce launch). Emission still goes through the templates: every golden under `crates/kir/tests/golden/gemm/` and every fixture module text (`source_dump`, 330 files) are byte identical to before. The CUDA text of a normed tile GEMM and the TMA and warp specialised variants beyond today's `_f4a_tma` wait for the emitted kernels of #1593.

### Slice table

| Slice | Issue | Scope | Kept when |
|---|---|---|---|
| 2 | #1590 | `kir::ir` types (axes, buffers, stages, index maps, grid binding), `describe`, the CPU interpreter; the GEMV lowering rule for `Family::Gemv`, `GgmlGemv`, `Fp4Gemv` and `HeadNormFp4`; `norm_prologue` attached by `fuse` as `Recompute`; emission through today's prim templates | every GEMV and fp4 GEMV golden and every fixture module text byte identical; interpreter equal to a CPU reference GEMV |
| 3 | #1591 | footprints and section 3 decisions in `fusion.rs` replacing `Rows`, `Ownership`, `TwoHeavy`; tile negotiation; the held value as a side output | the dense fixtures keep today's groups; qkv plus rope plus kv write fuse on the prefill plans (#1386); cause A rows of the gap table drop; logits identical |
| 4 | #1592 | the tile rule for `Family::Tile` (bf16, q8, fp8, ggml, NVFP4 `f4w`), `Fp8Act`, `Fp4Act`, the batch and swap rules; the `stage`, `pipeline`, `fragment` and `reduce` passes, with the TMA copy and the producer warpgroup in `stage` and `pipeline` (#1162); builders read their geometry from the passes; the tile norm prologue as a staged `Recompute` | built: tile GEMM goldens and fixture module texts byte identical; the passes reproduce today's `_f4a_tma` (3 stages, 384 threads), so no new TMA variant enters the measured select |
| 5 | #1593 | built: `Op::Gemv { norm }`, `Op::AllReduceNorm`, `Op::GemvStore` and `Fit::Kernel` are gone; the fuse pass emits each group through `prologue_attach`, `epilogue_attach`, `epilogue_fill`, the slot budget or the allreduce norm mode, and the plan carries `Op::Fused` with the member ops and the emitted kernel and parameter list per layer; the runtime launches by that list | module text of every fixture byte identical (`source_dump`), logits bitwise identical on every tiny fixture on GPU1, launch counts per decode step unchanged; the 27B logits in a supervisor window |
| 6 | #1615 | the `vectorise` pass (#1161) on the norm, add_rmsnorm and elementwise kernels | elementwise logits identical, norm order kept or the ulp change documented; goldens reblessed; `kernel_vs.sh` rows measured |
