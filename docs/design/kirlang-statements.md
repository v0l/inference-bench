# Kernels made of statements

`kernel k per block (row) threads N { ... }` is a kernel that carries all of its compute. It lowers straight to `kir::ir` stages (`crates/kirlang/src/flow/`, `crates/kir/src/ir/flow.rs`), with no description in between; `crates/kir/src/cuda/ir.rs` prints them and `crates/kir/src/ir/typed.rs` runs them on the CPU. `crates/specrt/kernels/draft.kir` and `sampling.kir` are the largest examples. The other kernel shapes are in [kirlang.md](kirlang.md).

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
| `&`, `^`, `<<`, `>>`, `%` and bitwise or | whole numbers only; types never mix without a cast such as `i64(x)` |
| `fn f(v: f32, row: f32[_]) -> (f32, i32) { ... return a, b; }` | a function of statements, `per block` after the types when the whole block runs it together |

The compiler tracks which values differ by thread. A store outside a spread loop is done by one thread, and storing a value that differs there is an error, as is a barrier or reduction that only some threads reach.
