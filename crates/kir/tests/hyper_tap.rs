use kir::Target;
use kir::desc::{Description, Shape};
use std::path::PathBuf;

fn golden(name: &str, actual: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/hyper_tap").join(name);
    if std::env::var_os("KIR_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, actual).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("missing golden {name}, run with KIR_BLESS=1"));
    assert_eq!(actual, want, "golden {name} differs");
}

fn tap_source() -> String {
    let text = r#"kind = "kir-kernel"
family = "hyper_tap"
name = "hyper_tap"
threads = 128

[args]
streams = 2
hidden = 64
window = 16
taps = 3

[[param]]
name = "streams"
type = "f32"
role = "activation"
access = "read"

[[param]]
name = "tap"
type = "f32"
role = "activation"
access = "write"

[[param]]
name = "pos"
type = "i32"
role = "activation"
access = "read"

[[param]]
name = "layer"
type = "i32"
role = "value"
access = "read"

[[param]]
name = "pos_step"
type = "i32"
role = "value"
access = "read"

[[param]]
name = "row_step"
type = "i32"
role = "value"
access = "read"

[[param]]
name = "slots"
type = "i32"
role = "activation"
access = "read"

[[param]]
name = "slot_base"
type = "i32"
role = "value"
access = "read"
"#;
    let kernel = Description::parse(text).unwrap().build(&Target::sm_120(), &Shape::new()).unwrap();
    kir::cuda::emit_module(&[kernel]).unwrap().to_string()
}

fn ring_cell(slot: usize, pos: usize, tap: usize, window: usize, taps: usize, hidden: usize) -> usize {
    ((slot * window + pos % window) * taps + tap) * hidden
}

fn writers(rows: usize, window: usize, row_step: usize) -> Vec<usize> {
    (0..rows).filter(|&row| !(row_step != 0 && row + window < rows)).collect()
}

#[test]
fn a_prefill_chunk_longer_than_the_ring_has_one_writer_per_ring_cell() {
    let (window, start) = (21usize, 5usize);
    for rows in [1usize, 20, 21, 22, 64, 300] {
        let cells: Vec<usize> = writers(rows, window, 1).iter().map(|&r| ring_cell(0, start + r, 0, window, 1, 1)).collect();
        let mut sorted = cells.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), cells.len(), "{rows} rows: two blocks write one ring cell");
        let last: Vec<usize> = (rows.saturating_sub(window)..rows).collect();
        assert_eq!(writers(rows, window, 1), last, "{rows} rows: the writers are the last window rows");
    }
    assert_eq!(writers(5, 21, 0), vec![0, 1, 2, 3, 4], "verify and decode rows are not thinned");
}

#[test]
fn the_tap_kernel_thins_a_long_prefill_chunk_to_its_last_window_rows() {
    let src = tap_source();
    assert!(src.contains("if (row_step != 0 && row + WINDOW < (int)gridDim.y) return;"), "{src}");
}

#[test]
fn the_tap_kernel_source_is_golden() {
    golden("hyper_tap_sm120.cu", &tap_source());
}

#[test]
fn the_tap_kernel_writes_the_stream_mean_into_the_ring_cell_of_the_reference() {
    let src = tap_source();
    assert!(src.contains("(((size_t)slot * WINDOW + p % WINDOW) * TAPS + layer) * H"));
    assert!(src.contains("acc / N"));
    assert_eq!(ring_cell(1, 17, 2, 16, 3, 64), ((16 + 1) * 3 + 2) * 64);
}
