use kir::Target;
use kir::desc::{Description, Shape};
use std::path::PathBuf;

const MARKOV: &str = include_str!("../../specrt/specs/markov_bias.kir");
const CONFIDENCE: &str = include_str!("../../specrt/specs/confidence_head.kir");
const GATHER: &str = include_str!("../../specrt/specs/block_gather.kir");

fn golden(name: &str, actual: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/block_heads").join(name);
    if std::env::var_os("KIR_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, actual).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("missing golden {name}, run with KIR_BLESS=1"));
    assert_eq!(actual, want, "golden {name} differs");
}

fn shape() -> Shape {
    Shape::new().num("vocab", 512.0).num("markov_rank", 8.0).num("hidden", 64.0).num("tap_window", 21.0).num("tap_count", 3.0)
}

fn source(text: &str) -> String {
    let k = Description::parse(text).unwrap().build(&Target::sm_120(), &shape()).unwrap();
    kir::cuda::emit_module(&[k]).unwrap().to_string()
}

#[test]
fn the_block_gather_source_is_golden() {
    golden("block_gather_sm120.cu", &source(GATHER));
}

#[test]
fn the_block_gather_reads_the_ring_cell_the_tap_kernel_writes() {
    let src = source(GATHER);
    assert!(src.contains("tap + (((size_t)slots[row] * RING + pc % RING) * TAPS + t) * H"), "{src}");
    assert!(src.contains("const int p = pos[row];"), "{src}");
    assert!(src.contains("const int pc = p < 0 ? 0 : p;"), "a window that starts before position 0 reads cell 0, never a negative cell: {src}");
}

#[test]
fn the_markov_bias_source_is_golden() {
    golden("markov_bias_sm120.cu", &source(MARKOV));
}

#[test]
fn the_confidence_head_source_is_golden() {
    golden("confidence_head_sm120.cu", &source(CONFIDENCE));
}

#[test]
fn markov_bias_adds_head_times_the_embedding_of_the_previous_token() {
    let src = source(MARKOV);
    assert!(src.contains("const float* e = embed + (size_t)prev[row] * RANK;"), "{src}");
    assert!(src.contains("for (int row = 0; row < rows; row++)"), "every row reads the head once per block: {src}");
    assert!(src.contains("acc += hv[r] * e[r];"), "{src}");
    assert!(src.contains("biased[(size_t)row * VOCAB + v] = logits[(size_t)row * stride * VOCAB + v] + acc;"), "{src}");
}

#[test]
fn the_confidence_head_dots_the_hidden_and_the_markov_embedding_with_one_weight_row() {
    let src = source(CONFIDENCE);
    assert!(src.contains("acc += x[(size_t)row * stride * H + i] * proj[i];"), "{src}");
    assert!(src.contains("acc += e[i] * proj[H + i];"), "{src}");
    assert!(src.contains("conf[row] = total;"), "{src}");
}

#[test]
fn empty_sizes_are_refused() {
    let t = Target::sm_120();
    let e = Description::parse(MARKOV).unwrap().build(&t, &Shape::new().num("vocab", 0.0).num("markov_rank", 8.0)).unwrap_err();
    assert!(e.contains("markov_bias"), "{e}");
    let e = Description::parse(CONFIDENCE).unwrap().build(&t, &Shape::new().num("hidden", 64.0).num("markov_rank", 0.0)).unwrap_err();
    assert!(e.contains("confidence_head"), "{e}");
}
