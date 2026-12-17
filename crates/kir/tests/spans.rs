use kir::Target;
use kir::target::ELEMENT_WORKGROUP;

fn element_grid(items: u64, dim: u64) -> (u64, u64) {
    let groups = items.div_ceil(ELEMENT_WORKGROUP as u64);
    (groups.min(dim), groups.div_ceil(dim))
}

fn covered(items: u64, dim: u32) -> Vec<u32> {
    let span = Target::wgpu_grid(256, 32768, dim).element_span() as u64;
    let (gx, gy) = element_grid(items, dim as u64);
    assert!(gy <= dim as u64, "{items} items need {gy} rows of a grid with dim {dim}");
    let mut hits = vec![0u32; items as usize];
    for y in 0..gy {
        for x in 0..gx * ELEMENT_WORKGROUP as u64 {
            let idx = x + y * span;
            if idx < items {
                hits[idx as usize] += 1;
            }
        }
    }
    hits
}

#[test]
fn element_span_covers_every_element_once_around_the_span() {
    for dim in [1u32, 3, 7, 16] {
        let span = dim as u64 * ELEMENT_WORKGROUP as u64;
        for items in [1, span - 1, span, span + 1, 2 * span - 1, 2 * span, 2 * span + 1, dim as u64 * span, dim as u64 * span - 1] {
            if items > dim as u64 * span {
                continue;
            }
            assert!(covered(items, dim).iter().all(|&h| h == 1), "dim {dim} items {items}");
        }
    }
}

#[test]
fn element_span_index_fits_u32_up_to_the_largest_tensor() {
    let t = Target::wgpu_baseline();
    let dim = t.max_grid_dim as u64;
    let span = t.element_span() as u64;
    assert_eq!(span, dim * ELEMENT_WORKGROUP as u64);
    for items in [span - 1, span, span + 1, 1 << 30, 1 << 31, u32::MAX as u64 - span] {
        let (gx, gy) = element_grid(items, dim);
        assert!(gy <= dim);
        let last = (gx * ELEMENT_WORKGROUP as u64 - 1) + (gy - 1) * span;
        assert!(last >= items - 1, "items {items} not reached");
        assert!(last < items + span, "items {items} overshoot {last}");
        assert!(last <= u32::MAX as u64, "items {items} wrap the u32 index at {last}");
    }
}

#[test]
fn row_span_covers_every_row_once() {
    for dim in [1u64, 3, 7] {
        for rows in [1u64, dim - 1, dim, dim + 1, dim * dim, dim * dim - 1] {
            let (gx, gy) = (rows.min(dim), rows.div_ceil(dim));
            let mut hits = vec![0u32; rows as usize];
            for y in 0..gy {
                for x in 0..gx {
                    let r = x + y * dim;
                    if r < rows {
                        hits[r as usize] += 1;
                    }
                }
            }
            assert!(hits.iter().all(|&h| h == 1), "dim {dim} rows {rows}");
        }
    }
}
