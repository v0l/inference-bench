use specrt::kir_kernel::Registry as Kernels;
use specrt::spec::{EMBEDDED, normalize};

const NODE_TABLES: &[&str] = &["attention", "mixer", "gated_residual", "prelude", "per_layer", "inputs"];

struct Launch {
    file: &'static str,
    kernel: String,
    out: String,
    grid: Vec<String>,
}

fn node_launches() -> Vec<Launch> {
    let kernels = Kernels::embedded();
    let mut found = Vec::new();
    for (file, text) in EMBEDDED {
        let text = normalize(text).unwrap();
        let table: toml::Table = toml::from_str(&text).unwrap();
        if table.get("kind").and_then(|k| k.as_str()) == Some(kir::desc::KIND) {
            continue;
        }
        for section in NODE_TABLES {
            let nodes = table.get(*section).and_then(|s| s.get("node")).and_then(|n| n.as_array());
            for node in nodes.into_iter().flatten() {
                let (Some(kernel), Some(grid)) = (node.get("kernel").and_then(|k| k.as_str()), node.get("grid").and_then(|g| g.as_array())) else { continue };
                let Some(d) = kernels.get(kernel).filter(|d| d.family == "head_matvec" && d.args.get("w_inner").is_some_and(|v| v.to_string() == "1")) else { continue };
                let out = d.args.get("out").map(|v| v.to_string().trim_matches('"').to_string()).unwrap_or_default();
                let grid = grid.iter().filter_map(|g| g.as_str().map(String::from)).collect();
                found.push(Launch { file, kernel: kernel.to_string(), out, grid });
            }
        }
    }
    found
}

fn one_warp_rows(out: &str) -> bool {
    out.parse::<u32>().is_ok_and(|n| n <= 1)
}

#[test]
fn no_head_matvec_node_launches_one_block_per_row_when_its_output_exceeds_one_warp() {
    let launches = node_launches();
    assert!(launches.iter().any(|l| l.kernel == "dsa_q_b"), "the scan found no head_matvec nodes");
    let bad: Vec<String> = launches
        .iter()
        .filter(|l| l.grid.len() == 2 && l.grid[0] == "1" && l.grid[1] == "rows" && !one_warp_rows(&l.out))
        .map(|l| format!("{} kernel {} output dim {}", l.file, l.kernel, l.out))
        .collect();
    assert!(bad.is_empty(), "row kernels launched with grid [1, rows] and no output axis:\n{}", bad.join("\n"));
}
