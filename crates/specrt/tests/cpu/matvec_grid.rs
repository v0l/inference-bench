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
fn no_generated_kernel_runs_a_row_matvec_in_one_block_per_row() {
    let dot = fancy_regex::Regex::new(r"for \(int (\w+) = (?:\w+ \+ )?lane; \w+ < \w+; \w+ \+= 32\) acc \+=").unwrap();
    let entry = fancy_regex::Regex::new(r"void (?:__launch_bounds__\(\d+\) )?(\w+)\(").unwrap();
    let mut seen = std::collections::BTreeSet::new();
    let mut bad = std::collections::BTreeSet::new();
    for (name, spec) in super::compile_plan::all_specs() {
        let Ok(module) = specrt::codegen::Module::generate_kv(&spec, 256, 1, &kir::Target::sm_120()) else { continue };
        let source = module.source.to_string();
        for kernel in source.split("extern \"C\"").skip(1) {
            let kname = entry.captures(kernel).unwrap().and_then(|c| c.get(1)).map_or(String::new(), |m| m.as_str().to_string());
            if !dot.is_match(kernel).unwrap() || !kernel.contains("blockIdx.y") {
                continue;
            }
            seen.insert(kname.clone());
            if !kernel.contains("blockIdx.x") && !kernel.contains("blockIdx.z") {
                bad.insert(format!("{kname} ({name})"));
            }
        }
    }
    assert!(seen.iter().any(|k| k.starts_with("hyper")), "the scan found no row matvec kernels: {seen:?}");
    assert!(bad.is_empty(), "kernels run a lane-strided matvec per row with no block split across the reduction or the outputs:\n{}", bad.into_iter().collect::<Vec<_>>().join("\n"));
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
