use super::{chunk_lib, chunk_prep, chunk_scan};

pub fn body(st: super::prim::St) -> String {
    let mut o = chunk_lib::library();
    o.push('\n');
    o.push_str(&chunk_prep::body());
    o.push_str("\n\n");
    o.push_str(&chunk_lib::planes());
    o.push('\n');
    o.push_str(&chunk_scan::body(st));
    o
}
