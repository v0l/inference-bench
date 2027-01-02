use crate::{Access, BlockSum, Body, Kernel, Language, MSL_SIMD_WIDTH};

pub fn emit_kernel(k: &Kernel) -> Result<String, String> {
    k.validate()?;
    if k.target.language != Language::Msl {
        return Err(format!("{}: the MSL emitter cannot target {:?}", k.name, k.target.language));
    }
    Ok(match &k.body {
        Body::Scan(_) | Body::Rows(_) | Body::Recurrence(_) | Body::Seq(_) | Body::Head(_) | Body::Nest(_) | Body::Ir(_) => {
            return Err(format!("{}: a scan, row, recurrence or nest body has no MSL lowering yet", k.name));
        }
        Body::Compose(c) => c.emit_msl(k, &header(k))?,
        Body::RmsNormSegment { width, stride, start, eps, sum } => segment_norm(k, *width, *stride, *start, *eps, *sum),
        _ => {
            let lowered = crate::desc::lowered(k)?.ok_or_else(|| format!("{}: no MSL lowering for this body yet", k.name))?;
            emit_kernel(&lowered)?
        }
    })
}

pub fn emit_module(kernels: &[Kernel]) -> Result<crate::KirSource, String> {
    let mut out = String::new();
    for k in kernels {
        out.push_str(&emit_kernel(k)?);
    }
    Ok(crate::KirSource::emitted(out))
}

pub fn bindings(k: &Kernel) -> Vec<crate::wgsl::Binding> {
    crate::wgsl::bindings(k)
}

fn header(k: &Kernel) -> String {
    let mut s = String::from("#include <metal_stdlib>\nusing namespace metal;\n\nstruct Params { uint a[8]; };\n\nkernel void ");
    s.push_str(k.name);
    s.push_str("(\n");
    for (i, p) in k.params.iter().enumerate() {
        let kind = if p.access == Access::Write { "device float*" } else { "device const float*" };
        s.push_str(&format!("    {kind} {} [[buffer({i})]],\n", p.name));
    }
    s.push_str(&format!("    constant Params& p [[buffer({})]],\n", k.params.len()));
    s.push_str("    uint3 wid [[threadgroup_position_in_grid]],\n    uint3 lid [[thread_position_in_threadgroup]],\n    uint3 gid [[thread_position_in_grid]]) {\n");
    s
}

fn segment_norm(k: &Kernel, width: u32, stride: u32, start: u32, eps: f32, sum: BlockSum) -> String {
    let (x, w, out) = (k.params[0].name, k.params[1].name, k.params[2].name);
    let t = k.threads;
    let mut s = header(k);
    s.push_str(&format!("    constexpr uint WIDTH = {width}u;\n    {}", scratch(sum, k)));
    s.push_str(&format!("    ulong base = (ulong)wid.x * {stride}u + {start}u;\n    float ss = 0.0f;\n"));
    s.push_str(&format!("    for (uint i = lid.x; i < WIDTH; i += {t}u) {{\n        ss += {x}[base + i] * {x}[base + i];\n    }}\n"));
    s.push_str(&reduce(t, sum, "total"));
    s.push_str(&format!("    float inv = metal::rsqrt(total / (float)WIDTH + {}f);\n", crate::lit(eps)));
    s.push_str(&format!("    for (uint i = lid.x; i < WIDTH; i += {t}u) {{\n        {out}[base + i] = {w}[i] * ({x}[base + i] * inv);\n    }}\n}}\n\n"));
    s
}

pub(crate) fn reduce(t: u32, sum: BlockSum, dst: &str) -> String {
    match sum {
        BlockSum::Subgroup => {
            let groups = t / MSL_SIMD_WIDTH;
            format!(
                "    float part = simd_sum(ss);
    if (lid.x % {w}u == 0u) {{
        red[lid.x / {w}u] = part;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float {dst} = 0.0f;
    for (uint g = 0u; g < {groups}u; g++) {{
        {dst} += red[g];
    }}
",
                w = MSL_SIMD_WIDTH,
            )
        }
        BlockSum::SharedTree => {
            format!(
                "    red[lid.x] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = {half}u; s > 0u; s >>= 1u) {{
        if (lid.x < s) {{
            red[lid.x] += red[lid.x + s];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    float {dst} = red[0];
",
                half = t / 2,
            )
        }
        BlockSum::WarpShuffle => unreachable!(),
    }
}

pub(crate) fn scratch(sum: BlockSum, k: &Kernel) -> String {
    match sum {
        BlockSum::Subgroup => format!("threadgroup float red[{}];\n", k.threads / MSL_SIMD_WIDTH),
        BlockSum::SharedTree => format!("threadgroup float red[{}];\n", k.threads),
        BlockSum::WarpShuffle => unreachable!(),
    }
}
