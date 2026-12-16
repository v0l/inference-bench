use crate::KirSource;
use crate::debug::{SPIN_FOREVER, SpinForever};

pub fn emit_spin_forever(k: &SpinForever, t: &crate::Target) -> Result<KirSource, String> {
    k.validate(t)?;
    let threads = k.threads;
    Ok(KirSource::emitted(format!(
        "extern \"C\" __global__ void __launch_bounds__({threads}) {SPIN_FOREVER}(volatile int* flag) {{\n    extern __shared__ int hold[];\n    hold[threadIdx.x] = 0;\n    while (flag[0] == 0) {{ hold[threadIdx.x] += 1; }}\n}}\n"
    )))
}
