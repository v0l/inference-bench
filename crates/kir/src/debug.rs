pub const SPIN_FOREVER: &str = "spin_forever";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpinForever {
    pub threads: u32,
}

impl SpinForever {
    pub fn for_target(t: &crate::Target) -> SpinForever {
        SpinForever { threads: t.max_threads }
    }

    pub fn validate(&self, t: &crate::Target) -> Result<(), String> {
        if self.threads == 0 || self.threads > t.max_threads || !self.threads.is_multiple_of(t.warp_size.max(1)) {
            return Err(format!("spin_forever: {} threads must be a multiple of the {} wide warp up to {} threads, {}", self.threads, t.warp_size, t.max_threads, t.source));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spin_kernel_waits_on_its_flag_and_holds_shared_memory() {
        let t = crate::Target::sm_120();
        let src = crate::cuda::emit_spin_forever(&SpinForever::for_target(&t), &t).unwrap();
        let text = src.as_str();
        assert!(text.contains(&format!("void __launch_bounds__({}) {SPIN_FOREVER}(volatile int* flag)", t.max_threads)), "{text}");
        assert!(text.contains("while (flag[0] == 0)"), "{text}");
        assert!(text.contains("extern __shared__ int hold[];"), "{text}");
        assert!(crate::cuda::emit_spin_forever(&SpinForever { threads: 33 }, &t).is_err());
    }
}
