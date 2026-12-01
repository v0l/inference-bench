pub const SPIN_FOREVER: &str = "spin_forever";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpinForever {
    pub threads: u32,
}

impl SpinForever {
    pub fn validate(&self) -> Result<(), String> {
        if self.threads == 0 || self.threads > 1024 || !self.threads.is_multiple_of(32) {
            return Err(format!("spin_forever: {} threads must be a warp multiple up to 1024", self.threads));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spin_kernel_waits_on_its_flag_and_holds_shared_memory() {
        let src = crate::cuda::emit_spin_forever(&SpinForever { threads: 1024 }).unwrap();
        let text = src.as_str();
        assert!(text.contains(&format!("void __launch_bounds__(1024) {SPIN_FOREVER}(volatile int* flag)")), "{text}");
        assert!(text.contains("while (flag[0] == 0)"), "{text}");
        assert!(text.contains("extern __shared__ int hold[];"), "{text}");
        assert!(crate::cuda::emit_spin_forever(&SpinForever { threads: 33 }).is_err());
    }
}
