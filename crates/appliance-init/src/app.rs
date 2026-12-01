use inference_bench_appliance_init::boot;

pub fn main() {
    boot::supervise(boot::prepare())
}
