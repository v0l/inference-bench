fn main() {
    let git =
        |args: &[&str]| std::process::Command::new("git").args(args).output().ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
    println!("cargo:rustc-env=INFERENCE_BENCH_GIT_HASH={}", git(&["rev-parse", "--short", "HEAD"]));
    let head = git(&["rev-parse", "--git-path", "HEAD"]);
    if !head.is_empty() {
        println!("cargo:rerun-if-changed={head}");
    }
    let refs = git(&["rev-parse", "--git-path", "refs/heads"]);
    if !refs.is_empty() {
        println!("cargo:rerun-if-changed={refs}");
    }
}
