#[cfg(target_os = "linux")]
mod app;

#[cfg(target_os = "linux")]
fn main() {
    app::main()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("appliance-init runs only as PID 1 on Linux");
    std::process::exit(2)
}
