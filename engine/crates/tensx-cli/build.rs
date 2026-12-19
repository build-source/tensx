fn main() {
    // The CLI dispatches many async commands. Windows' default 1 MiB main
    // stack is too small for unoptimized builds of the dispatch future.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        match std::env::var("CARGO_CFG_TARGET_ENV").as_deref() {
            Ok("msvc") => println!("cargo:rustc-link-arg-bin=tensx=/STACK:16777216"),
            Ok("gnu") => println!("cargo:rustc-link-arg-bin=tensx=-Wl,--stack,16777216"),
            _ => {}
        }
    }
}
