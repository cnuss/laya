fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    println!("cargo:rerun-if-changed=src/chip_encoder.cpp");
    cc::Build::new().cpp(true).std("c++17").file("src/chip_encoder.cpp").compile("chip_encoder");
    println!("cargo:rustc-link-lib=dylib=hailort");
}
