fn main() {
    println!("cargo:rerun-if-changed=src/chip_encoder.cpp");
    cc::Build::new().cpp(true).std("c++17").file("src/chip_encoder.cpp").compile("chip_encoder");
    println!("cargo:rustc-link-lib=dylib=hailort");
}
