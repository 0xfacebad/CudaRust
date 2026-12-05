fn main() {
    println!("cargo:rerun-if-changed=src/gpu_code/vector_add.cu");

    cc::Build::new()
        .cuda(true)
        .file("src/gpu_code/vector_add.cu")
        .flag("-std=c++14")
        .flag("--gpu-architecture=sm_89")
        .flag("-maxrregcount=64")
        .flag("-O3")   // your GPU: 4070
        .compile("md5_kernel");

    // link CUDA runtime
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-search=native=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4/lib/x64");
}
