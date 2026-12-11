//! Compila los kernels propios (src/*.cu) a PTX con nvcc; el binario los lleva adentro.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");
    let cap = env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| "89".into());
    let nvcc = ["/usr/local/cuda-12.8/bin/nvcc", "/usr/local/cuda/bin/nvcc", "nvcc"]
        .into_iter()
        .find(|p| !p.starts_with('/') || std::path::Path::new(p).exists())
        .unwrap();
    for nombre in ["nucleos", "cod_nucleos"] {
        println!("cargo:rerun-if-changed=src/{nombre}.cu");
        let salida = PathBuf::from(env::var("OUT_DIR").unwrap()).join(format!("{nombre}.ptx"));
        let st = Command::new(nvcc)
            .args(["--ptx", "-O3", &format!("-arch=sm_{cap}"), &format!("src/{nombre}.cu"), "-o"])
            .arg(&salida)
            .status()
            .expect("nvcc");
        assert!(st.success(), "nvcc falló con {nombre}.cu");
    }
}
