// The Python extension (this crate's cdylib) is linked without libpython, as PyO3's
// `extension-module` feature asks: the interpreter that imports it supplies those symbols.
// On macOS the linker accepts that only with `-undefined dynamic_lookup`. maturin passes the
// flag itself, so `pip install` and `maturin build` always worked there; a plain `cargo build`
// does not, and stopped at the cdylib with "symbol(s) not found for architecture arm64"
// (_Py_Dealloc, _Py_NoneStruct, ...), whatever target had been asked for.
//
// PyO3's own helper emits the flag for the cdylib on macOS and nothing on any other platform
// (https://pyo3.rs/v0.29.2/building-and-distribution.html#macos). Executables built from this
// crate are not given it: they use no Python symbol, and a missing one should stay an error.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    pyo3_build_config::add_extension_module_link_args();
}
