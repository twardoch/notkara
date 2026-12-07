//! Windows: embed the icon and version info into notkara.exe.
fn main() {
    println!("cargo::rerun-if-changed=assets/icon/notkara.ico");
    #[cfg(windows)]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon/notkara.ico");
        res.set("ProductName", "Notkara");
        res.set("FileDescription", "Notkara");
        if let Err(e) = res.compile() {
            println!("cargo::warning=could not embed the Windows icon: {e}");
        }
    }
}
