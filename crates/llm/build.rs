//! Builds the Apple Foundation Models bridge (`swift/AppleFM.swift`) into a static library on
//! macOS.
//!
//! The Swift code is compiled for a low deployment target with every FoundationModels use behind
//! `#available(macOS 26, *)`, so all references into the framework are weak and the linker emits
//! `LC_LOAD_WEAK_DYLIB` for it: the app still launches on macOS versions without the framework.
//! The Swift runtime comes from the OS (`/usr/lib/swift`); the library carries autolink entries
//! for it, we only add the search paths. If `swiftc` is missing, the crate is built without the
//! bridge (`cfg(nk_apple_fm)` unset) and Apple Foundation Models report themselves unavailable.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=swift/AppleFM.swift");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    println!("cargo::rustc-check-cfg=cfg(nk_apple_fm)");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    match build_swift() {
        Ok(()) => println!("cargo:rustc-cfg=nk_apple_fm"),
        Err(e) => println!("cargo:warning=Apple Foundation Models bridge not built: {e}"),
    }
}

fn xcrun(args: &[&str]) -> Result<String, String> {
    let out = Command::new("xcrun").args(args).output().map_err(|e| format!("xcrun: {e}"))?;
    if !out.status.success() {
        return Err(format!("xcrun {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr)));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn build_swift() -> Result<(), String> {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").map_err(|e| e.to_string())?);
    let arch = match std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("aarch64") => "arm64",
        Ok("x86_64") => "x86_64",
        Ok(other) => return Err(format!("unsupported architecture {other}")),
        Err(e) => return Err(e.to_string()),
    };
    // Swift concurrency is in the OS from macOS 12 on; never go below that.
    let min = std::env::var("MACOSX_DEPLOYMENT_TARGET").ok().filter(|v| !v.is_empty()).unwrap_or_else(|| "12.0".into());
    let min = if min.split('.').next().and_then(|m| m.parse::<u32>().ok()).unwrap_or(0) < 12 { "12.0".to_string() } else { min };
    let target = format!("{arch}-apple-macos{min}");

    let swiftc = xcrun(&["--find", "swiftc"])?;
    let sdk = xcrun(&["--sdk", "macosx", "--show-sdk-path"])?;
    let lib = out_dir.join("libnk_apple_fm.a");
    let status = Command::new(&swiftc)
        .args(["-emit-library", "-static", "-parse-as-library", "-O", "-whole-module-optimization"])
        .args(["-module-name", "NkAppleFM", "-swift-version", "5"])
        .args(["-target", &target, "-sdk", &sdk])
        .arg("swift/AppleFM.swift")
        .arg("-o")
        .arg(&lib)
        .current_dir(std::env::var("CARGO_MANIFEST_DIR").map_err(|e| e.to_string())?)
        .status()
        .map_err(|e| format!("running swiftc: {e}"))?;
    if !status.success() {
        return Err(format!("swiftc failed ({status})"));
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=nk_apple_fm");
    // Swift runtime and overlays: the SDK's .tbd stubs (dylibs live in /usr/lib/swift at run
    // time) and the toolchain's static compatibility shims.
    //
    // The SDK stubs carry `$ld$previous$@rpath/…` entries: when the *final* binary's deployment
    // target is old (below 12 for libswift_Concurrency; Rust defaults to 11.0), ld64 records the
    // back-deployment install name `@rpath/libswift_Concurrency.dylib` instead of the absolute
    // one, and the binary then fails to launch without an rpath. We link against patched copies
    // whose old-target install names are the absolute `/usr/lib/swift/…` paths, so every
    // dependent binary references the OS copy directly, whatever its deployment target.
    let tbd_dir = out_dir.join("swift-tbd");
    patch_swift_tbds(&PathBuf::from(&sdk).join("usr/lib/swift"), &tbd_dir)?;
    println!("cargo:rustc-link-search=native={}", tbd_dir.display());
    // Belt and braces for this package's own tests (does not reach dependents).
    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
    if let Some(bin) = PathBuf::from(&swiftc).parent() {
        let compat = bin.join("../lib/swift/macosx");
        if compat.exists() {
            println!("cargo:rustc-link-search=native={}", compat.display());
        }
    }
    Ok(())
}

/// Copies the SDK's Swift `.tbd` stubs into `to`, rewriting `$ld$previous$@rpath/` entries to
/// `$ld$previous$/usr/lib/swift/` (see the comment at the call site).
fn patch_swift_tbds(from: &std::path::Path, to: &std::path::Path) -> Result<(), String> {
    std::fs::create_dir_all(to).map_err(|e| format!("creating {}: {e}", to.display()))?;
    let entries = std::fs::read_dir(from).map_err(|e| format!("reading {}: {e}", from.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("tbd") {
            continue;
        }
        let text = std::fs::read_to_string(&path).map_err(|e| format!("reading {}: {e}", path.display()))?;
        let patched = text.replace("$ld$previous$@rpath/", "$ld$previous$/usr/lib/swift/");
        let dest = to.join(entry.file_name());
        std::fs::write(&dest, patched).map_err(|e| format!("writing {}: {e}", dest.display()))?;
    }
    Ok(())
}
