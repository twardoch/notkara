#!/usr/bin/env python3
"""Build Notkara and package it for this platform, into dist/.

    ./build.py                 # this platform: macOS → dist/Notkara.app + .dmg
    ./build.py --test          # run the test suite first
    ./build.py --windows       # Windows .exe build (on Windows; elsewhere needs cargo-xwin)
    ./build.py --no-package    # just the release binaries

Deliverables (VERSION is the workspace version in Cargo.toml, kept equal to the git tag by
release.py):
    macOS    dist/Notkara.app, dist/Notkara-VERSION-macos-ARCH.dmg
    Windows  dist/Notkara/ (notkara.exe, notkara-cli.exe, notkara-llm-worker.exe),
             dist/Notkara-VERSION-windows-ARCH.zip
    Linux    dist/notkara/ (binaries, icon, .desktop), dist/Notkara-VERSION-linux-ARCH.tar.gz

macOS signing: ad-hoc by default. Set NOTKARA_CODESIGN_IDENTITY ("Developer ID Application: …")
to sign for distribution, and NOTKARA_NOTARY_PROFILE (a `xcrun notarytool store-credentials`
profile) to notarize and staple the .dmg.
"""

from __future__ import annotations

import argparse
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
ICON_DIR = ROOT / "apps/notkara/assets/icon"
BINARIES = ["notkara", "notkara-cli", "notkara-llm-worker"]
BUNDLE_ID = "io.github.twardoch.notkara"
HOSTS = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}


# Windows consoles may not speak UTF-8; never crash on an arrow.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")


def log(msg: str) -> None:
    print(f"\033[1m▸ {msg}\033[0m", flush=True)


def run(cmd: list, **kw) -> None:
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=kw.pop("cwd", ROOT), **kw)


def version() -> str:
    with open(ROOT / "Cargo.toml", "rb") as f:
        return tomllib.load(f)["workspace"]["package"]["version"]


def arch() -> str:
    m = platform.machine().lower()
    return {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}.get(m, m)


# ── cargo ──────────────────────────────────────────────────────────────────────────────────


def cargo_build(target_os: str, host_os: str, debug: bool) -> Path:
    """Builds the three binaries; returns the folder they are in."""
    profile = "debug" if debug else "release"
    flags = [] if debug else ["--release"]
    packages = [a for b in BINARIES for a in ("-p", b)]
    if target_os == host_os:
        run(["cargo", "build", "--locked", *flags, *packages])
        return ROOT / "target" / profile
    if target_os == "windows" and shutil.which("cargo-xwin"):
        triple = "x86_64-pc-windows-msvc"
        run(["cargo", "xwin", "build", "--locked", "--target", triple, *flags, *packages])
        return ROOT / "target" / triple / profile
    sys.exit(
        f"Building for {target_os} on {host_os} is not set up (whisper.cpp and llama.cpp need that "
        f"platform's C++ toolchain). Run ./build.py on {target_os}, or use the build from GitHub "
        f"Actions: `gh run download --name notkara-{target_os}` (the CI workflow builds every "
        f"platform on each push)."
    )


def exe(name: str, target_os: str) -> str:
    return name + (".exe" if target_os == "windows" else "")


# ── macOS ──────────────────────────────────────────────────────────────────────────────────


def make_icns(dest: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "Notkara.iconset"
        iconset.mkdir()
        src = ICON_DIR / "notkara.png"
        for size in (16, 32, 128, 256, 512):
            for scale in (1, 2):
                name = f"icon_{size}x{size}{'@2x' if scale == 2 else ''}.png"
                subprocess.run(
                    ["sips", "-z", str(size * scale), str(size * scale), str(src), "--out", str(iconset / name)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
        run(["iconutil", "-c", "icns", iconset, "-o", dest])


def info_plist(ver: str) -> dict:
    why_files = "Notkara reads recordings from your recorder and saves the journal in the folders you choose."
    return {
        "CFBundleName": "Notkara",
        "CFBundleDisplayName": "Notkara",
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleExecutable": "notkara",
        "CFBundleIconFile": "Notkara",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": ver,
        "CFBundleVersion": ver,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleDevelopmentRegion": "en",
        "CFBundleLocalizations": ["en", "pl"],
        "LSApplicationCategoryType": "public.app-category.productivity",
        "LSMinimumSystemVersion": "11.0",
        "NSHighResolutionCapable": True,
        "NSSupportsAutomaticGraphicsSwitching": True,
        "NSHumanReadableCopyright": "Apache-2.0",
        "NSRemovableVolumesUsageDescription": "Notkara reads new recordings from your audio recorder.",
        "NSDocumentsFolderUsageDescription": why_files,
        "NSDesktopFolderUsageDescription": why_files,
        "NSDownloadsFolderUsageDescription": why_files,
    }


def codesign(path: Path, identity: str) -> None:
    cmd = ["codesign", "--force", "--timestamp=none" if identity == "-" else "--timestamp", "--sign", identity]
    if identity != "-":
        cmd += ["--options", "runtime"]
    run([*cmd, path])


def package_macos(bin_dir: Path, ver: str, make_dmg: bool) -> list[Path]:
    app = DIST / "Notkara.app"
    log(f"Assembling {app.relative_to(ROOT)}")
    shutil.rmtree(app, ignore_errors=True)
    macos = app / "Contents/MacOS"
    resources = app / "Contents/Resources"
    macos.mkdir(parents=True)
    resources.mkdir(parents=True)
    for name in BINARIES:
        shutil.copy2(bin_dir / name, macos / name)
        subprocess.run(["strip", "-x", str(macos / name)], check=True, stderr=subprocess.DEVNULL)
    with open(app / "Contents/Info.plist", "wb") as f:
        plistlib.dump(info_plist(ver), f)
    (app / "Contents/PkgInfo").write_text("APPL????")
    make_icns(resources / "Notkara.icns")

    identity = os.environ.get("NOTKARA_CODESIGN_IDENTITY", "-")
    log(f"Signing ({'ad-hoc' if identity == '-' else identity})")
    for name in BINARIES:
        if name != "notkara":
            codesign(macos / name, identity)
    codesign(app, identity)
    run(["codesign", "--verify", "--strict", app])

    out = [app]
    if make_dmg:
        dmg = DIST / f"Notkara-{ver}-macos-{arch()}.dmg"
        log(f"Making {dmg.name}")
        dmg.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "Notkara"
            stage.mkdir()
            run(["ditto", app, stage / "Notkara.app"])
            (stage / "Applications").symlink_to("/Applications")
            run(["hdiutil", "create", "-quiet", "-volname", "Notkara", "-srcfolder", stage, "-ov", "-format", "UDZO", dmg])
        if identity != "-":
            codesign(dmg, identity)
        profile = os.environ.get("NOTKARA_NOTARY_PROFILE")
        if profile:
            log("Notarizing")
            run(["xcrun", "notarytool", "submit", dmg, "--keychain-profile", profile, "--wait"])
            run(["xcrun", "stapler", "staple", dmg])
        out.append(dmg)
    return out


# ── Windows and Linux ──────────────────────────────────────────────────────────────────────


def package_windows(bin_dir: Path, ver: str) -> list[Path]:
    folder = DIST / "Notkara"
    log(f"Assembling {folder.relative_to(ROOT)}")
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for name in BINARIES:
        shutil.copy2(bin_dir / exe(name, "windows"), folder / exe(name, "windows"))
    shutil.copy2(ICON_DIR / "notkara.ico", folder / "notkara.ico")
    zip_path = DIST / f"Notkara-{ver}-windows-{arch()}.zip"
    zip_path.unlink(missing_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.iterdir()):
            z.write(f, f"Notkara/{f.name}")
    return [folder, zip_path]


DESKTOP = """[Desktop Entry]
Type=Application
Name=Notkara
Comment=Turns your audio recorder into a daily journal
Comment[pl]=Zamienia nagrania z dyktafonu w codzienny dziennik
Exec=notkara
Icon=notkara
Categories=Office;AudioVideo;
StartupWMClass=notkara
"""


def package_linux(bin_dir: Path, ver: str) -> list[Path]:
    folder = DIST / "notkara"
    log(f"Assembling {folder.relative_to(ROOT)}")
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for name in BINARIES:
        shutil.copy2(bin_dir / name, folder / name)
        subprocess.run(["strip", str(folder / name)], check=True)
    shutil.copy2(ICON_DIR / "notkara-256.png", folder / "notkara.png")
    (folder / "notkara.desktop").write_text(DESKTOP)
    tgz = DIST / f"Notkara-{ver}-linux-{arch()}.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(folder, arcname="notkara")
    return [folder, tgz]


# ── main ───────────────────────────────────────────────────────────────────────────────────


def main() -> None:
    host = HOSTS.get(platform.system())
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--macos", dest="target", action="store_const", const="macos", help="build the macOS .app")
    g.add_argument("--windows", dest="target", action="store_const", const="windows", help="build the Windows .exe")
    g.add_argument("--linux", dest="target", action="store_const", const="linux", help="build for Linux")
    p.add_argument("--test", action="store_true", help="run `cargo test --workspace` first")
    p.add_argument("--debug", action="store_true", help="debug build (faster to compile, slow to run)")
    p.add_argument("--no-package", action="store_true", help="only build the binaries")
    p.add_argument("--no-dmg", action="store_true", help="macOS: make the .app but no .dmg")
    p.add_argument("--clean", action="store_true", help="empty dist/ first")
    a = p.parse_args()
    target = a.target or host
    if host is None:
        sys.exit(f"unsupported host: {platform.system()}")

    ver = version()
    log(f"Notkara {ver} for {target}")
    if a.clean:
        shutil.rmtree(DIST, ignore_errors=True)
    DIST.mkdir(exist_ok=True)
    if a.test:
        log("Testing")
        run(["cargo", "test", "--workspace", "--locked"])
    log("Building")
    bin_dir = cargo_build(target, host, a.debug)
    if a.no_package:
        out = [bin_dir / exe(b, target) for b in BINARIES]
    elif target == "macos":
        out = package_macos(bin_dir, ver, not a.no_dmg)
    elif target == "windows":
        out = package_windows(bin_dir, ver)
    else:
        out = package_linux(bin_dir, ver)
    log("Done")
    for o in out:
        print(f"  {o.relative_to(ROOT) if o.is_relative_to(ROOT) else o}")


if __name__ == "__main__":
    main()
