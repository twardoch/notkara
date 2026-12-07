#!/usr/bin/env python3
"""Build Notkara and install it on this computer.

    ./install.py               # build, then install
    ./install.py --no-build    # install what is already in dist/
    ./install.py --uninstall

Where it goes:
    macOS    /Applications/Notkara.app (--user: ~/Applications), and
             ~/.local/bin/notkara-cli → the CLI inside the app
    Windows  %LOCALAPPDATA%\\Programs\\Notkara, a Start menu shortcut, and the folder on your PATH
             (for notkara-cli)
    Linux    ~/.local/lib/notkara, ~/.local/bin/notkara and notkara-cli, a .desktop entry and icon

Your settings, journal (~/Music/Notkara) and downloaded models are never touched.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
HOME = Path.home()
LOCAL_BIN = HOME / ".local/bin"


# Windows consoles may not speak UTF-8; never crash on an arrow.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")


def log(msg: str) -> None:
    print(f"\033[1m▸ {msg}\033[0m", flush=True)


def build(extra: list[str]) -> None:
    subprocess.run([sys.executable, str(ROOT / "build.py"), *extra], check=True)


def on_path(folder: Path) -> bool:
    return any(Path(p).resolve() == folder.resolve() for p in os.environ.get("PATH", "").split(os.pathsep) if p)


def link(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or dest.exists():
        dest.unlink()
    dest.symlink_to(src)
    print(f"  {dest} → {src}")


def path_hint(folder: Path) -> None:
    if not on_path(folder):
        print(f"  Note: {folder} is not on your PATH; add it to use notkara-cli from a terminal.")


# ── macOS ──────────────────────────────────────────────────────────────────────────────────


def macos_dest(user: bool) -> Path:
    return (HOME / "Applications" if user else Path("/Applications")) / "Notkara.app"


def quit_macos_app() -> None:
    running = subprocess.run(["pgrep", "-x", "notkara"], capture_output=True).returncode == 0
    if running:
        log("Quitting the running Notkara")
        subprocess.run(["osascript", "-e", 'quit app "Notkara"'], check=False)


def install_macos(user: bool) -> None:
    src = DIST / "Notkara.app"
    if not src.is_dir():
        sys.exit("dist/Notkara.app is missing; run ./build.py first (or drop --no-build).")
    dest = macos_dest(user)
    quit_macos_app()
    log(f"Installing {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        if dest.exists():
            shutil.rmtree(dest)
        subprocess.run(["ditto", str(src), str(dest)], check=True)
    except (PermissionError, subprocess.CalledProcessError) as e:
        sys.exit(f"Could not write {dest} ({e}). Try ./install.py --user to install into ~/Applications.")
    lsregister = Path(
        "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
    )
    if lsregister.exists():
        subprocess.run([str(lsregister), "-f", str(dest)], check=False)
    link(dest / "Contents/MacOS/notkara-cli", LOCAL_BIN / "notkara-cli")
    path_hint(LOCAL_BIN)
    print(f"  Open it from Launchpad or with: open -a Notkara")


def uninstall_macos(user: bool) -> None:
    quit_macos_app()
    for p in (macos_dest(user), LOCAL_BIN / "notkara-cli"):
        if p.is_symlink() or p.is_file():
            p.unlink()
            print(f"  removed {p}")
        elif p.is_dir():
            shutil.rmtree(p)
            print(f"  removed {p}")


# ── Windows ────────────────────────────────────────────────────────────────────────────────


def windows_paths() -> tuple[Path, Path]:
    local = Path(os.environ.get("LOCALAPPDATA", HOME / "AppData/Local"))
    roaming = Path(os.environ.get("APPDATA", HOME / "AppData/Roaming"))
    return local / "Programs/Notkara", roaming / "Microsoft/Windows/Start Menu/Programs/Notkara.lnk"


def powershell(script: str) -> None:
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], check=True)


def install_windows() -> None:
    src = DIST / "Notkara"
    if not src.is_dir():
        sys.exit("dist/Notkara is missing; run build.py first (or drop --no-build).")
    dest, shortcut = windows_paths()
    log(f"Installing {dest}")
    subprocess.run(["taskkill", "/IM", "notkara.exe", "/F"], capture_output=True)
    try:
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
    except PermissionError as e:
        sys.exit(f"Could not replace {dest} ({e}); is Notkara still running?")
    log("Adding the Start menu shortcut")
    shortcut.parent.mkdir(parents=True, exist_ok=True)
    powershell(
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}'); "
        "$s.TargetPath = '{exe}'; $s.IconLocation = '{exe},0'; $s.WorkingDirectory = '{dir}'; $s.Save()".format(
            lnk=shortcut, exe=dest / "notkara.exe", dir=dest
        )
    )
    log("Adding the folder to your PATH (for notkara-cli)")
    powershell(
        "$p = [Environment]::GetEnvironmentVariable('Path', 'User'); "
        f"if (($p -split ';') -notcontains '{dest}') {{ "
        f"[Environment]::SetEnvironmentVariable('Path', ($p.TrimEnd(';') + ';{dest}'), 'User') }}"
    )


def uninstall_windows() -> None:
    dest, shortcut = windows_paths()
    subprocess.run(["taskkill", "/IM", "notkara.exe", "/F"], capture_output=True)
    for p in (dest, shortcut):
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
        print(f"  removed {p}")
    powershell(
        "$p = [Environment]::GetEnvironmentVariable('Path', 'User'); "
        f"[Environment]::SetEnvironmentVariable('Path', (($p -split ';') -ne '{dest}') -join ';', 'User')"
    )


# ── Linux ──────────────────────────────────────────────────────────────────────────────────

LINUX_LIB = HOME / ".local/lib/notkara"
LINUX_DESKTOP = HOME / ".local/share/applications/notkara.desktop"
LINUX_ICON = HOME / ".local/share/icons/hicolor/256x256/apps/notkara.png"


def install_linux() -> None:
    src = DIST / "notkara"
    if not src.is_dir():
        sys.exit("dist/notkara is missing; run ./build.py first (or drop --no-build).")
    log(f"Installing {LINUX_LIB}")
    if LINUX_LIB.exists():
        shutil.rmtree(LINUX_LIB)
    shutil.copytree(src, LINUX_LIB)
    for name in ("notkara", "notkara-cli"):
        link(LINUX_LIB / name, LOCAL_BIN / name)
    LINUX_ICON.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "notkara.png", LINUX_ICON)
    LINUX_DESKTOP.parent.mkdir(parents=True, exist_ok=True)
    desktop = (src / "notkara.desktop").read_text().replace("Exec=notkara", f"Exec={LINUX_LIB / 'notkara'}")
    LINUX_DESKTOP.write_text(desktop)
    subprocess.run(["update-desktop-database", str(LINUX_DESKTOP.parent)], capture_output=True)
    path_hint(LOCAL_BIN)


def uninstall_linux() -> None:
    for p in (LINUX_LIB, LOCAL_BIN / "notkara", LOCAL_BIN / "notkara-cli", LINUX_DESKTOP, LINUX_ICON):
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        elif p.is_symlink() or p.exists():
            p.unlink()
        else:
            continue
        print(f"  removed {p}")


# ── main ───────────────────────────────────────────────────────────────────────────────────


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--no-build", action="store_true", help="install what is already in dist/")
    p.add_argument("--user", action="store_true", help="macOS: install into ~/Applications")
    p.add_argument("--uninstall", action="store_true", help="remove the installed app (keeps your data)")
    a = p.parse_args()
    system = platform.system()
    if a.uninstall:
        log("Uninstalling")
        {"Darwin": lambda: uninstall_macos(a.user), "Windows": uninstall_windows, "Linux": uninstall_linux}[system]()
        return
    if not a.no_build:
        build(["--no-dmg"] if system == "Darwin" else [])
    if system == "Darwin":
        install_macos(a.user)
    elif system == "Windows":
        install_windows()
    elif system == "Linux":
        install_linux()
    else:
        sys.exit(f"unsupported system: {system}")
    log("Installed")


if __name__ == "__main__":
    main()
