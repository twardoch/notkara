#!/usr/bin/env python3
"""Cut a Notkara release: build, tag with the next semver, publish on GitHub.

    ./release.py               # patch release: v1.2.3 → v1.2.4
    ./release.py --bump minor  # v1.2.3 → v1.3.0
    ./release.py --dry-run     # show the next tag and stop

Steps:
 1. Build and test (./build.py --test), so a broken tree is never tagged.
 2. Ask `uvx gitnextver --dry_run` for the next vN.N.N tag and write N.N.N into Cargo.toml (and
    Cargo.lock), so the binaries carry the tag's version.
 3. `uvx gitnextver` commits all pending changes with the tag as the message, tags and pushes.
 4. Build again from the tagged tree: the deliverables carry the new version.
 5. Create the GitHub release (or update it) and upload this platform's deliverables.
    GitHub Actions (.github/workflows/release.yml) adds the other platforms' builds to the same
    release when the tag arrives.
"""

from __future__ import annotations

import argparse
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
TAG = re.compile(r"^v(\d+\.\d+\.\d+)$")


# Windows consoles may not speak UTF-8; never crash on an arrow.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")


def log(msg: str) -> None:
    print(f"\033[1m▸ {msg}\033[0m", flush=True)


def run(cmd: list, capture: bool = False) -> str:
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT, text=True, stdout=subprocess.PIPE if capture else None)
    return (r.stdout or "").strip()


def gitnextver(bump: str, dry_run: bool) -> str:
    out = run(["uvx", "gitnextver", "--bump", bump, *(["--dry_run"] if dry_run else [])], capture=True)
    tag = out.splitlines()[-1].strip() if out else ""
    if not TAG.match(tag):
        sys.exit(f"gitnextver did not print a vN.N.N tag (got {out!r})")
    return tag


def set_version(ver: str) -> None:
    """Sets [workspace.package] version in Cargo.toml and syncs Cargo.lock."""
    path = ROOT / "Cargo.toml"
    text = path.read_text()
    section = text.index("[workspace.package]")
    m = re.compile(r'^version = "[^"]*"', re.M).search(text, section)
    if not m:
        sys.exit("no version in [workspace.package] of Cargo.toml")
    path.write_text(text[: m.start()] + f'version = "{ver}"' + text[m.end() :])
    run(["cargo", "update", "--workspace", "--offline"])


def deliverables() -> list[Path]:
    """This platform's release files in dist/ (archives and disk images, not the staging folders)."""
    return sorted(p for p in DIST.glob("Notkara-*") if p.is_file())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bump", choices=["patch", "minor", "major"], default="patch")
    p.add_argument("--dry-run", action="store_true", help="print the next tag and stop")
    p.add_argument("--skip-tests", action="store_true", help="build without running the tests first")
    a = p.parse_args()

    for tool in ("uvx", "gh", "cargo", "git"):
        if not shutil.which(tool):
            sys.exit(f"`{tool}` is needed for a release")
    branch = run(["git", "branch", "--show-current"], capture=True)
    if branch != "main":
        sys.exit(f"releases are cut from main (you are on {branch!r})")
    run(["gh", "auth", "status"], capture=True)

    nxt = gitnextver(a.bump, dry_run=True)
    log(f"Next release: {nxt}")
    if a.dry_run:
        return

    log("1/5 Build and test")
    subprocess.run([sys.executable, str(ROOT / "build.py"), "--no-dmg", *([] if a.skip_tests else ["--test"])], check=True)

    log(f"2/5 Version {nxt[1:]}")
    set_version(nxt[1:])

    log("3/5 Commit, tag and push (gitnextver)")
    tag = gitnextver(a.bump, dry_run=False)
    if tag != nxt:
        sys.exit(f"gitnextver tagged {tag}, but Cargo.toml says {nxt}: fix Cargo.toml and re-release")

    log(f"4/5 Build {tag}")
    for old in deliverables():
        old.unlink()
    subprocess.run([sys.executable, str(ROOT / "build.py")], check=True)
    files = deliverables()
    if not files:
        sys.exit("the build made no deliverables in dist/")

    log("5/5 GitHub release")
    exists = subprocess.run(["gh", "release", "view", tag], cwd=ROOT, capture_output=True).returncode == 0
    created = False
    if not exists:
        create = ["gh", "release", "create", tag, "--verify-tag", "--title", f"Notkara {tag}", "--generate-notes"]
        # GitHub Actions may create it at the same moment; then just upload.
        created = subprocess.run([*create, *map(str, files)], cwd=ROOT).returncode == 0
    if not created:
        run(["gh", "release", "upload", tag, "--clobber", *files])
    url = run(["gh", "release", "view", tag, "--json", "url", "--jq", ".url"], capture=True)
    log(f"Released {tag}: {url}")
    others = {"Darwin": "Windows and Linux", "Windows": "macOS and Linux", "Linux": "macOS and Windows"}
    print(f"  GitHub Actions adds the {others.get(platform.system(), 'other')} builds in a few minutes:")
    print("  gh run watch $(gh run list --workflow release.yml --limit 1 --json databaseId --jq '.[0].databaseId')")


if __name__ == "__main__":
    main()
