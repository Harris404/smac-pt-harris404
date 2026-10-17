"""
aim2/publish_bundle.py - rebuild the zone's data bundle and push it to the rolling release.

    cd src && .venv/bin/python aim2/publish_bundle.py              # build + upload
    cd src && .venv/bin/python aim2/publish_bundle.py --dry-run    # build, print the gh commands
    cd src && .venv/bin/python aim2/publish_bundle.py --no-build   # upload the bundle already in bundles/

The laptop side of the automated bundle path. Every morning after aim2/live_calibrate.py
has written the day's shifts (launchd au.edu.uq.reit7820.calibrate, 04:30, done by about
04:50) this script, scheduled by ops/au.edu.uq.reit7820.bundle.plist at 05:00:

1. waits while a calibration is still running (up to --wait-calibrate minutes), so the
   bundle carries today's shifts and not yesterday's;
2. rebuilds bundles/smac-tier1-<today>.tar.gz with bundle_tier1.build(--tier2 --force):
   rt_stats.db, the aim2 tables, the served LightGBM run, the newest shifts file,
   delay_samples.db when it exists;
3. uploads it to the GitHub release tagged `zone-bundle` on the course repository under
   the fixed asset name smac-tier1-latest.tar.gz, with the bundle's MANIFEST.json beside
   it (`gh release upload --clobber`, so the two assets are replaced in place and the
   release keeps one address), and rewrites the release notes with the build time and
   sha256. The release is created once with `gh release create zone-bundle` when it does
   not exist yet.

On the zone, src/bundle_refresh.py polls that release's MANIFEST.json and installs the
bundle when its sums changed; nothing else is needed there. `gh` must be logged in as an
account with write access to the repository (`gh auth status`); --dry-run runs the build
and the read-only `gh release view` and prints the commands it would run instead of
running them. No token is ever printed: gh keeps its own.

Log: data/collector/bundle-publish.log (the plist); exit status 1 on any failure, so the
log says which step.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))

from fetch_tier1 import DEFAULT_ASSET, MANIFEST_NAME, sha256_of          # noqa: E402

REPO = os.environ.get("SMAC_BUNDLE_REPO", "uq-smart-mobility-collective/smac-pt-harris404")
TAG = os.environ.get("SMAC_BUNDLE_TAG", "zone-bundle")
BUNDLES = SRC.parent / "bundles"
CALIBRATE_MARKS = ("aim2/live_calibrate.py", "live-calibrate.sh")    # what pgrep looks for


def gh_path() -> str:
    """launchd jobs run with a minimal PATH; Homebrew's gh is the usual install."""
    found = shutil.which("gh")
    if found:
        return found
    for p in ("/opt/homebrew/bin/gh", "/usr/local/bin/gh"):
        if os.access(p, os.X_OK):
            return p
    raise SystemExit("gh (the GitHub CLI) is not installed or not on PATH")


def calibrate_running() -> bool:
    for mark in CALIBRATE_MARKS:
        if subprocess.run(["pgrep", "-f", mark], capture_output=True).returncode == 0:
            return True
    return False


def wait_for_calibrate(max_minutes: float) -> None:
    deadline = time.time() + max_minutes * 60
    waited = False
    while calibrate_running():
        if time.time() > deadline:
            print(f"calibration still running after {max_minutes:.0f} min; bundling what is there", flush=True)
            return
        if not waited:
            print("a calibration is running; waiting for it so the bundle carries today's shifts", flush=True)
            waited = True
        time.sleep(60)
    if waited:
        print("calibration finished", flush=True)


def build_bundle() -> Path:
    from aim2 import bundle_tier1
    return bundle_tier1.build(BUNDLES, force=True, tier2=True)


def newest_bundle() -> Path:
    files = sorted(BUNDLES.glob("smac-tier1-*.tar.gz"))
    if not files:
        raise SystemExit(f"no bundle in {BUNDLES}; run without --no-build")
    return files[-1]


def stage(bundle: Path, into: Path) -> tuple[Path, Path, dict]:
    """The two assets under their release names: the bundle as smac-tier1-latest.tar.gz and
    its own MANIFEST.json extracted beside it. Returns (bundle, manifest, manifest dict)."""
    asset = into / DEFAULT_ASSET
    shutil.copyfile(bundle, asset)
    with tarfile.open(bundle, "r:gz") as tar:
        manifest = json.load(tar.extractfile(MANIFEST_NAME))
    manifest_path = into / MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return asset, manifest_path, manifest


def run(cmd: list[str], dry_run: bool, **kw) -> subprocess.CompletedProcess | None:
    print(("would run: " if dry_run else "running: ") + shlex.join(cmd), flush=True)
    if dry_run:
        return None
    return subprocess.run(cmd, check=True, **kw)


def publish(bundle: Path, dry_run: bool, repo: str = REPO, tag: str = TAG) -> None:
    gh = gh_path()
    exists = subprocess.run([gh, "release", "view", tag, "--repo", repo],
                            capture_output=True, text=True).returncode == 0
    print(f"release {tag} on {repo}: {'exists' if exists else 'missing, will be created'}", flush=True)
    with tempfile.TemporaryDirectory(prefix="smac-publish-") as tmp:
        asset, manifest_path, manifest = stage(bundle, Path(tmp))
        digest = sha256_of(bundle)
        shifts = [n for n in manifest["files"] if "/shifts_" in n]
        notes = (f"Rolling data bundle for the zone, replaced in place by aim2/publish_bundle.py. "
                 f"Built {manifest.get('built_at')} from {bundle.name}, tiers {manifest.get('tiers')}, "
                 f"{bundle.stat().st_size / 1e6:.1f} MB, sha256 {digest}"
                 + (f", shifts {shifts[0].rsplit('/', 1)[1]}" if shifts else "")
                 + f". The zone follows it with SMAC_BUNDLE_URL=https://api.github.com/repos/{repo}/releases/tags/{tag}.")
        if not exists:
            run([gh, "release", "create", tag, "--repo", repo, "--title", "zone data bundle (rolling)",
                 "--notes", notes, "--latest=false"], dry_run)
        # the bundle first, the manifest last: a zone that reads in between sees the old
        # manifest with the old bundle, or the new manifest with the new bundle
        run([gh, "release", "upload", tag, str(asset), "--clobber", "--repo", repo], dry_run)
        run([gh, "release", "upload", tag, str(manifest_path), "--clobber", "--repo", repo], dry_run)
        if exists:
            run([gh, "release", "edit", tag, "--repo", repo, "--notes", notes], dry_run)
    print(f"{'would publish' if dry_run else 'published'} {bundle.name} as {DEFAULT_ASSET} + {MANIFEST_NAME} "
          f"on release {tag} (sha256 {digest[:16]}...)", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rebuild the zone bundle and upload it to the rolling GitHub release")
    ap.add_argument("--dry-run", action="store_true", help="build, then print the gh commands instead of running them")
    ap.add_argument("--no-build", action="store_true", help="upload the newest bundle in bundles/ as it is")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--wait-calibrate", type=float, default=45,
                    help="minutes to wait for a running calibration before building (default 45; 0 = no wait)")
    args = ap.parse_args(argv)
    print(f"=== {time.strftime('%F %T')} publish_bundle start", flush=True)
    try:
        if args.no_build:
            bundle = newest_bundle()
        else:
            if args.wait_calibrate > 0:
                wait_for_calibrate(args.wait_calibrate)
            bundle = build_bundle()
        publish(bundle, args.dry_run, args.repo, args.tag)
    except subprocess.CalledProcessError as exc:
        print(f"failed: {shlex.join(exc.cmd)} exited {exc.returncode}", file=sys.stderr, flush=True)
        return 1
    except SystemExit as exc:                      # bundle_tier1 reports its refusals this way
        if exc.code not in (None, 0):
            print(f"failed: {exc.code}", file=sys.stderr, flush=True)
            return 1
    print(f"=== {time.strftime('%F %T')} publish_bundle done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
