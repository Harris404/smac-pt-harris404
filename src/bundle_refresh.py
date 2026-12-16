"""
bundle_refresh.py - keep the server's data bundle current without a restart or a copy by hand.

The server runs the agent as one long-lived service with no cron and no archive; its lookup
quantiles, ghost risk, crowding tables, delay samples, LightGBM run and daily calibration
shifts all arrive in the bundle that aim2/bundle_tier1.py packs and fetch_tier1.py unpacks
into src/.cache/tier1/. On the laptop aim2/publish_bundle.py rebuilds that bundle every
morning after the calibration and uploads it to one rolling GitHub release (tag
`zone-bundle`, asset smac-tier1-latest.tar.gz, MANIFEST.json beside it). This module is
the other end: a daemon thread started by agents/public_transport.py when SMAC_BUNDLE_URL
is set.

    SMAC_BUNDLE_URL        https://api.github.com/repos/<owner>/<repo>/releases/tags/zone-bundle
                           (the release's tag endpoint; the only form that works on a private
                           repository, with a GitHub token in TIER1_TOKEN). A direct address of
                           the bundle works too, with MANIFEST.json expected in the same folder:
                           https://github.com/<owner>/<repo>/releases/download/zone-bundle/smac-tier1-latest.tar.gz
                           on a public repository, or any web server.
    SMAC_BUNDLE_REFRESH_S  seconds between checks (default 21600, six hours; 0 = check once at start)
    SMAC_BUNDLE_ASSET      the asset name on the release (default smac-tier1-latest.tar.gz)
    TIER1_TOKEN            sent as a bearer token (fetch_tier1.open_url); never printed

Each check downloads only MANIFEST.json (a few KB) and compares its sha256 sums with the
installed bundle's (the MANIFEST.json this module keeps in src/.cache/tier1/, or the
12-character prefixes in the BUNDLE.json a hand-run fetch_tier1.py leaves there). Only when
they differ does it download the bundle, verify and unpack it with fetch_tier1's
verify_and_unpack into src/.cache/tier1.new/, check that what arrived is what the manifest
advertised (an upload in progress is tried again next time), and swap: tier1 -> tier1.old,
tier1.new -> tier1, tier1.old removed. Two renames, so a tool call never sees a folder with
half of the files replaced; a call that already has rt_stats.db open finishes on the old
inode. Then the readers follow on their own: rtdata opens rt_stats.db per call, crowding.py
compares file stamps per call, aim2/live.py follows live/model.json in its loop (60 s) and
re-reads the newest shifts file at its next call (live.files_changed() drops its 5-minute
cache), and the in-process delay sample caches are dropped (rtdata.forget_delay_samples).
Any failure is one log line and the installed files stay.

The data paths (rtdata.STATS_DB, AIM2_DIR, live.LIVE_DIR) are resolved when the agent
starts, so on a machine where no bundle was installed yet the first install is logged as
needing one restart; every later bundle is picked up live. Run `fetch_tier1.py <url>`
once before the first start to avoid that (README).

    python bundle_refresh.py --once      # one check from the command line, same log lines
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import fetch_tier1 as ft

BUNDLE_URL = os.environ.get("SMAC_BUNDLE_URL", "").strip()
REFRESH_S = int(os.environ.get("SMAC_BUNDLE_REFRESH_S", str(6 * 3600)))
ASSET = os.environ.get("SMAC_BUNDLE_ASSET", ft.DEFAULT_ASSET)
NEW_DIR = ft.CACHE_DIR / "tier1.new"
OLD_DIR = ft.CACHE_DIR / "tier1.old"

# Read by whoever reports health: when the last check ran, what is installed, the last error.
status: dict = {"url": BUNDLE_URL or None, "checked_at": None, "installed_at": None,
                "installed": None, "error": None}


def _log(msg: str) -> None:
    print(f"bundle: {msg}", flush=True)


def installed_sums(tier1_dir: Path = ft.TIER1_DIR) -> dict[str, str] | None:
    """{member: sha256 (or its 12-character prefix)} of the bundle in place, None when
    nothing is installed. MANIFEST.json is what this module writes beside the files;
    BUNDLE.json is what fetch_tier1.py writes (prefixes only)."""
    try:
        m = json.loads((tier1_dir / ft.MANIFEST_NAME).read_text())
        return {name: str(v["sha256"]) for name, v in (m.get("files") or {}).items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    try:
        b = json.loads((tier1_dir / "BUNDLE.json").read_text())
        return {name: str(v) for name, v in (b.get("files") or {}).items()}
    except (OSError, ValueError, AttributeError):
        return None


def same_bundle(remote: dict[str, str], installed: dict[str, str]) -> bool:
    """True when the installed sums are the advertised ones (prefixes compared as prefixes)."""
    if set(remote) != set(installed):
        return False
    return all(remote[n].startswith(installed[n]) for n in remote)


def remote_manifest(manifest_url: str) -> dict:
    with ft.open_url(manifest_url, timeout=60) as resp:
        manifest = json.load(resp)
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ft.BundleError(f"{manifest_url} is not a bundle manifest")
    return manifest


def _sums(manifest: dict) -> dict[str, str]:
    return {name: str(v["sha256"]) for name, v in manifest["files"].items()}


def install(bundle_url: str, advertised: dict[str, str]) -> dict:
    """Download, verify into tier1.new, swap into tier1. Returns the bundle's manifest.
    Nothing in tier1 changes unless every check passed."""
    ft.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    incoming = Path(tempfile.mkdtemp(prefix=".incoming-", dir=ft.CACHE_DIR))
    try:
        shutil.rmtree(NEW_DIR, ignore_errors=True)
        shutil.rmtree(OLD_DIR, ignore_errors=True)
        t0 = time.time()
        bundle = ft.download(bundle_url, incoming, ASSET)
        _log(f"downloaded {bundle.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f} s; verifying")
        manifest = ft.verify_and_unpack(bundle, NEW_DIR)
        if _sums(manifest) != advertised:
            raise ft.BundleError("the bundle downloaded is not the one its manifest advertises "
                                 "(an upload in progress?); trying again at the next check")
        manifest.pop("_files", None)
        (NEW_DIR / ft.MANIFEST_NAME).write_text(json.dumps(manifest, indent=1))
        manifest["_first"] = _swap_in(NEW_DIR)
        return manifest
    finally:
        shutil.rmtree(incoming, ignore_errors=True)
        shutil.rmtree(NEW_DIR, ignore_errors=True)


def _swap_in(new_dir: Path) -> bool:
    """Make new_dir the live tier1 folder with two renames. Returns True on a first install.

    The previous folder goes to a name of its own (tier1.old-<time>) rather than a fixed
    tier1.old: a bundle put in place by hand with sudo is owned by root, the service cannot
    delete its files, and a fixed name then blocked every later swap with FileExistsError
    (server, 23 Oct 2026). Whatever cannot be removed is left behind and named in the log."""
    first = not ft.TIER1_DIR.exists()
    if not first:
        old = ft.CACHE_DIR / f"tier1.old-{int(time.time())}-{os.getpid()}"
        os.rename(ft.TIER1_DIR, old)
    os.rename(new_dir, ft.TIER1_DIR)
    if not first:
        shutil.rmtree(old, ignore_errors=True)
    leftovers = sorted(p.name for p in ft.CACHE_DIR.glob("tier1.old*") if p.is_dir())
    for name in leftovers:
        shutil.rmtree(ft.CACHE_DIR / name, ignore_errors=True)
    leftovers = sorted(p.name for p in ft.CACHE_DIR.glob("tier1.old*") if p.is_dir())
    if leftovers:
        _log(f"could not remove {', '.join(leftovers)} (owned by another user?); "
             f"harmless, remove by hand: sudo rm -rf {ft.CACHE_DIR}/tier1.old*")
    return first


def _notify_readers() -> None:
    """Drop the caches that would otherwise serve the previous bundle for a while."""
    try:
        from aim2 import live
        live.files_changed()
    except Exception:                                                # noqa: BLE001 - optional
        pass
    try:
        import rtdata
        rtdata.forget_delay_samples()
    except Exception:                                                # noqa: BLE001 - optional
        pass


def check_once(url: str = BUNDLE_URL, asset: str = ASSET) -> bool:
    """One check: True when a new bundle was installed. Raises on any failure."""
    status["checked_at"] = time.time()
    bundle_url, manifest_url = ft.resolve_source(url, asset)
    remote = remote_manifest(manifest_url)
    advertised = _sums(remote)
    installed = installed_sums()
    if installed is not None and same_bundle(advertised, installed):
        status["installed"] = remote.get("built_at")
        status["error"] = None
        _log(f"installed bundle is current (built {remote.get('built_at')}, tiers {remote.get('tiers')})")
        return False
    _log(("no bundle installed yet" if installed is None else "release carries a different bundle")
         + f" (built {remote.get('built_at')}, tiers {remote.get('tiers')}): fetching {bundle_url}")
    manifest = install(bundle_url, advertised)
    status.update(installed=manifest.get("built_at"), installed_at=time.time(), error=None)
    shifts = [n for n in manifest["files"] if "/shifts_" in n]
    _log(f"bundle built {manifest.get('built_at')} swapped into {ft.TIER1_DIR}"
         + (f"; shifts {shifts[0].rsplit('/', 1)[1]}" if shifts else "")
         + ("; first bundle on this machine: the data paths were resolved at start, restart the agent once to use it"
            if manifest.get("_first") else "; readers follow without a restart"))
    if not manifest.get("_first"):
        _notify_readers()
    return True


def _loop() -> None:
    while True:
        try:
            check_once()
        except Exception as exc:                                     # noqa: BLE001 - keep serving
            status["error"] = f"{type(exc).__name__}: {exc}"
            _log(f"refresh failed ({type(exc).__name__}: {exc}); keeping the installed files")
        if REFRESH_S <= 0:
            return
        time.sleep(REFRESH_S)


def start() -> threading.Thread | None:
    """Start the follower when SMAC_BUNDLE_URL is set; None otherwise (laptop, Docker)."""
    if not BUNDLE_URL:
        return None
    _log(f"following {BUNDLE_URL} every {REFRESH_S} s" if REFRESH_S > 0 else f"checking {BUNDLE_URL} once")
    t = threading.Thread(target=_loop, daemon=True, name="bundle-refresh")
    t.start()
    return t


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check the bundle release once and install it when it changed")
    ap.add_argument("--once", action="store_true", help="(the only mode) one check, then exit")
    ap.add_argument("--url", default=BUNDLE_URL, help="release tag endpoint or bundle address (default SMAC_BUNDLE_URL)")
    ap.add_argument("--asset", default=ASSET)
    args = ap.parse_args(argv)
    if not args.url:
        print("no URL: pass --url or set SMAC_BUNDLE_URL", file=sys.stderr)
        return 1
    try:
        check_once(args.url, args.asset)
    except ft.BundleError as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:                                         # noqa: BLE001
        print(f"failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
