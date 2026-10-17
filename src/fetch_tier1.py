"""
fetch_tier1.py - put the tier-1 data bundle on a machine that has no archive (the zone).

    python fetch_tier1.py https://github.com/<owner>/<repo>/releases/download/<tag>/smac-tier1-<date>.tar.gz
    python fetch_tier1.py /path/to/smac-tier1-<date>.tar.gz          # a local copy works too

Tier 1 is the small, archive-derived data that get_arrival_prediction needs for the
lookup residual quantiles, the ghost risk and the crowding field (about 11 MB):

    rt_stats.db                                   residual and ghost strata (rtdata.py)
    aim2/crowding_table.npz                       crowding prior per route x stop x band (crowding.py)
    aim2/capacity_table.npz, aim2/demand_table.npz    the tables it was built from
    aim2/results/occupancy-v1/crowding.json       the no-seat model and its cut points
    aim2/results/occupancy-v1/no_seat_lgbm_no_dwell.txt

A tier-3 bundle (manifest tier 3) carries one more file, which makes the Monte Carlo of
assess_journey_feasibility draw from real observed delays on a machine without arrivals.db:

    delay_samples.db                              arrivals.db thinned per stratum (aim2/export_tier3.py)

Both tiers are accepted; the manifest's `tier` says which files must be present.

The bundle is built on the author's machine by aim2/bundle_tier1.py and carries a
MANIFEST.json of sha256 sums. This script downloads it (or reads a local file), checks
every member against the manifest, and unpacks it into src/.cache/tier1/ in exactly the
layout rtdata.py and crowding.py look for when SMAC_STATS_DB / SMAC_AIM2_DIR are unset
and the archive folder is absent. It writes nowhere else: the zone's mcp-agent.toml
lists src/.cache/ as the only writable folder. Exit status 2 on a checksum or manifest
mismatch, 1 on any other failure, 0 when the files are in place.

Standard library only, so it runs in the deployed venv as it is.

What it does NOT provide: prediction_stability, the LightGBM intervals and the observed
headways all need the live revision archive (seq_rt.db, the full arrivals.db), which stays
on the laptop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
CACHE_DIR = SRC_DIR / ".cache"
TIER1_DIR = CACHE_DIR / "tier1"
MANIFEST_NAME = "MANIFEST.json"
BUNDLE_TIER = 1          # the base tier; a bundle that also carries the delay export is tier 3
TIER3 = 3
ACCEPTED_TIERS = (BUNDLE_TIER, TIER3)

# The complete contents of a tier-1 bundle, as paths inside the archive. The bundler
# packs exactly these and nothing else; the fetcher rejects a bundle that carries
# anything else or that misses one of them.
TIER1_FILES = (
    "rt_stats.db",
    "aim2/crowding_table.npz",
    "aim2/capacity_table.npz",
    "aim2/demand_table.npz",
    "aim2/results/occupancy-v1/crowding.json",
    "aim2/results/occupancy-v1/no_seat_lgbm_no_dwell.txt",
)
# What a tier-3 bundle adds (rtdata.DELAY_EXPORT_DB reads it at TIER1_DIR/delay_samples.db).
TIER3_FILES = ("delay_samples.db",)
CHUNK = 1 << 20


class BundleError(Exception):
    """A bundle that cannot be trusted: wrong members, wrong sums, wrong manifest."""


def files_for_tier(tier) -> tuple[str, ...]:
    """Exactly the members a bundle of this tier must carry, in manifest order."""
    if tier not in ACCEPTED_TIERS:
        raise BundleError(f"not a tier-{BUNDLE_TIER} or tier-{TIER3} bundle: tier={tier!r}")
    return TIER1_FILES + (TIER3_FILES if tier == TIER3 else ())


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, into: Path) -> Path:
    """Stream the bundle to a file under src/.cache/. A bearer token in TIER1_TOKEN is sent
    when set (a release asset on a private repository, fetched through the GitHub API
    asset URL); the value is never printed."""
    name = os.path.basename(url.split("?", 1)[0]) or "bundle.tar.gz"
    target = into / name
    headers = {"Accept": "application/octet-stream", "User-Agent": "smac-fetch-tier1"}
    token = os.environ.get("TIER1_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp, open(target, "wb") as out:
        shutil.copyfileobj(resp, out, CHUNK)
    return target


def _safe_member(m: tarfile.TarInfo) -> bool:
    name = m.name
    return (m.isfile() and not name.startswith(("/", "../")) and "/../" not in name
            and not Path(name).is_absolute())


def verify_and_unpack(bundle: Path, dest: Path) -> dict:
    """Check the bundle against its manifest and move its files into dest.

    Every member is extracted into a staging folder beside dest and hashed on the way;
    nothing reaches dest until every sum has matched. Returns the manifest."""
    dest = dest.resolve()
    cache = CACHE_DIR.resolve()
    if cache != dest and cache not in dest.parents:
        raise BundleError(f"refusing to write outside {cache}: {dest}")
    created = not dest.exists()
    dest.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=dest))
    try:
        return _unpack(bundle, dest, staging)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if created and not any(dest.iterdir()):       # nothing landed: leave no empty folder behind
            dest.rmdir()


def _unpack(bundle: Path, dest: Path, staging: Path) -> dict:
    with tarfile.open(bundle, "r:gz") as tar:
        members = {m.name: m for m in tar.getmembers() if not m.isdir()}   # folders carry no data
        if MANIFEST_NAME not in members:
            raise BundleError(f"no {MANIFEST_NAME} in the bundle")
        manifest = json.load(tar.extractfile(members[MANIFEST_NAME]))
        tier = manifest.get("tier")
        files = files_for_tier(tier)
        listed = manifest.get("files") or {}
        expected = set(files)
        if set(listed) != expected:
            raise BundleError(f"manifest does not name exactly the tier-{tier} files; "
                              f"missing={sorted(expected - set(listed))} extra={sorted(set(listed) - expected)}")
        present = set(members) - {MANIFEST_NAME}
        if present != expected:
            raise BundleError(f"bundle members do not match the tier-{tier} list; "
                              f"missing={sorted(expected - present)} extra={sorted(present - expected)}")
        for name in files:
            m = members[name]
            if not _safe_member(m):
                raise BundleError(f"unsafe member: {name}")
            want = listed[name]
            out = staging / name
            out.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with tar.extractfile(m) as src, open(out, "wb") as dst:
                for block in iter(lambda: src.read(CHUNK), b""):
                    h.update(block)
                    dst.write(block)
            if out.stat().st_size != int(want["size"]):
                raise BundleError(f"size mismatch for {name}: {out.stat().st_size} != {want['size']}")
            if h.hexdigest() != want["sha256"]:
                raise BundleError(f"sha256 mismatch for {name}")
    # every sum matched: move the files into place, one by one, replacing old copies
    for name in files:
        final = dest / name
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging / name, final)
    for name in set(TIER3_FILES) - expected:        # a tier-1 bundle replaces a tier-3 one whole
        (dest / name).unlink(missing_ok=True)
    (dest / "BUNDLE.json").write_text(json.dumps({
        "bundle": bundle.name, "bundle_sha256": sha256_of(bundle),
        "built_at": manifest.get("built_at"), "tier": tier,
        "files": {k: v["sha256"][:12] for k, v in listed.items()},
    }, indent=1))
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download and verify the tier-1 or tier-3 data bundle into src/.cache/tier1/")
    ap.add_argument("source", help="URL (http/https) or local path of smac-tier1-<date>.tar.gz")
    ap.add_argument("--dest", default=str(TIER1_DIR),
                    help=f"where to unpack; must be under {CACHE_DIR} (default: {TIER1_DIR})")
    ap.add_argument("--keep", action="store_true", help="keep the downloaded archive next to the unpacked files")
    args = ap.parse_args(argv)

    dest = Path(args.dest)
    downloaded = None
    try:
        if args.source.startswith(("http://", "https://")):
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            incoming = Path(tempfile.mkdtemp(prefix=".incoming-", dir=CACHE_DIR))
            print(f"downloading {args.source}")
            bundle = downloaded = _download(args.source, incoming)
        else:
            bundle = Path(args.source)
            if not bundle.is_file():
                print(f"no such file: {bundle}", file=sys.stderr)
                return 1
        print(f"bundle {bundle.name}: {bundle.stat().st_size / 1e6:.1f} MB, sha256 {sha256_of(bundle)[:16]}...")
        manifest = verify_and_unpack(bundle, dest)
    except BundleError as ex:
        print(f"REJECTED: {ex}", file=sys.stderr)
        return 2
    except (OSError, tarfile.TarError, json.JSONDecodeError, KeyError, ValueError) as ex:
        print(f"failed: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 1
    finally:
        if downloaded is not None:
            if args.keep:
                try:
                    os.replace(downloaded, dest / downloaded.name)
                except OSError:
                    pass
            shutil.rmtree(downloaded.parent, ignore_errors=True)

    print(f"OK: tier-{manifest.get('tier')} bundle built {manifest.get('built_at')} unpacked into {dest}")
    for name in files_for_tier(manifest.get("tier")):
        print(f"  {name:55s} {int(manifest['files'][name]['size']) / 1e6:6.2f} MB")
    print("restart the agent to pick the files up (on the zone: sudo systemctl restart mcp-agent)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
