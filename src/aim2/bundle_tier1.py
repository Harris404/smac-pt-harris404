"""
aim2/bundle_tier1.py - pack the tier-1 data bundle on the author's machine.

    cd src && .venv/bin/python aim2/bundle_tier1.py            # -> ../bundles/smac-tier1-<YYYY-MM-DD>.tar.gz
    cd src && .venv/bin/python aim2/bundle_tier1.py --out /somewhere --force

Tier 1 is the small, archive-derived data behind get_arrival_prediction's lookup
residual quantiles, ghost risk and crowding field: rt_stats.db beside the archive, the
three data/aim2/*_table.npz tables and results/occupancy-v1/{crowding.json,
no_seat_lgbm_no_dwell.txt}. The list lives in fetch_tier1.TIER1_FILES, which the zone-side
fetcher checks against; this script packs exactly those six files and refuses to pack
anything else (there is no option to add a file). The bundle carries MANIFEST.json with
the sha256 sum and size of every member.

rt_stats.db is copied through SQLite's backup API, so the copy is consistent even if the
nightly rtstats-refresh job is rewriting it. The output folder (bundles/ at the repository
root by default) is git-ignored: bundles are release assets, not commits.

Tier 3: when bundles/delay_samples.db exists (built by aim2/export_tier3.py from
arrivals.db) it is packed too and the manifest says tier 3; without it the bundle is a
tier-1 bundle as before. --tier1-only leaves it out on purpose. The bundle name is the
same either way; fetch_tier1.py reads the tier from the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
import tarfile
import tempfile
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))

import crowding                                                    # noqa: E402
import rtdata                                                      # noqa: E402
from fetch_tier1 import (BUNDLE_TIER, TIER3, MANIFEST_NAME, TIER1_FILES, TIER3_FILES,   # noqa: E402
                         CACHE_DIR, sha256_of)

DEFAULT_OUT = SRC.parent / "bundles"
DEFAULT_DELAY_EXPORT = DEFAULT_OUT / "delay_samples.db"      # written by aim2/export_tier3.py


def sources(delay_export: Path | None = DEFAULT_DELAY_EXPORT) -> dict[str, Path]:
    """Where each file lives on this machine: the tier-1 files from the same places the
    agent reads them, plus the tier-3 delay export when the given file exists."""
    aim2 = crowding.AIM2
    paths = {name: (rtdata.STATS_DB if name == "rt_stats.db" else aim2 / name.split("/", 1)[1])
             for name in TIER1_FILES}
    if delay_export is not None and delay_export.is_file():
        paths[TIER3_FILES[0]] = delay_export
    cache = CACHE_DIR.resolve()
    for name, p in paths.items():
        if cache in p.resolve().parents:
            raise SystemExit(f"refusing to bundle a fetched copy: {name} resolves under {cache}")
    return paths


def _check_consistent(paths: dict[str, Path]) -> None:
    cfg = json.loads(paths["aim2/results/occupancy-v1/crowding.json"].read_text())
    model = cfg.get("model_file")
    if model != "no_seat_lgbm_no_dwell.txt":
        raise SystemExit(f"crowding.json names model_file={model!r}; tier 1 packs no_seat_lgbm_no_dwell.txt only")
    cx = sqlite3.connect(f"file:{paths['rt_stats.db']}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in cx.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        cx.close()
    missing = {"stats", "ghost", "ghost_routes"} - tables
    if missing:
        raise SystemExit(f"rt_stats.db lacks tables {sorted(missing)}; build it first (rtdata.build_residual_stats, ghost_study.py --build)")
    export = paths.get(TIER3_FILES[0])
    if export is not None:
        cx = sqlite3.connect(f"file:{export}?mode=ro", uri=True)
        try:
            tables = {r[0] for r in cx.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            missing = {"delay_samples", "origin_samples", "network_pool", "meta"} - tables
            if missing:
                raise SystemExit(f"delay_samples.db lacks tables {sorted(missing)}; rebuild it with aim2/export_tier3.py")
            n = cx.execute("SELECT COUNT(*) FROM delay_samples").fetchone()[0]
            if not n:
                raise SystemExit("delay_samples.db holds no strata; rebuild it with aim2/export_tier3.py")
            meta = dict(cx.execute("SELECT key, value FROM meta"))
        finally:
            cx.close()
        print(f"tier 3: delay_samples.db built {meta.get('built_at')} from archive of {meta.get('source_mtime')}, "
              f"{n:,} arrival strata, {meta.get('per_stratum')} samples per stratum at most")


def build(out_dir: Path, force: bool = False, date: str | None = None,
          delay_export: Path | None = DEFAULT_DELAY_EXPORT) -> Path:
    paths = sources(delay_export)
    for name, p in paths.items():
        if not p.is_file():
            raise SystemExit(f"missing tier-1 source for {name}: {p}")
    _check_consistent(paths)
    files = tuple(paths)                              # TIER1_FILES, then delay_samples.db when present
    tier = TIER3 if TIER3_FILES[0] in paths else BUNDLE_TIER
    date = date or time.strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"smac-tier1-{date}.tar.gz"
    if target.exists() and not force:
        raise SystemExit(f"{target} exists; pass --force to replace it")

    staging = Path(tempfile.mkdtemp(prefix="smac-tier1-"))
    try:
        manifest = {"tier": tier, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "layout": "rt_stats.db (and delay_samples.db, tier 3) at the top; aim2/ as SMAC_AIM2_DIR",
                    "files": {}}
        for name in files:
            dst = staging / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith(".db"):                 # rt_stats.db, delay_samples.db: consistent copies
                src_cx = sqlite3.connect(f"file:{paths[name]}?mode=ro", uri=True)
                dst_cx = sqlite3.connect(dst)
                try:
                    src_cx.backup(dst_cx)
                finally:
                    dst_cx.close(); src_cx.close()
            else:
                shutil.copyfile(paths[name], dst)
            manifest["files"][name] = {"sha256": sha256_of(dst), "size": dst.stat().st_size,
                                       "source": str(paths[name])}
        (staging / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1))
        tmp = target.with_suffix(".tmp")
        with tarfile.open(tmp, "w:gz") as tar:
            tar.add(staging / MANIFEST_NAME, arcname=MANIFEST_NAME)
            for name in files:                           # exactly the manifest, nothing else
                tar.add(staging / name, arcname=name)
        tmp.replace(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    print(f"wrote tier-{tier} bundle {target} ({target.stat().st_size / 1e6:.1f} MB), sha256 {sha256_of(target)}")
    for name, meta in manifest["files"].items():
        print(f"  {name:55s} {meta['size'] / 1e6:6.2f} MB  {meta['sha256'][:12]}  <- {meta['source']}")
    return target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack rt_stats.db, the aim2 tables, the crowding model and (tier 3) delay_samples.db into smac-tier1-<date>.tar.gz")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"output folder (default {DEFAULT_OUT}, git-ignored)")
    ap.add_argument("--date", help="date in the file name (default: today)")
    ap.add_argument("--force", action="store_true", help="replace an existing bundle of the same name")
    ap.add_argument("--delay-export", default=str(DEFAULT_DELAY_EXPORT),
                    help=f"tier-3 delay_samples.db to include when it exists (default {DEFAULT_DELAY_EXPORT})")
    ap.add_argument("--tier1-only", action="store_true", help="leave delay_samples.db out even if it exists")
    args = ap.parse_args(argv)
    build(Path(args.out), force=args.force, date=args.date,
          delay_export=None if args.tier1_only else Path(args.delay_export))
    return 0


if __name__ == "__main__":
    sys.exit(main())
