"""
aim2/bundle_tier1.py - pack the tier-1 data bundle on the author's machine.

    cd src && .venv/bin/python aim2/bundle_tier1.py            # -> ../bundles/smac-tier1-<YYYY-MM-DD>.tar.gz
    cd src && .venv/bin/python aim2/bundle_tier1.py --out /somewhere --force

Tier 1 is the small, archive-derived data behind get_arrival_prediction's lookup
residual quantiles, ghost risk and crowding field: rt_stats.db beside the archive, the
three data/aim2/*_table.npz tables and results/occupancy-v1/{crowding.json,
no_seat_lgbm_no_dwell.txt}. The list lives in fetch_tier1.TIER1_FILES, which the server-side
fetcher checks against; this script packs exactly those six files and refuses to pack
anything else (there is no option to add a file). The bundle carries MANIFEST.json with
the sha256 sum and size of every member.

rt_stats.db is copied through SQLite's backup API, so the copy is consistent even if the
nightly rtstats-refresh job is rewriting it. The output folder (bundles/ at the repository
root by default) is git-ignored: bundles are release assets, not commits.

Tier 3: when bundles/delay_samples.db exists (built by aim2/export_tier3.py from
arrivals.db: the delay samples and, since 17 Oct 2026, the observed-headway tables of
aim2/export_headways.py) it is packed too and the manifest says tier 3; without it the
bundle is a tier-1 bundle as before. --tier1-only leaves it out on purpose. The bundle name is the
same either way; fetch_tier1.py reads the tier from the manifest.

Tier 2 (--tier2): the served LightGBM run named by data/aim2/live/model.json (the three
boosters, lgbm_context.npz, lgbm_bundle.json - 38 MB), model.json itself, the newest
live/shifts_<date>.json, and the small files aim2/live.py reads beside them (nodes.json,
routes.json, rail_bus_map.json, nodes_static.json when present). The manifest then says
"tier": 2 and lists every tier in "tiers" ([1, 2] or [1, 2, 3]); each file entry carries its
own "tier". On the server the model warms from the agent's feed recorder (recorder.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
from fetch_tier1 import (BUNDLE_TIER, TIER2, TIER3, MANIFEST_NAME, TIER1_FILES, TIER2_FILES,   # noqa: E402
                         TIER2_OPTIONAL, TIER2_MODEL_FILES, TIER3_FILES, CACHE_DIR, sha256_of,
                         check_tier2_names)

DEFAULT_OUT = SRC.parent / "bundles"
DEFAULT_DELAY_EXPORT = DEFAULT_OUT / "delay_samples.db"      # written by aim2/export_tier3.py


def tier2_sources(aim2: Path) -> dict[str, Path]:
    """The tier-2 members and where they live: the run live/model.json names (SMAC_LIVE_DIR
    moves the live folder, as it does for aim2/live.py), the newest shifts file, the node
    files. Raises SystemExit when the deployment is incomplete."""
    live = Path(os.environ.get("SMAC_LIVE_DIR") or aim2 / "live")
    model_json = live / "model.json"
    if not model_json.is_file():
        raise SystemExit(f"--tier2: {model_json} is missing; nothing is deployed")
    m = json.loads(model_json.read_text())
    results = Path(m.get("results", ""))
    if results.is_absolute() or not str(results).startswith("results/live-retrain/"):
        raise SystemExit(f"--tier2: model.json names results={m.get('results')!r}; tier 2 packs "
                         "results/live-retrain/<date> relative to data/aim2 only")
    shifts = sorted(live.glob("shifts_*.json"))
    if not shifts:
        raise SystemExit(f"--tier2: no shifts_<date>.json in {live}")
    paths = {"aim2/live/model.json": model_json,
             f"aim2/live/{shifts[-1].name}": shifts[-1]}
    for f in TIER2_MODEL_FILES:
        paths[f"aim2/{results.as_posix()}/{f}"] = aim2 / results / f
    for name in TIER2_FILES:
        paths.setdefault(name, aim2 / name.split("/", 1)[1])
    for name in TIER2_OPTIONAL:
        if (aim2 / name.split("/", 1)[1]).is_file():
            paths[name] = aim2 / name.split("/", 1)[1]
    check_tier2_names(set(paths) - set(TIER2_FILES))           # the same rule the fetcher applies
    return paths


def sources(delay_export: Path | None = DEFAULT_DELAY_EXPORT, tier2: bool = False) -> dict[str, Path]:
    """Where each file lives on this machine: the tier-1 files from the same places the
    agent reads them, the tier-2 model files when asked, plus the tier-3 delay export when
    the given file exists."""
    aim2 = crowding.AIM2
    paths = {name: (rtdata.STATS_DB if name == "rt_stats.db" else aim2 / name.split("/", 1)[1])
             for name in TIER1_FILES}
    if tier2:
        paths.update(tier2_sources(aim2))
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
            missing = {"delay_samples", "origin_samples", "network_pool", "meta",
                       "headway_stats", "headway_route"} - tables
            if missing:
                raise SystemExit(f"delay_samples.db lacks tables {sorted(missing)}; rebuild it with aim2/export_tier3.py "
                                 "(aim2/export_headways.py adds the headway tables to an existing file)")
            n = cx.execute("SELECT COUNT(*) FROM delay_samples").fetchone()[0]
            if not n:
                raise SystemExit("delay_samples.db holds no strata; rebuild it with aim2/export_tier3.py")
            n_hw = cx.execute("SELECT COUNT(*) FROM headway_stats").fetchone()[0]
            if not n_hw:
                raise SystemExit("delay_samples.db holds no headway strata; rebuild it with aim2/export_headways.py")
            meta = dict(cx.execute("SELECT key, value FROM meta"))
        finally:
            cx.close()
        print(f"tier 3: delay_samples.db built {meta.get('built_at')} from archive of {meta.get('source_mtime')}, "
              f"{n:,} arrival strata, {meta.get('per_stratum')} samples per stratum at most; "
              f"{n_hw:,} headway strata over the last {meta.get('headway_days')} days")
    if "aim2/live/model.json" in paths:
        run = [n for n in paths if n.endswith("/lgbm_bundle.json")][0]
        b = json.loads(paths[run].read_text())
        if b.get("kind") != "lgbm" or "run_id" not in b:
            raise SystemExit(f"{paths[run]} is not a bound LightGBM bundle")
        shifts = [n for n in paths if "/shifts_" in n][0]
        sh = json.loads(paths[shifts].read_text())
        if sh.get("scheme") != "density_horizon" or "shifts" not in sh:
            raise SystemExit(f"{paths[shifts]} is not a density x horizon shift file")
        print(f"tier 2: run {b['run_id'][:8]} from {run.rsplit('/', 1)[0]}, trained "
              f"{b['days']['train'][0]}..{b['days']['train'][-1]}, shifts {shifts.rsplit('/', 1)[1]} "
              f"fitted on {sh.get('fitted_on', ['?'])[-1]}")


def _tier_of(name: str) -> int:
    if name in TIER1_FILES:
        return BUNDLE_TIER
    return TIER3 if name in TIER3_FILES else TIER2


def build(out_dir: Path, force: bool = False, date: str | None = None,
          delay_export: Path | None = DEFAULT_DELAY_EXPORT, tier2: bool = False) -> Path:
    paths = sources(delay_export, tier2=tier2)
    for name, p in paths.items():
        if not p.is_file():
            raise SystemExit(f"missing tier-{_tier_of(name)} source for {name}: {p}")
    _check_consistent(paths)
    files = tuple(paths)                 # TIER1_FILES, then the tier-2 members, then delay_samples.db
    tiers = sorted({_tier_of(n) for n in files})
    tier = TIER2 if tier2 else (TIER3 if TIER3 in tiers else BUNDLE_TIER)
    date = date or time.strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"smac-tier1-{date}.tar.gz"
    if target.exists() and not force:
        raise SystemExit(f"{target} exists; pass --force to replace it")

    staging = Path(tempfile.mkdtemp(prefix="smac-tier1-"))
    try:
        manifest = {"tier": tier, "tiers": tiers, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "layout": "rt_stats.db (and delay_samples.db, tier 3) at the top; aim2/ as SMAC_AIM2_DIR "
                              "(tier 2 adds results/live-retrain/<date>/, live/ and the node files in it)",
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
                                       "tier": _tier_of(name), "source": str(paths[name])}
        (staging / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1))
        tmp = target.with_suffix(".tmp")
        with tarfile.open(tmp, "w:gz") as tar:
            tar.add(staging / MANIFEST_NAME, arcname=MANIFEST_NAME)
            for name in files:                           # exactly the manifest, nothing else
                tar.add(staging / name, arcname=name)
        tmp.replace(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    print(f"wrote tier-{tier} bundle (tiers {tiers}) {target} ({target.stat().st_size / 1e6:.1f} MB), sha256 {sha256_of(target)}")
    for name, meta in manifest["files"].items():
        print(f"  {name:55s} {meta['size'] / 1e6:6.2f} MB  {meta['sha256'][:12]}  <- {meta['source']}")
    return target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack rt_stats.db, the aim2 tables, the crowding model, (--tier2) the served LightGBM run and (tier 3) delay_samples.db into smac-tier1-<date>.tar.gz")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"output folder (default {DEFAULT_OUT}, git-ignored)")
    ap.add_argument("--date", help="date in the file name (default: today)")
    ap.add_argument("--force", action="store_true", help="replace an existing bundle of the same name")
    ap.add_argument("--delay-export", default=str(DEFAULT_DELAY_EXPORT),
                    help=f"tier-3 delay_samples.db to include when it exists (default {DEFAULT_DELAY_EXPORT})")
    ap.add_argument("--tier1-only", action="store_true", help="leave delay_samples.db out even if it exists")
    ap.add_argument("--tier2", action="store_true",
                    help="also pack the served LightGBM run named by live/model.json, model.json, the newest shifts file and the node files (manifest tier 2)")
    args = ap.parse_args(argv)
    build(Path(args.out), force=args.force, date=args.date,
          delay_export=None if args.tier1_only else Path(args.delay_export), tier2=args.tier2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
