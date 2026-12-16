"""
fetch_tier1.py - put the tier-1 data bundle on a machine that has no archive (the server).

    python fetch_tier1.py https://api.github.com/repos/<owner>/<repo>/releases/tags/zone-bundle
    python fetch_tier1.py https://github.com/<owner>/<repo>/releases/download/<tag>/smac-tier1-<date>.tar.gz
    python fetch_tier1.py /path/to/smac-tier1-<date>.tar.gz          # a local copy works too

Three source forms. A GitHub release's tag endpoint (the first line; the only form that
works on a private repository, with a token in TIER1_TOKEN): the script reads the
release's asset list and downloads the asset named smac-tier1-latest.tar.gz (--asset
changes the name) through its API URL. A direct https address of the bundle: on a public
repository the browser download address, or any web server. A local file. On the server
bundle_refresh.py uses the same functions to follow the release without a restart.

Tier 1 is the small, archive-derived data that get_arrival_prediction needs for the
lookup residual quantiles, the ghost risk and the crowding field (about 11 MB):

    rt_stats.db                                   residual and ghost strata (rtdata.py)
    aim2/crowding_table.npz                       crowding prior per route x stop x band (crowding.py)
    aim2/capacity_table.npz, aim2/demand_table.npz    the tables it was built from
    aim2/results/occupancy-v1/crowding.json       the no-seat model and its cut points
    aim2/results/occupancy-v1/no_seat_lgbm_no_dwell.txt

A tier-3 bundle (manifest tier 3) carries one more file, which makes the Monte Carlo of
assess_journey_feasibility draw from real observed delays on a machine without arrivals.db
and gives get_headway_regularity (and the missed-transfer wait) the observed headways:

    delay_samples.db                              arrivals.db thinned per stratum (aim2/export_tier3.py),
                                                  plus the precomputed headway tables (aim2/export_headways.py)

A tier-2 bundle (manifest tier 2, built with `bundle_tier1.py --tier2`) also carries the
served LightGBM run and the files aim2/live.py reads beside it, in the data/aim2 layout:

    aim2/results/live-retrain/<date>/lgbm_q10.txt, lgbm_q50.txt, lgbm_q90.txt,
                                     lgbm_context.npz, lgbm_bundle.json      (38 MB)
    aim2/live/model.json                          names that run
    aim2/live/shifts_<date>.json                  the newest daily calibration shifts
    aim2/nodes.json, routes.json, rail_bus_map.json, nodes_static.json (the last optional)

On a machine without the archive the model then warms from the agent's own feed recorder
(recorder.py) and the model block of get_arrival_prediction says "warming" for up to four
hours after every restart, then "warm". The shifts stay as fetched until the next bundle.

All three tiers are accepted; the manifest's `tiers` list (or `tier`, older bundles) says
which files must be present. Tier 2 and tier 3 travel together when both are built.

The bundle is built on the author's machine by aim2/bundle_tier1.py and carries a
MANIFEST.json of sha256 sums. This script downloads it (or reads a local file), checks
every member against the manifest, and unpacks it into src/.cache/tier1/ in exactly the
layout rtdata.py and crowding.py look for when SMAC_STATS_DB / SMAC_AIM2_DIR are unset
and the archive folder is absent. It writes nowhere else: the server's mcp-agent.toml
lists src/.cache/ as the only writable folder. Exit status 2 on a checksum or manifest
mismatch, 1 on any other failure, 0 when the files are in place.

Standard library only, so it runs in the deployed venv as it is.

What it does NOT provide: the confirmed-visit features of the model need the
reconstructed arrivals (arrivals.db), which stay on the laptop; the observed headways
come precomputed (the last few weeks of the archive at build time), not live.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(os.environ.get("SMAC_CACHE_DIR") or SRC_DIR / ".cache")   # as rtdata.CACHE_DIR
TIER1_DIR = CACHE_DIR / "tier1"
MANIFEST_NAME = "MANIFEST.json"
BUNDLE_TIER = 1          # the base tier; a bundle that also carries the delay export is tier 3,
TIER2 = 2                # one that carries the served model is tier 2 (and may carry tier 3 too)
TIER3 = 3
ACCEPTED_TIERS = (BUNDLE_TIER, TIER2, TIER3)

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
# What a tier-2 bundle adds: fixed names, one optional cache, and two dated patterns - the
# served run named by live/model.json (exactly these five files in one folder) and the
# newest shifts file (exactly one). aim2/live.py reads them from TIER1_DIR/aim2 when
# data/aim2 beside the archive is absent (rtdata.AIM2_DIR).
TIER2_FILES = ("aim2/live/model.json", "aim2/nodes.json", "aim2/routes.json", "aim2/rail_bus_map.json")
TIER2_OPTIONAL = ("aim2/nodes_static.json",)
TIER2_MODEL_FILES = ("lgbm_bundle.json", "lgbm_context.npz", "lgbm_q10.txt", "lgbm_q50.txt", "lgbm_q90.txt")
TIER2_RESULTS_RE = re.compile(r"^aim2/(results/live-retrain/\d{4}-\d{2}-\d{2})/(" + "|".join(
    re.escape(f) for f in TIER2_MODEL_FILES) + r")$")
TIER2_SHIFTS_RE = re.compile(r"^aim2/live/shifts_\d{4}-\d{2}-\d{2}\.json$")
TIER2_PREFIXES = ("aim2/live/", "aim2/results/live-retrain/")      # cleared when a bundle without tier 2 lands
CHUNK = 1 << 20
# The rolling release (aim2/publish_bundle.py): a fixed tag with a fixed asset name, and
# MANIFEST.json uploaded beside it so a reader can tell whether the bundle changed without
# downloading it. A source address of this shape is a GitHub release's tag endpoint.
DEFAULT_ASSET = "smac-tier1-latest.tar.gz"
RELEASE_TAG_RE = re.compile(r"^https?://[^/]+/.+/releases/tags/[^/?#]+/?$")


class BundleError(Exception):
    """A bundle that cannot be trusted: wrong members, wrong sums, wrong manifest."""


def tiers_of(manifest: dict) -> tuple[int, ...]:
    """The tiers a manifest declares: its `tiers` list, else the single `tier` (an older
    bundle: 1, or 3 which implies 1). Tier 1 is always among them."""
    tier = manifest.get("tier")
    if tier not in ACCEPTED_TIERS:
        raise BundleError(f"not a tier-1, tier-2 or tier-3 bundle: tier={tier!r}")
    tiers = manifest.get("tiers")
    if tiers is None:
        tiers = [BUNDLE_TIER, tier] if tier != BUNDLE_TIER else [BUNDLE_TIER]
    try:
        tiers = tuple(sorted({int(t) for t in tiers} | {BUNDLE_TIER, int(tier)}))
    except (TypeError, ValueError):
        raise BundleError(f"manifest tiers unreadable: {tiers!r}")
    if any(t not in ACCEPTED_TIERS for t in tiers):
        raise BundleError(f"manifest names tiers outside {ACCEPTED_TIERS}: {tiers}")
    return tiers


def fixed_files_for(tiers) -> tuple[str, ...]:
    """The members with fixed names that a bundle of these tiers must carry, in manifest order."""
    return (TIER1_FILES + (TIER2_FILES if TIER2 in tiers else ())
            + (TIER3_FILES if TIER3 in tiers else ()))


def files_for_tier(tier) -> tuple[str, ...]:
    """Backwards-compatible name: the fixed members of a single-tier manifest."""
    return fixed_files_for(tiers_of({"tier": tier}))


def check_tier2_names(names) -> tuple[str, str]:
    """Validate the dated tier-2 members among `names`: exactly one results folder with all
    five model files and exactly one shifts file. Returns (results folder relative to
    aim2/, shifts member name)."""
    runs: dict[str, set] = {}
    shifts = []
    for n in names:
        m = TIER2_RESULTS_RE.match(n)
        if m:
            runs.setdefault(m.group(1), set()).add(m.group(2))
        elif TIER2_SHIFTS_RE.match(n):
            shifts.append(n)
        elif n not in TIER2_OPTIONAL:
            raise BundleError(f"not a tier-2 member: {n}")
    if len(runs) != 1:
        raise BundleError(f"a tier-2 bundle carries exactly one served run, found {sorted(runs)}")
    (run, present), = runs.items()
    if present != set(TIER2_MODEL_FILES):
        raise BundleError(f"run {run} lacks {sorted(set(TIER2_MODEL_FILES) - present)}")
    if len(shifts) != 1:
        raise BundleError(f"a tier-2 bundle carries exactly one shifts file, found {shifts}")
    return run, shifts[0]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


class _RedirectWithoutToken(urllib.request.HTTPRedirectHandler):
    """urllib re-sends every request header on a redirect. The GitHub API answers an asset
    request with a 302 to a signed storage address on another host, which refuses a
    request that also carries an Authorization header; so the token is dropped whenever a
    redirect leaves the host it was meant for."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


_opener = urllib.request.build_opener(_RedirectWithoutToken)


def open_url(url: str, accept: str = "application/octet-stream", timeout: float = 120):
    """Open a URL for reading. A bearer token in TIER1_TOKEN is sent when set (a private
    repository's release, through the GitHub API); the value is never printed. The Accept
    header is what makes the API hand over an asset's bytes instead of its JSON record."""
    headers = {"Accept": accept, "User-Agent": "smac-fetch-tier1"}
    token = os.environ.get("TIER1_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return _opener.open(urllib.request.Request(url, headers=headers), timeout=timeout)


def release_assets(tag_url: str) -> dict[str, str]:
    """{asset name: API download URL} of the GitHub release at its tag endpoint
    (https://api.github.com/repos/<owner>/<repo>/releases/tags/<tag>). The API URLs work on
    a private repository with TIER1_TOKEN; they change on every re-upload, which is why the
    server is given the tag endpoint and not an asset address."""
    with open_url(tag_url, accept="application/vnd.github+json", timeout=60) as resp:
        release = json.load(resp)
    return {a["name"]: a["url"] for a in release.get("assets", []) if "name" in a and "url" in a}


def resolve_source(url: str, asset: str = DEFAULT_ASSET) -> tuple[str, str]:
    """(bundle URL, manifest URL) for a source address: a release tag endpoint names the
    assets `asset` and MANIFEST.json; any other address is the bundle itself with
    MANIFEST.json expected beside it in the same folder."""
    if RELEASE_TAG_RE.match(url):
        assets = release_assets(url)
        if asset not in assets:
            raise BundleError(f"the release at {url} has no asset {asset}; it has {sorted(assets)}")
        if MANIFEST_NAME not in assets:
            raise BundleError(f"the release at {url} has no {MANIFEST_NAME} asset beside {asset}")
        return assets[asset], assets[MANIFEST_NAME]
    return url, url.rsplit("/", 1)[0] + "/" + MANIFEST_NAME


def download(url: str, into: Path, name: str | None = None) -> Path:
    """Stream the bundle at `url` to a file under src/.cache/ (see open_url for the token)."""
    name = name or os.path.basename(url.split("?", 1)[0]) or "bundle.tar.gz"
    target = into / name
    with open_url(url) as resp, open(target, "wb") as out:
        shutil.copyfileobj(resp, out, CHUNK)
    return target


_download = download            # the earlier name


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
        tiers = tiers_of(manifest)
        fixed = fixed_files_for(tiers)
        listed = manifest.get("files") or {}
        missing = set(fixed) - set(listed)
        if missing:
            raise BundleError(f"manifest lacks tier-{tier} files: {sorted(missing)}")
        extra = set(listed) - set(fixed)
        run = shifts = None
        if TIER2 in tiers:
            run, shifts = check_tier2_names(extra)
        elif extra:
            raise BundleError(f"manifest names files outside the tier-{tier} list: {sorted(extra)}")
        files = tuple(fixed) + tuple(n for n in listed if n not in fixed)   # manifest order
        expected = set(files)
        present = set(members) - {MANIFEST_NAME}
        if present != expected:
            raise BundleError(f"bundle members do not match the manifest; "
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
    if run is not None:                              # model.json must name the run that travelled with it
        try:
            named = json.loads((staging / "aim2/live/model.json").read_text()).get("results")
        except (OSError, ValueError) as ex:
            raise BundleError(f"aim2/live/model.json unreadable: {ex}")
        if str(named).strip("/") != run:
            raise BundleError(f"aim2/live/model.json names {named!r}, the bundle carries {run}")
    # every sum matched: move the files into place, one by one, replacing old copies
    for name in files:
        final = dest / name
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging / name, final)
    for name in set(TIER3_FILES) - expected:        # a tier-1 bundle replaces a tier-3 one whole
        (dest / name).unlink(missing_ok=True)
    # tier 2: older runs and shifts files must not linger (live.py takes the newest shifts
    # by name); a bundle without tier 2 clears the model folders and the node files
    for prefix in TIER2_PREFIXES:
        folder = dest / prefix
        if folder.is_dir():
            for p in sorted(folder.rglob("*"), reverse=True):
                rel = p.relative_to(dest).as_posix()
                if p.is_file() and rel not in expected:
                    p.unlink()
                elif p.is_dir() and not any(p.iterdir()):
                    p.rmdir()
    if TIER2 not in tiers:
        for name in TIER2_FILES + TIER2_OPTIONAL:
            (dest / name).unlink(missing_ok=True)
    (dest / "BUNDLE.json").write_text(json.dumps({
        "bundle": bundle.name, "bundle_sha256": sha256_of(bundle),
        "built_at": manifest.get("built_at"), "tier": tier, "tiers": list(tiers),
        "files": {k: v["sha256"][:12] for k, v in listed.items()},
    }, indent=1))
    manifest["_files"] = files
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download and verify the tier-1, tier-2 or tier-3 data bundle into src/.cache/tier1/")
    ap.add_argument("source", help="URL (http/https) or local path of smac-tier1-<date>.tar.gz")
    ap.add_argument("--dest", default=str(TIER1_DIR),
                    help=f"where to unpack; must be under {CACHE_DIR} (default: {TIER1_DIR})")
    ap.add_argument("--keep", action="store_true", help="keep the downloaded archive next to the unpacked files")
    ap.add_argument("--asset", default=DEFAULT_ASSET,
                    help=f"asset name to take from a release tag endpoint (default {DEFAULT_ASSET})")
    args = ap.parse_args(argv)

    dest = Path(args.dest)
    downloaded = None
    try:
        if args.source.startswith(("http://", "https://")):
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            incoming = Path(tempfile.mkdtemp(prefix=".incoming-", dir=CACHE_DIR))
            url, _manifest_url = resolve_source(args.source, args.asset)
            print(f"downloading {url}" + (f" ({args.asset} of the release {args.source})" if url != args.source else ""))
            bundle = downloaded = download(url, incoming, args.asset if url != args.source else None)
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

    print(f"OK: tier-{manifest.get('tier')} bundle (tiers {list(tiers_of(manifest))}) built "
          f"{manifest.get('built_at')} unpacked into {dest}")
    for name in manifest["_files"]:
        print(f"  {name:55s} {int(manifest['files'][name]['size']) / 1e6:6.2f} MB")
    print("restart the agent to pick the files up (on the server: sudo systemctl restart mcp-agent)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
