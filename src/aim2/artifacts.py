"""Bind frozen predictors, context and row-ordered forecasts from one run.

Mondrian calibration consumes the saved CAL forecasts, not a predictor rebuilt
from mutable training data. Old, unbound result files are deliberately rejected.
Checksums detect accidental mixing/staleness; they are not digital signatures.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path

import numpy as np

from aim2 import data as D, metrics as M

VERSION = "bound-calibration-v1"


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dataset_digest(d: dict) -> str:
    """Include labels, inputs, derived fields, dates, dtype and row order."""
    h = hashlib.sha256(json.dumps(d["days"], separators=(",", ":")).encode())
    for key in sorted(k for k in d if k != "days"):
        a = np.ascontiguousarray(d[key])
        if a.dtype.hasobject:
            raise ValueError(f"Object data cannot be fingerprinted: {key}")
        h.update(json.dumps([key, a.dtype.str, a.shape]).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def checked_tag(tag: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError("Artifact tag must contain only letters, digits, '_' or '-'")
    return tag


def _entry(root: Path, name: str) -> dict:
    if Path(name).name != name:
        raise ValueError("Artifact filenames must be local basenames")
    return {"file": name, "sha256": file_digest(root / name)}


def _verify(root: Path, entry: dict) -> Path:
    name = entry["file"]
    if Path(name).name != name:
        raise ValueError("Artifact filenames must be local basenames")
    path = root / name
    if not path.is_file() or file_digest(path) != entry["sha256"]:
        raise ValueError(f"Stale/mixed artifact: {path}; regenerate the complete run")
    return path


def begin(root, tag, kind, days, models, context, metadata, train, val) -> dict:
    """Call after model selection, before CAL is opened; snapshot fitted state."""
    checked_tag(tag)
    D.validate_split_days(days)
    context_name = f"{tag}_context.npz"
    np.savez_compressed(root / context_name, **context)
    return {"artifact_version": VERSION, "run_id": str(uuid.uuid4()), "tag": tag,
            "kind": kind, "days": days, "feature_version": D.FEATURE_VERSION,
            "tripfeat_version": D.TRIPFEAT_VERSION,
            "protocol": D.evaluation_protocol(), "metadata": metadata,
            "context": _entry(root, context_name),
            "models": [_entry(root, name) for name in models],
            "fit_data": {"train": dataset_digest(train), "val": dataset_digest(val)},
            "predictions": {}}


def save_predictions(root, bundle, split, d, raw, covered=None, **extra):
    if split not in ("cal", "test") or d["days"] != bundle["days"][split]:
        raise ValueError("Prediction split/dates do not match the frozen run")
    if split == "test" and "cal" not in bundle["predictions"]:
        raise ValueError("Save calibration predictions before test predictions")
    n = len(d["y"])
    covered = np.ones(n, bool) if covered is None else np.asarray(covered)
    raw = tuple(np.asarray(q) for q in raw)
    if covered.dtype != np.bool_ or covered.shape != (n,) or any(q.shape != (n,) for q in raw):
        raise ValueError("Predictions/mask must match the full ordered dataset")
    M._ordered(*M._vectors(*(q[covered] for q in raw)))
    digest = dataset_digest(d)
    name = f"{bundle['tag']}_{split}_pred.npz"
    np.savez_compressed(root / name, q10=raw[0], q50=raw[1], q90=raw[2], covered=covered,
                        run_id=bundle["run_id"], dataset_sha256=digest, **extra)
    bundle["predictions"][split] = {**_entry(root, name), "dataset_sha256": digest,
                                      "n_total": n, "n_used": int(covered.sum())}


def finish(root, bundle):
    """Publish a manifest only for a complete, internally consistent run."""
    if set(bundle["predictions"]) != {"cal", "test"}:
        raise ValueError("Incomplete run: need both cal and test predictions")
    for entry in [bundle["context"], *bundle["models"], *bundle["predictions"].values()]:
        _verify(root, entry)
    (root / f"{bundle['tag']}_bundle.json").write_text(json.dumps(bundle, indent=2, allow_nan=False))


def load_bundle(root, tag, days, node_ids, route_ids):
    checked_tag(tag)
    path = root / f"{tag}_bundle.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing bound artifact {path}; retrain with {VERSION}. "
                                "Legacy results cannot be retroactively certified.")
    bundle = json.loads(path.read_text())
    if (bundle.get("artifact_version") != VERSION or bundle.get("tag") != tag
            or bundle.get("days") != days or bundle.get("kind") not in {"lgbm", "stgcn"}
            or set(bundle.get("predictions", {})) != {"cal", "test"}):
        raise ValueError("Artifact version, model tag or split dates differ from this run")
    D.validate_split_days(bundle["days"])
    for entry in bundle["models"]:
        _verify(root, entry)
    with np.load(_verify(root, bundle["context"]), allow_pickle=False) as z:
        context = {k: z[k] for k in z.files}
    if not np.array_equal(context["node_ids"], node_ids) or not np.array_equal(context["route_ids"], route_ids):
        raise ValueError("Node/route identity or ordering changed since model fitting")
    required = ({"strata", "node_mean", "node_std", "route_mean", "density"}
                if bundle["kind"] == "lgbm" else {"strata", "node_static"})
    if not required.issubset(context):
        raise ValueError("Frozen model context is incomplete")
    return bundle, context


def load_predictions(root, bundle, split, d):
    entry = bundle["predictions"][split]
    if d["days"] != bundle["days"][split] or dataset_digest(d) != entry["dataset_sha256"]:
        raise ValueError(f"{split} sample identity/order/labels changed since prediction")
    with np.load(_verify(root, entry), allow_pickle=False) as z:
        if str(z["run_id"]) != bundle["run_id"] or str(z["dataset_sha256"]) != entry["dataset_sha256"]:
            raise ValueError("Prediction file belongs to a different frozen run/dataset")
        raw = tuple(z[k] for k in ("q10", "q50", "q90"))
        covered = z["covered"]
    n = len(d["y"])
    if (n != entry["n_total"] or any(q.shape != (n,) for q in raw)
            or covered.dtype != np.bool_ or covered.shape != (n,)
            or int(covered.sum()) != entry["n_used"]):
        raise ValueError("Prediction shape/coverage does not match its manifest")
    M._ordered(*M._vectors(*(q[covered] for q in raw)))
    return raw, covered
