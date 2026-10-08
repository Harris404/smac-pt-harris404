"""
review/demo.py - the Progress Review page: everything built this semester on one screen,
with the agent answering free-text questions live.

    python review/demo.py            # http://127.0.0.1:8090   (needs the PT agent on :8001)

Tabs: Live agent (a question typed on the spot -> the model picks a tool from the served
descriptions -> the tool runs on the live feed -> the passenger reply, with the trace),
Aim 1 (instability, live stability now), Aim 2 (residual model results from the result
files, the served model's state), Aim 3 (description ablation, transcripts), Pipeline
(collectors, jobs, data volumes, W&B) and the blocker.

The model answering is whatever key docker/.env holds: gpt-* through the OpenAI Responses
API, claude-* through the Anthropic API - the same agent classes as aim3/ablation.py, so a
live answer here is exactly one ablation record.
"""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
ROOT = HERE.parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(SRC))
from aim3 import conditions as CO, ablation as AB          # noqa: E402

PT_URL = os.environ.get("PT_URL", "http://127.0.0.1:8001/mcp")
TZ = timezone(timedelta(hours=10))
V8 = DATA / "aim2" / "results" / "causal-v8" / "independent-cal-v1" / "bound-calibration-v1"
WANDB_PROJECT = "https://wandb.ai/april404/reit7820-eval"

AB.load_env_file()
_tools_cache: dict = {}
_overview_cache: dict = {"at": 0.0, "body": None}


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def background() -> dict:
    """The talk's opening: the pain point, the gaps, the literature by role, the three aims."""
    return {
        "pain": ["Translink's feed gives every bus one arrival time and nothing about how sure it is.",
                 "Half of all predictions are still materially wrong seven minutes before the bus arrives; some buses never arrive.",
                 "A passenger, or an agent calling another agent, cannot make a decision on a single number - uncertainty has to cross the interface."],
        "gaps": [{"id": "Gap 1", "kind": "missing topic, validation", "text": "Prediction instability in a live GTFS-RT feed has not been characterised; the operator's own punctuality figure hides what passengers experience at the platform."},
                 {"id": "Gap 2", "kind": "methods, validation", "text": "Residual-quantile models exist, but whether explicit spatial structure helps most where observations are sparse has not been tested on a live network."},
                 {"id": "Gap 3", "kind": "missing topic", "text": "How the words in a tool description change what an unfamiliar language-model agent does with a probabilistic capability has not been measured."}],
        "literature": [
            {"role": "Target and uncertainty", "refs": "O'Sullivan et al. 2016; Sun et al. 2025", "use": "model the residual of the operator's prediction, heteroscedastic intervals, PICP / MPIL"},
            {"role": "Delay prediction from GTFS-RT", "refs": "Juric et al. 2025; Chondrodima et al. 2022; Boudabbous et al. 2026", "use": "the gradient-boosting control, feature engineering, geofence reconstruction; sparse routes carry double the error"},
            {"role": "Graph models", "refs": "Yu et al. 2018 (STGCN); Wu et al. 2019 (Graph WaveNet); Liu et al. 2025", "use": "the primary model, adaptive adjacency, transfer relations"},
            {"role": "Reliability measures", "refs": "Jenelius 2018; Lin & Ruan 2009; Pi et al. 2018", "use": "experienced reliability, headway regularity, bunching threshold"},
            {"role": "Tool learning", "refs": "Ye et al. 2024 (RoTBench); Yuan et al. 2024 (EasyTool); ToolScope; ToolDreamer; TaskBench; MCP spec 2025-11-25", "use": "description conditions, name permutation, selection and parameter accuracy"},
            {"role": "Data", "refs": "Translink GTFS-RT, GTFS, OD, performance; TMR traffic; Delling et al. 2015 (RAPTOR)", "use": "the archive, the timetable, the demand tables, the journey planner"},
        ],
        "aims": [{"n": "Aim 1", "text": "Quantify how predictions are revised over time and define a prediction_stability measure computable in real time."},
                 {"n": "Aim 2", "text": "Estimate the conditional distribution of the residual of Translink's own predictions with an STGCN against a LightGBM control, and test whether spatial structure helps most where observations are sparse."},
                 {"n": "Aim 3", "text": "Expose the capability as an MCP server and measure by controlled ablation how tool description design affects invocation correctness and relay fidelity."}],
        "pipeline": ["GTFS-RT feeds, every 60 s", "archive: one row per revision", "GPS through 100 m geofences: observed arrivals", "residual samples: observed minus predicted", "causal features: only what was known at publication", "LightGBM and STGCN residual quantiles", "density x horizon conformal calibration, daily", "five MCP tools, served live"],
    }


_sample_cache: dict = {}


def data_section() -> dict:
    """What is collected, how it is processed, which features come out - with live archive counts."""
    out: dict = {"fields": [
        {"feed": "TripUpdates", "fields": "trip_id, start_date, stop_sequence, stop_id, predicted arrival / departure, delay, schedule_relationship, vehicle.id", "kept_as": "stu_rev (one row per revision), stu_dep (origin departure-only), tu_vehicle (first vehicle assignment)"},
        {"feed": "VehiclePositions", "fields": "vehicle id, trip_id, latitude, longitude, timestamp, current_status (STOPPED_AT / IN_TRANSIT)", "kept_as": "vpos"},
        {"feed": "Alerts", "fields": "cause, effect, header text, active period, informed entities (routes, stops)", "kept_as": "alerts (each change, with active_start / active_end)"},
        {"feed": "GTFS static", "fields": "stop_times, stops, trips, routes, calendar, calendar_dates", "kept_as": "gtfs_index.db (union of the last six packages)"},
        {"feed": "Not published", "fields": "occupancy_status, congestion_level", "kept_as": "- (the blocker)"},
    ], "steps": [
        {"step": "1 collect", "what": "poll three feeds every 60 s; store a row only when a prediction changed", "file": "data/collector/collect.py"},
        {"step": "2 label", "what": "GPS track enters a 100 m geofence around each scheduled stop -> arrival (interpolated between fixes); arrivals must advance with stop sequence; a visit counts once a later fix outside the fence confirms it", "file": "reconstruct.py"},
        {"step": "3 sample", "what": "every revision with an observed arrival: y = observed - predicted, h = horizon; buses only, origin stops excluded, 30 s <= h <= 60 min, |y| <= 60 min", "file": "aim2/dataset.py"},
        {"step": "4 split and strata", "what": "chronological blocks by publication day (train / val / cal / test, then a confirmatory holdout); stops cut into density terciles by observed visits per training day", "file": "aim2/data.py"},
        {"step": "5 feed history", "what": "5-minute grid per stop and route: prediction counts, published delay, horizon; only completed bins before the query bin; no realised residuals", "file": "aim2/history.py"},
        {"step": "6 per-sample features", "what": "the trip's confirmed upstream state, revision history, headway state, upstream operator error, gaps to the buses ahead and behind, path of the last four confirmed stops; own-vehicle kinematics, vehicle chain, disruption alerts, rail exposure; hourly weather", "file": "aim2/tripfeat.py, kinfeat.py, weather.py, railmap.py"},
        {"step": "7 availability rule", "what": "a GPS fix is usable at the next collector cycle; an arrival is usable once confirmed; the same rule offline and live (99.88% agreement on 6 Sep)", "file": "history.py, kinfeat.py, live.py"},
        {"step": "8 graph", "what": "12,403 stop nodes; edges: consecutive on a route, within 150 m with the same heading, within 400 m for a transfer", "file": "aim2/graph.py"},
        {"step": "9 models and calibration", "what": "LightGBM quantile boosters (0.1 / 0.5 / 0.9) and STGCN with pinball heads; frozen after early stopping; conformal shifts per density x horizon group from a separate block", "file": "aim2/lgbm.py, stgcn.py, mondrian.py"},
    ]}
    try:
        cx = sqlite3.connect(f"file:{DATA / 'collector' / 'seq_rt.db'}?mode=ro", uri=True, timeout=5)
        rev = cx.execute("SELECT MAX(rowid) FROM stu_rev").fetchone()[0]; vp = cx.execute("SELECT MAX(rowid) FROM vpos").fetchone()[0]
        al = cx.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        recent = cx.execute("SELECT COUNT(*) FROM stu_rev INDEXED BY ix_stu_ts WHERE obs_ts > strftime('%s','now') - 300").fetchone()[0]
        first, last, failed, polls = cx.execute("SELECT MIN(obs_ts), MAX(obs_ts), SUM(ok=0), COUNT(*) FROM poll_log").fetchone()
        cx.close()
        out["archive"] = {"revisions": rev, "positions": vp, "alert_changes": al, "revisions_last_5_min": recent, "polls": polls, "failed_polls": failed,
                          "since": datetime.fromtimestamp(first, TZ).isoformat(timespec="minutes"), "last_poll": datetime.fromtimestamp(last, TZ).isoformat(timespec="seconds"),
                          "last_poll_age_s": int(time.time() - last)}
    except Exception as e:
        out["archive_error"] = str(e)[:150]
    try:
        import numpy as np
        days = sorted(p.stem.split("_")[1] for p in (DATA / "aim2").glob("residuals_*.npz"))
        if _sample_cache.get("day") == days[-1]:
            out["sample"] = _sample_cache["sample"]; raise StopIteration
        z = np.load(DATA / "aim2" / f"residuals_{days[-1]}.npz")
        nodes = json.loads((DATA / "aim2" / "nodes.json").read_text()); routes = json.loads((DATA / "aim2" / "routes.json").read_text())
        idx = np.linspace(0, len(z["y"]) - 1, 6).astype(int)
        out["sample"] = {"day": days[-1], "rows": int(len(z["y"])), "days": len(days),
                         "columns": ["stop", "route", "issued", "horizon s", "operator delay s", "vs timetable s", "residual y s"],
                         "records": [[nodes[int(z["node"][i])]["stop_id"], routes[int(z["route"][i])], datetime.fromtimestamp(int(z["obs_ts"][i]), TZ).strftime("%H:%M:%S"),
                                      int(z["h"][i]), int(z["delay"][i]), int(z["sched_dev"][i]), int(z["y"][i])] for i in idx]}
        _sample_cache.update(day=days[-1], sample=out["sample"])
    except StopIteration:
        pass
    except Exception as e:
        out["sample_error"] = str(e)[:150]
    b = _load(V8 / "lgbm_bundle.json")
    if b:
        names = b["metadata"]["features"]
        kin = {"veh_seen", "fix_age_s", "dist_rem_m", "stops_rem", "speed_mps", "at_stop", "kin_eta_gap_s", "chain_known", "prev_dev_s", "prev_done", "prev_stops_rem", "layover_s", "chain_slack_s",
               "alerts_2h", "alert_noservice_2h", "alert_reduced_2h", "alert_delay_2h", "cancel_today", "route_dropout_30m", "replacement_share_today", "rail_alert_2h", "rail_closure_day"}
        groups = {"Sample and stop context": [], "Feed history (5-min grid)": [], "This trip: upstream state, revisions, headway, path": [], "Own vehicle, chain, disruption": [], "Weather": [], "Route identity": []}
        for n in names:
            if n in kin: groups["Own vehicle, chain, disruption"].append(n)
            elif n in ("rain_1h_mm", "rain_3h_mm", "temp_c"): groups["Weather"].append(n)
            elif n == "route": groups["Route identity"].append(n)
            elif "lag" in n: groups["Feed history (5-min grid)"].append(n)
            elif n.startswith(("up_", "rev_", "hw_", "gap_", "route_pos", "n_routes", "stop_is", "path_")): groups["This trip: upstream state, revisions, headway, path"].append(n)
            else: groups["Sample and stop context"].append(n)
        out["features"] = {"total": len(names), "groups": [{"group": g, "n": len(v), "names": v} for g, v in groups.items()]}
    return out


def aim1() -> dict:
    """Aim 1 numbers as settled by stability_study.py (Aim 1 closed 27 Aug 2026)."""
    return {
        "definition": "prediction_stability = exp(-mean |revision| / 120 s) over the route's tracked predictions in the last 15 minutes",
        "why": "selected empirically over revision-count and span-share variants: it ranks realised prediction error best (rho -0.15 to -0.19 vs -0.07 to -0.11), 7.9k samples, two independent draws",
        "settle": {"pairs": "23.7M revision pairs, 2.3M stop visits (9 days)", "first_seen_accurate": "10.7% of predictions are already right when first published",
                   "settle_lead_p50_s": 463, "settle_lead_p90_s": 1307,
                   "reading": "half of all predictions are still materially wrong 7.7 minutes before the bus arrives"},
        "drift": "over a mean 25-minute tracking window predictions drift later by 239 s on average; 61% of tracked stop visits drift by more than two minutes (proposal probe)",
        "on_time": {"origin_departure_share": 0.868, "translink_published": 0.8974, "all_stops_share": 0.716,
                    "reading": "origin-stop punctuality reproduces the operator's published figure; the platform experience at all stops is ~15 pp lower"},
    }


def aim2() -> dict:
    out: dict = {}
    h = _load(V8 / "holdout_2026-09-02_2026-09-06.json")
    if h:
        rows = []
        for tag, label in (("lgbm", "LightGBM v8 (90 columns)"), ("stgcn_v10_s0_nograph", "STGCN, no graph (8 epochs)"), ("stgcn_v10_s0_path", "STGCN, graph + path head (8 epochs)")):
            m = h["models"].get(tag)
            if not m:
                continue
            o = m["raw"]["pair_weighted"]["overall"]
            bd = m["raw"]["pair_weighted"]["by_density"]
            rows.append({"model": label, "PICP": o["PICP"], "width_s": o["MPIL_s"], "pinball_50": o["pinball_0.5"], "pinball_10": o["pinball_0.1"], "pinball_90": o["pinball_0.9"], "MAE_s": o["MAE_median_s"],
                         "by_density": {k: {"pinball_50": v["pinball_0.5"], "PICP": v["PICP"]} for k, v in bd.items()}})
        for tag, label in (("lookup", "Lookup baseline (route x day type x band x horizon)"), ("official", "Operator's own prediction")):
            o = h[tag]["pair_weighted"]["overall"]
            rows.append({"model": label, "PICP": o["PICP"], "width_s": o["MPIL_s"], "pinball_50": o["pinball_0.5"], "pinball_10": o["pinball_0.1"], "pinball_90": o["pinball_0.9"], "MAE_s": o["MAE_median_s"],
                         "by_density": {k: {"pinball_50": v["pinball_0.5"], "PICP": v["PICP"]} for k, v in h[tag]["pair_weighted"]["by_density"].items()}})
        cal = h["models"]["lgbm"]["calibrated"]["density_horizon"]["pair_weighted"]
        out["holdout"] = {"days": h["holdout_days"], "n_rows": h["n_rows"], "n_pairs": h["n_pairs"], "rows": rows,
                          "calibrated_lgbm": {"overall": cal["overall"]["PICP"], "by_density": {k: v["PICP"] for k, v in cal["by_density"].items()},
                                              "by_horizon": {k: v["PICP"] for k, v in cal["by_horizon"].items()}, "width_s": cal["overall"]["MPIL_s"]}}
    bt = {}
    for tag in ("lgbm_base_tau0", "lgbm_kin_tau0", "lgbm_kin_od_tau0", "lgbm_kin_od_cap_tau0", "lgbm_kin_tau10", "lgbm_kin_od_tau4"):
        j = _load(DATA / "aim2" / "results" / "backtest-v1" / f"{tag}.json")
        if j:
            vals = [f["model"]["pair_weighted"]["overall"]["pinball_0.5"] for f in j["folds"]]
            bt[tag] = {"mean_pinball_50": sum(vals) / len(vals), "folds": vals}
    out["backtest"] = bt
    d = _load(DATA / "aim2" / "results" / "decision-v1" / "decision_2026-09-02_2026-09-08.json")
    if d:
        out["decision"] = {"n_scenarios": d["n_scenarios"], "policies": {dl: {p: {"on_time": s["on_time_share"], "slack_s": s["mean_slack_s"], "ghost": s["chosen_ghost_share"]}
                                                                               for p, s in d["summary"]["verifiable_routes"][dl]["policies"].items()} for dl in ("20", "40")}}
    a = _load(DATA / "aim2" / "results" / "adaptive-cal-v1" / "adaptive_2026-08-30_2026-09-09.json")
    if a:
        out["adaptive"] = {day: {"raw": v["raw"]["PICP"], "window": v["window"]["PICP"], "window_w": v["window"]["MPIL_s"], "intraday": v["intraday"]["PICP"], "intraday_w": v["intraday"]["MPIL_s"]} for day, v in a["days"].items()}
    rt = _load(DATA / "aim2" / "results" / "live-retrain" / "2026-09-09" / "retrain.json")
    if rt:
        out["retrain_dry_run"] = rt["gate"]
    m = _load(DATA / "aim2" / "live" / "model.json")
    shifts = sorted((DATA / "aim2" / "live").glob("shifts_*.json"))
    out["served"] = {"pointer": m, "newest_shifts": shifts[-1].name if shifts else None}
    prog = []
    for tag, label, epochs in (("stgcn_v9_nograph", "STGCN no graph", 3), ("stgcn_v10_s0_nograph", "STGCN no graph", 8),
                               ("stgcn_v9b_path", "STGCN graph + path head", 3), ("stgcn_v10_s0_path", "STGCN graph + path head", 8), ("lgbm", "LightGBM v8", None)):
        j = _load(V8 / f"{tag}.json")
        if not j:
            prog.append({"model": label, "epochs": epochs, "state": "training now" if epochs == 8 else "missing"}); continue
        o = j.get("overall") or j.get("lgbm", {}).get("overall")
        prog.append({"model": label, "epochs": epochs, "best_epoch": j.get("best_epoch"), "val": j.get("validation_pinball_s"),
                     "pinball_50": o["pinball_0.5"], "pinball_90": o["pinball_0.9"], "PICP": o["PICP"], "width_s": o["MPIL_s"], "state": "done"})
    out["stgcn_progress"] = prog
    out["status"] = {"settled": ["LightGBM control on five untouched days, with calibration and the decision simulation",
                                 "the feature line: what helps (own-vehicle kinematics, vehicle chain, disruption state) and what does not (OD demand, capacity, calendar, decay weights)",
                                 "STGCN trained to 8 epochs: more epochs cut its loss 3-4%, and the graph's apparent advantage disappears once both sides converge",
                                 "the model is served live with daily recalibration and a gated weekly retrain"],
                     "open": ["single seed: the graph contrast is within noise, so a multi-seed run is needed to state it as a result",
                              "validation loss was still falling at epoch 8; longer training may narrow the gap to LightGBM further",
                              "reliability diagrams and paired tests are scheduled for the semester-end rerun"]}
    out["data_introduced"] = {"kept": ["GTFS-RT prediction revisions (every revision archived, 60 s)", "GPS positions -> geofence-observed arrivals (labels)", "feed grid: counts, published delay, horizon per stop and 5-min bin",
                                       "own-vehicle kinematics, vehicle chain, disruption alerts, rail exposure", "hourly weather (Open-Meteo)", "upstream confirmed visits along the trip's path"],
                              "rejected": ["Translink origin-destination demand (6 months): zero gain", "Service Capacity Tracker (10M cells): zero gain", "public-holiday / school-term calendar: shelved", "time-decay sample weights: zero or harmful"],
                              "collected_not_used_yet": ["SCATS 5-minute intersection counts", "QLDTraffic events"]}
    out["verdicts"] = [
        "Residuals are learnable: LightGBM's median is 27% closer to the observed arrival than the operator's prediction and 22% closer than the lookup baseline, with the narrowest interval.",
        "The 1-3% graph advantage seen at 3 epochs was a convergence artefact: at 8 epochs the graph and no-graph models are within 0.2% at every density stratum, so 'the graph helps most at sparse stops' is not supported for sharpness.",
        "It is supported for calibration: raw LightGBM under-covers sparse stops by 4 pp on every block, density x horizon CQR levels it; STGCN's raw coverage is flat across density.",
        "Feature line closed at 90 columns: own-vehicle kinematics, chain and disruption state -2%; OD demand, capacity tracker, calendar, decay weights all zero.",
        "Models age 15-22% in two weeks; a weekly rolling retrain recovers 5% on the newest day (gate accepted) and daily recalibration keeps the 80% interval at 80%.",
    ]
    return out


def aim3() -> dict:
    files = sorted((DATA / "aim3" / "results").glob("ablation_2*.json"))
    latest = _load(files[-1]) if files else None
    out = {"design": {"conditions": {"A": "minimal: name and argument types", "B": "functional: the v1 description text", "C": "uncertainty-aware: the served description",
                                     "permuted": "tool names replaced by tool_1..tool_5 (RoTBench)"},
                      "queries": 60, "metrics": ["tool selection", "argument identification", "relay fidelity (checks + judge)"], "models": "two tiers"},
           "latest": None}
    if latest:
        out["latest"] = {"file": files[-1].name, "models": latest["models"], "judge": latest.get("judge_model"), "n_queries": latest["n_queries"],
                         "summary": latest["summary"], "records": [{k: r.get(k) for k in ("model", "condition", "permuted", "query", "gold_tool", "selected", "args", "tool_status", "extra_calls", "selection_ok", "arg_score", "answer", "relay", "judge")}
                                                                   for r in latest["records"]]}
        out["latest"]["questions"] = {q["id"]: q["text"] for q in json.loads((SRC / "aim3" / "queries.json").read_text())["queries"]}
        modes: dict = {}
        for r in latest["records"]:
            k = f"{r['model']}|{r['condition']}"
            m = modes.setdefault(k, {"model": r["model"], "condition": r["condition"], "no_call": 0, "follow_up": 0, "wrong_tool": 0, "n": 0})
            m["n"] += 1
            if r.get("gold_tool") and r.get("selected") is None:
                m["no_call"] += 1
            elif r.get("gold_tool") and r.get("selected") and r["selected"] != r["gold_tool"]:
                m["wrong_tool"] += 1
            if r.get("extra_calls"):
                m["follow_up"] += 1
        out["latest"]["failure_modes"] = list(modes.values())
    out["status"] = {"done": ["three description conditions built from the served tools and the v1 text", "60 synthetic questions with gold tool, gold arguments and relay checks",
                              "first full grid: two OpenAI tiers x A/B/C, judged by a third model"],
                     "not_yet": ["name-permutation robustness run (RoTBench)", "the Claude tier (waiting for the course API key)",
                                 "condition D: relay-format guidance in the description (zero-shot / one-shot passenger wording) and a passenger summary field in the tools",
                                 "reliability of the judge: agreement with the deterministic checks and a second judge"]}
    return out


def pipeline() -> dict:
    out: dict = {}
    try:
        cx = sqlite3.connect(f"file:{DATA / 'collector' / 'seq_rt.db'}?mode=ro", uri=True, timeout=5)
        last = cx.execute("SELECT MAX(obs_ts) FROM tu_vehicle").fetchone()[0]
        out["collector_last_poll"] = datetime.fromtimestamp(last, TZ).isoformat(timespec="seconds") if last else None
        out["collector_age_s"] = int(time.time() - last) if last else None
        cx.close()
    except Exception as e:
        out["collector_error"] = str(e)[:120]
    try:
        cx = sqlite3.connect(f"file:{DATA / 'collector' / 'arrivals.db'}?mode=ro", uri=True, timeout=5)
        out["observed_arrivals"] = cx.execute("SELECT COUNT(*) FROM observed").fetchone()[0]
        cx.close()
    except Exception as e:
        out["arrivals_error"] = str(e)[:120]
    out["residual_days"] = len(list((DATA / "aim2").glob("residuals_*.npz")))
    out["archive_gb"] = round(sum(p.stat().st_size for p in (DATA / "collector").glob("*.db")) / 1e9, 1)
    try:
        lines = subprocess.run(["launchctl", "list"], capture_output=True, text=True, timeout=5).stdout.splitlines()
        out["jobs"] = [l.split("\t")[-1] for l in lines if "reit7820" in l]
    except Exception:
        out["jobs"] = []
    out["wandb"] = WANDB_PROJECT
    out["schedule"] = {"collector": "every 60 s, launchd, since 18 Aug", "traffic collector": "SCATS 5-min + QLDTraffic events, since 6 Sep", "gtfs refresh": "03:40 / 11:40 daily",
                       "residual stats": "02:30 nightly", "stream reconstruction": "continuous", "recalibration": "04:30 daily (density x horizon shifts, last 2 days)", "retrain": "Sunday 02:00 weekly (14-day window, gated)"}
    return out


async def tools_for(condition: str = "C"):
    if "tools" not in _tools_cache or time.time() - _tools_cache.get("at", 0) > 600:
        _tools_cache["tools"] = await CO.live_tools(PT_URL)
        _tools_cache["at"] = time.time()
    return CO.condition_tools(_tools_cache["tools"], condition, None)


async def api_overview(request):
    if _overview_cache["body"] is not None and time.time() - _overview_cache["at"] < 60:
        return JSONResponse(_overview_cache["body"])
    body = await asyncio.get_event_loop().run_in_executor(None, build_overview)
    _overview_cache.update(at=time.time(), body=body)
    return JSONResponse(body)


def build_overview() -> dict:
    return ({"generated_at": datetime.now(TZ).isoformat(timespec="seconds"), "background": background(), "data": data_section(),
                         "aim1": aim1(), "aim2": aim2(), "aim3": aim3(), "pipeline": pipeline(),
                         "keys": {"openai": AB.key_present("openai"), "anthropic": AB.key_present("anthropic")},
                         "blocker": "Real-time occupancy: the SEQ GTFS-RT feed publishes no occupancy_status (two probes, 1,100+ vehicles, all empty), so crowding cannot be predicted; the only route is a data request to Translink for APC exports. Second: the Anthropic key for the course console and the Claude tier of the Aim 3 ablation."})


async def api_ask(request):
    body = await request.json()
    question = (body.get("question") or "").strip()
    model = body.get("model") or ("gpt-5.6-luna" if AB.key_present("openai") else "claude-opus-5")
    condition = body.get("condition") or "C"
    if not question:
        return JSONResponse({"error": "empty question"}, status_code=400)
    if not AB.key_present(AB.provider_of(model)):
        return JSONResponse({"error": f"no API key for {model}"}, status_code=400)
    defs, back = await tools_for(condition)
    agent = AB.make_agent(model)
    runner = AB.ToolRunner(PT_URL)
    q = {"id": "live", "text": question, "relay": []}
    t0 = time.time()
    trace = []
    alias, args, u1 = await agent.select(q, defs, back)
    real = back.get(alias) if alias else None
    result = None
    if real:
        ex = await runner.call(real, args)
        result = ex["result"]
        trace.append({"tool": real, "args": args, "status": result.get("status") if isinstance(result, dict) else None, "seconds": ex["seconds"], "result": result})

    async def execute(alias_name, call_args):
        real_name = back.get(alias_name)
        if real_name is None:
            return {"status": "error", "error": f"unknown tool {alias_name}"}
        ex2 = await runner.call(real_name, call_args)
        trace.append({"tool": real_name, "args": call_args, "status": ex2["result"].get("status") if isinstance(ex2["result"], dict) else None, "seconds": ex2["seconds"], "result": ex2["result"]})
        return ex2["result"]

    answer, u2 = await agent.answer(q, real, result, execute)
    return JSONResponse({"question": question, "model": model, "condition": condition, "trace": trace, "answer": answer,
                         "usage": {"input_tokens": u1["input_tokens"] + u2["input_tokens"], "output_tokens": u1["output_tokens"] + u2["output_tokens"]},
                         "seconds": round(time.time() - t0, 1)})


async def api_live(request):
    """Small and fast: the archive counters, polled by the page every ten seconds."""
    def read():
        cx = sqlite3.connect(f"file:{DATA / 'collector' / 'seq_rt.db'}?mode=ro", uri=True, timeout=5)
        try:
            r, v, nr, nv, last = cx.execute("""
                SELECT (SELECT MAX(rowid) FROM stu_rev),
                       (SELECT MAX(rowid) FROM vpos),
                       (SELECT COUNT(*) FROM stu_rev INDEXED BY ix_stu_ts WHERE obs_ts > strftime('%s','now') - 60),
                       (SELECT COUNT(*) FROM vpos INDEXED BY ix_vpos_ts WHERE obs_ts > strftime('%s','now') - 60),
                       (SELECT MAX(obs_ts) FROM stu_rev INDEXED BY ix_stu_ts)""").fetchone()
        finally:
            cx.close()
        return {"revisions": r, "positions": v, "revisions_60s": nr, "positions_60s": nv,
                "last_poll": datetime.fromtimestamp(last, TZ).strftime("%H:%M:%S"), "age_s": int(time.time() - last),
                "now": datetime.now(TZ).strftime("%H:%M:%S")}
    try:
        return JSONResponse(await asyncio.get_event_loop().run_in_executor(None, read))
    except Exception as e:
        return JSONResponse({"error": str(e)[:150]}, status_code=500)


async def api_tool(request):
    body = await request.json()
    runner = AB.ToolRunner(PT_URL)
    ex = await runner.call(body["tool"], body.get("args") or {})
    return JSONResponse(ex)


async def index(request):
    return FileResponse(HERE / "index.html")


app = Starlette(routes=[Route("/", index), Route("/api/overview", api_overview), Route("/api/live", api_live), Route("/api/ask", api_ask, methods=["POST"]), Route("/api/tool", api_tool, methods=["POST"])])

if __name__ == "__main__":
    import threading
    import uvicorn

    def _warm():
        try:
            _overview_cache.update(at=time.time(), body=build_overview())
        except Exception as exc:
            print(f"overview warm-up failed: {exc}")
    threading.Thread(target=_warm, daemon=True).start()          # first page load is instant
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8090")), log_level="warning")
