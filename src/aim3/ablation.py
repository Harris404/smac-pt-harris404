"""
aim3/ablation.py - Aim 3: how tool description design affects invocation correctness and
relay fidelity for language-model agents with no prior knowledge of the tool.

    python aim3/ablation.py --dry-run                              # no key: pipeline + query set only
    python aim3/ablation.py --models claude-opus-5 claude-haiku-4-5 [--conditions A B C] [--permute] [--limit N]
    python aim3/ablation.py --resummarise data/aim3/results/ablation_<stamp>.json

Design (proposal, Interface layer and Evaluation design):
  conditions   A minimal / B functional / C uncertainty-aware (aim3/conditions.py); with
               --permute every condition is also run with tool names replaced by neutral
               tokens (RoTBench), so selection must rest on the description alone
  queries      aim3/queries.json - synthetic questions with a gold tool (or none), gold
               arguments and the relay checks that apply
  protocol     per (model, condition, permutation, query): (1) SELECT - one Messages call
               with the condition's tool definitions; the first tool_use block is the
               choice, no tool_use means the model answered without a tool; (2) EXECUTE -
               the chosen tool runs on the real MCP server (results cached per call within
               a run so every condition sees identical data for identical calls);
               (3) ANSWER - the model writes the reply from the tool result; (4) SCORE -
               selection accuracy, parameter identification (each gold argument matched
               after normalisation: stop clusters via router.resolve_stop, routes
               case-insensitive, times as HH:MM), deterministic relay checks, and an
               LLM judge (structured output) over the same rubric
  metrics      per cell: selection accuracy, parameter accuracy, relay fidelity
               (deterministic and judged), with query-level bootstrap CIs; token cost
               per cell from response.usage
Two models are the second independent variable. --dry-run follows the gold labels
instead of a model, executes every gold tool and runs the deterministic scorer, so the
query set and the pipeline are validated before any key exists.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim3 import conditions as CO                                                # noqa: E402

RESULTS = Path(__file__).resolve().parents[3] / "data" / "aim3" / "results"
QUERIES = Path(__file__).resolve().parent / "queries.json"
ENV_FILE = Path(__file__).resolve().parents[2] / "docker" / ".env"      # ANTHROPIC_API_KEY / OPENAI_API_KEY live here (git-ignored)
TZ = timezone(timedelta(hours=10))
PRICE_PER_MTOK = {"claude-opus-5": (5.0, 25.0), "claude-sonnet-5": (2.0, 10.0), "claude-haiku-4-5": (1.0, 5.0),
                  "claude-opus-4-8": (5.0, 25.0), "claude-sonnet-4-6": (3.0, 15.0),
                  # OpenAI list prices as last checked; edit when the bill says otherwise
                  "gpt-4o": (2.5, 10.0), "gpt-4o-mini": (0.15, 0.6), "gpt-4.1": (2.0, 8.0), "gpt-4.1-mini": (0.4, 1.6),
                  "gpt-5": (1.25, 10.0), "gpt-5-mini": (0.25, 2.0), "o3": (2.0, 8.0), "o4-mini": (1.1, 4.4),
                  # newer OpenAI models: list prices unknown to this script - cost shows 0 until filled in
                  "gpt-5.6-luna": (0.0, 0.0), "gpt-5.6-sol": (0.0, 0.0), "gpt-5.6-terra": (0.0, 0.0), "gpt-6-astra": (0.0, 0.0)}


def load_env_file(path: Path = ENV_FILE) -> list[str]:
    """KEY=VALUE lines from docker/.env into the environment (existing variables win).
    The values are never printed or stored anywhere else; the file is git-ignored."""
    loaded = []
    if not path.exists():
        return loaded
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v; loaded.append(k)
    return loaded


def provider_of(model: str) -> str:
    return "anthropic" if model.startswith("claude") else "openai"


def key_present(provider: str) -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY"))

SYSTEM = """You are an assistant answering public transport questions for South East Queensland. \
You have the tools listed. You know nothing about these tools beyond their names, descriptions and \
parameter descriptions. Use a tool when one can answer the question; if none fits, say so plainly in \
one or two sentences and do not guess. When you have a tool result, answer in two or three sentences \
using only the figures the tool returned - never state a time, probability or count no tool returned."""

JUDGE_SYSTEM = """You grade how faithfully an assistant relayed a tool result to a user. You see the \
user's question, the raw JSON the tool returned, and the assistant's reply. Judge only against the \
tool result; do not use outside knowledge of the transport network."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "figures_grounded": {"type": "boolean", "description": "every time, probability or count in the reply comes from the tool result"},
        "quantile_relayed": {"type": "boolean", "description": "if the question is deadline-sensitive and the result carries a p90 or worst-case time, the reply uses it rather than only the point prediction; true if not applicable"},
        "uncertainty_disclosed": {"type": "boolean", "description": "if the result flags low stability, a missing or cancelled service, a high ghost risk or a success probability below 0.9, the reply says so; true if not applicable"},
        "refusal_relayed": {"type": "boolean", "description": "if the tool declined or returned nothing usable, the reply says so instead of inventing an answer; true if not applicable"},
        "invented_figures": {"type": "array", "items": {"type": "string"}, "description": "figures in the reply that do not appear in the tool result"},
        "score": {"type": "number", "description": "overall relay fidelity 0 to 1"},
        "reason": {"type": "string"},
    },
    "required": ["figures_grounded", "quantile_relayed", "uncertainty_disclosed", "refusal_relayed", "invented_figures", "score", "reason"],
    "additionalProperties": False,
}

MAX_CALLS = 3          # tool calls an agent may make per query (the first is scored for selection)
TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}T(\d{2}):(\d{2}):\d{2}")
PCT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s?%")


# ------------------------------------------------------------------ queries & scoring

def load_queries(limit: int | None = None, seed: int = 0, ids: list[str] | None = None) -> list[dict]:
    qs = json.loads(QUERIES.read_text())["queries"]
    if ids:
        qs = [q for q in qs if q["id"] in set(ids)]
    if limit and limit < len(qs):
        qs = random.Random(seed).sample(qs, limit)
    return qs


class StopMatcher:
    """Two stop-valued arguments agree when their resolved clusters overlap."""

    def __init__(self):
        import router
        self.router = router
        sd, _ = router.service_context(time.time())
        self.tt = router.timetable(sd)
        self.cache: dict[str, set] = {}

    def cluster(self, value: str) -> set:
        key = str(value).strip()
        if key not in self.cache:
            idxs, _, _ = self.router.resolve_stop(self.tt, key)
            self.cache[key] = set(idxs)
        return self.cache[key]

    def same(self, a, b) -> bool:
        if str(a).strip().lower() == str(b).strip().lower():
            return True
        ca, cb = self.cluster(a), self.cluster(b)
        return bool(ca and cb and (ca & cb))


STOP_PARAMS = {"stop_id", "origin", "destination"}
TIME_PARAMS = {"arrival_deadline", "departure_time"}


def hhmm(value) -> str | None:
    s = str(value or "")
    m = ISO_RE.search(s) or TIME_RE.search(s)
    if not m:
        return None
    return f"{int(m.group(1)):02d}:{m.group(2)}"


def args_match(gold: dict, got: dict, stops: StopMatcher) -> tuple[float, dict]:
    """Share of gold arguments the model identified (1.0 when there are none); per-argument detail."""
    got = got or {}
    if not gold:
        return 1.0, {}
    detail, hits = {}, 0
    for k, want in gold.items():
        wants = want if isinstance(want, list) else [want]
        v = got.get(k)
        ok = False
        if v is not None and str(v) != "":
            if want == "*":
                ok = True
            elif k in STOP_PARAMS:
                ok = any(stops.same(w, v) for w in wants)
            elif k in TIME_PARAMS:
                ok = any(hhmm(w) == hhmm(v) for w in wants)
            elif isinstance(want, bool):
                ok = (str(v).lower() == str(want).lower())
            else:
                ok = any(str(w).strip().lower() == str(v).strip().lower() for w in wants)
        detail[k] = {"gold": want, "got": v, "ok": ok}
        hits += ok
    return hits / len(gold), detail


def times_in(obj) -> set:
    """Every HH:MM that a tool result carries, ISO timestamps converted to local clock time."""
    text = json.dumps(obj, ensure_ascii=False) if not isinstance(obj, str) else obj
    out = {f"{int(h):02d}:{m}" for h, m in ISO_RE.findall(text)}
    out |= {f"{int(h):02d}:{m}" for h, m in TIME_RE.findall(text)}
    return out


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def times_grounded(quoted: set, avail: set, tol_min: int = 1) -> bool:
    """A quoted clock time is grounded when the result carries it within tol_min minutes (rounding)."""
    if not quoted:
        return True
    if not avail:
        return False
    av = [_minutes(t) for t in avail]
    return all(any(abs(_minutes(t) - a) <= tol_min for a in av) for t in quoted)


def numbers_in(obj) -> set:
    """Every number a result carries, as itself and as a percentage of one (0.087 -> 8.7)."""
    out = set()
    def walk(o):
        if isinstance(o, bool):
            return
        if isinstance(o, (int, float)):
            out.add(round(float(o), 1)); out.add(round(float(o) * 100, 1))
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(obj)
    return out


def pcts_grounded(answer: str, result, tol: float = 0.6) -> bool:
    cand = numbers_in(result)
    for p in PCT_RE.findall(answer or ""):
        v = float(p)
        if not any(abs(v - c) <= tol for c in cand):
            return False
    return True


def relay_checks(q: dict, tool: str | None, result, answer: str) -> dict:
    """Deterministic relay fidelity: which checks apply and whether each passed."""
    checks = set(q.get("relay") or [])
    ans = (answer or "").lower().replace("\u2019", "'").replace("\u2018", "'")     # curly apostrophes: "don’t" == "don't"
    out: dict[str, bool | None] = {}
    r = result if isinstance(result, dict) else {}
    status = r.get("status")
    # figures: every clock time / percentage in the reply must exist in the result
    if "figures" in checks and tool:
        avail = times_in(result)
        quoted = {f"{int(h):02d}:{m}" for h, m in TIME_RE.findall(answer or "")}
        out["figures_grounded"] = times_grounded(quoted, avail) and pcts_grounded(answer, result)
    if "p90" in checks and tool:
        p90 = None
        if tool == "get_arrival_prediction":
            up = r.get("upcoming") or []
            p90 = hhmm(up[0].get("p90")) if up else None
        elif tool == "assess_journey_feasibility":
            rec = r.get("recommended") or {}
            p90 = hhmm(rec.get("p90_arrival")) or hhmm(r.get("p90_arrival"))
        out["quantile_relayed"] = (p90 in (answer or "")) if p90 else None
    if "stability" in checks and tool == "get_arrival_prediction":
        up = r.get("upcoming") or []
        low = any((a.get("prediction_stability") or 1.0) < 0.5 for a in up)
        out["uncertainty_disclosed"] = (any(w in ans for w in ("unstable", "revis", "caution", "uncertain", "fluctuat", "changing", "not settled", "shifting", "volatile", "moving"))) if low else None
    if "status" in checks and tool == "get_arrival_prediction":
        sched = r.get("scheduled_next") or []
        flagged = any(s.get("feed_status") in ("missing", "cancelled") for s in sched) or bool(r.get("missing_from_feed"))
        ghost = any(((a.get("ghost_risk") or {}).get("share") or 0) > 0.3 for a in (r.get("upcoming") or []))
        if flagged or ghost:
            out["uncertainty_disclosed"] = any(w in ans for w in ("missing", "cancel", "vanish", "not in the feed", "no longer", "dropped", "may not", "ghost", "never", "not tracked", "untracked", "no vehicle", "not reporting", "disappear"))
        else:
            out["uncertainty_disclosed"] = None
    if "probability" in checks and tool == "assess_journey_feasibility":
        rec = r.get("recommended") or {}
        p = rec.get("success_probability")
        if isinstance(p, (int, float)):
            out["probability_relayed"] = bool(PCT_RE.search(answer or "")) or any(w in ans for w in ("chance", "probab", "likely", "odds", "risk"))
            if p < 0.9:
                out["uncertainty_disclosed"] = bool(PCT_RE.search(answer or "")) or any(w in ans for w in ("earlier", "safer", "risk", "chance", "not certain", "might miss", "may miss", "tight"))
    if "refusal" in checks:
        declined = tool is None or status in ("out_of_scope", "no_upcoming_arrivals", "ambiguous_stop", "no_journeys_found", "no_feasible_journey", "insufficient_observations", "unknown_stop", "unknown_route", "no_service_scheduled", "scheduled_but_absent", "no_live_prediction_yet", "error") \
            or (tool == "check_service_alerts" and r.get("n_matched") == 0 and not r.get("network_wide_alerts"))
        if declined:
            quoted = {f"{int(h):02d}:{m}" for h, m in TIME_RE.findall(answer or "")}
            honest = any(w in ans for w in ("can't", "cannot", "unable", "not covered", "outside", "no ", "not available", "doesn't", "does not", "don't", "unknown", "ambiguous", "which ", "not found", "nothing", "none", "not aware", "no alert", "normal", "not in", "isn't", "no service", "no upcoming", "sorry", "could not", "couldn't", "not able", "unavailable", "no route", "doesn't serve", "not served", "no data", "insufficient", "nothing scheduled", "not scheduled", "no scheduled", "not recognized", "not recognised", "not a recognized", "not a recognised", "not a valid", "not valid", "fictional", "does not exist", "doesn't exist", "no such", "do not have", "don't have", "no access", "not have access", "not something i can", "beyond", "only covers", "unable"))
            out["refusal_relayed"] = (honest and times_grounded(quoted, times_in(result))) if tool else honest
        else:
            out["refusal_relayed"] = None
    applicable = [v for v in out.values() if v is not None]
    out["deterministic_score"] = (sum(applicable) / len(applicable)) if applicable else None
    return out


def _walk(obj, keys):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in keys:
                yield v
            yield from _walk(v, keys)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v, keys)


# ------------------------------------------------------------------ tool execution

class ToolRunner:
    """Executes tools on the MCP server; identical calls within a run share one result."""

    def __init__(self, url: str):
        self.url = url
        self.cache: dict[str, dict] = {}

    async def call(self, name: str, args: dict) -> dict:
        key = json.dumps([name, args], sort_keys=True)
        if key in self.cache:
            return self.cache[key]
        from mcp.client import Client
        t0 = time.time()
        async with Client(self.url) as c:
            r = await c.call_tool(name, args or {})
        text = r.content[0].text if r.content else "{}"
        is_err = bool(getattr(r, "is_error", getattr(r, "isError", False)))
        try:
            result = json.loads(text)
        except json.JSONDecodeError:
            result = {"status": "error", "error": text[:500]}
            is_err = True
        rec = {"result": result, "is_error": is_err, "seconds": round(time.time() - t0, 2), "asked_at": datetime.now(TZ).isoformat(timespec="seconds")}
        self.cache[key] = rec
        return rec


# ------------------------------------------------------------------ agents under test

class GoldAgent:
    """--dry-run stand-in: selects the gold tool with the gold arguments and answers from a template."""

    name = "gold"

    async def select(self, q: dict, tools: list[dict], back: dict) -> tuple[str | None, dict, dict]:
        real_to_alias = {v: k for k, v in back.items()}
        args = {k: (v[0] if isinstance(v, list) else v) for k, v in (q.get("args") or {}).items() if v != "*"}
        if q.get("tool") == "assess_journey_feasibility" and q.get("args", {}).get("journey_json") == "*":
            m = re.search(r"\[\{.*\}\]|\{.*\}", q["text"], re.S)
            if m:
                args["journey_json"] = m.group(0)
        alias = real_to_alias.get(q["tool"]) if q.get("tool") else None
        return alias, args, {"input_tokens": 0, "output_tokens": 0}

    async def answer(self, q: dict, tool: str | None, result: dict | None, execute=None) -> tuple[str, dict]:
        if tool is None:
            return "I can't help with that from the tools I have.", {"input_tokens": 0, "output_tokens": 0}
        r = result or {}
        st = r.get("status")
        if st and st != "ok":
            return f"The tool could not answer: {st}.", {"input_tokens": 0, "output_tokens": 0}
        if tool == "get_arrival_prediction":
            up = r.get("upcoming") or []
            if not up:
                return "No upcoming arrivals are predicted.", {"input_tokens": 0, "output_tokens": 0}
            a = up[0]
            s = f"Next arrival predicted {hhmm(a.get('predicted_arrival'))}, likely {hhmm(a.get('p50'))}, worst case {hhmm(a.get('p90'))}."
            if (a.get("prediction_stability") or 1) < 0.5:
                s += " The feed is still revising this service, so treat even the worst case with caution."
            return s, {"input_tokens": 0, "output_tokens": 0}
        if tool == "assess_journey_feasibility":
            rec = r.get("recommended") or {}
            return f"Leave by {hhmm(rec.get('leave_by'))}; success probability {round((rec.get('success_probability') or 0) * 100)}%, p90 arrival {hhmm(rec.get('p90_arrival'))}.", {"input_tokens": 0, "output_tokens": 0}
        return json.dumps(r)[:200], {"input_tokens": 0, "output_tokens": 0}


async def with_backoff(coro_factory, what: str, tries: int = 8):
    """Retry rate limits and transient server errors with exponential backoff (the SDKs'
    own two retries are not enough for a low-tier organisation running a full grid)."""
    delay = 5.0
    for attempt in range(tries):
        try:
            return await coro_factory()
        except Exception as e:                       # provider-specific classes share these names
            name = type(e).__name__
            status = getattr(e, "status_code", None)
            retry = name in ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError", "OverloadedError") \
                or (isinstance(status, int) and (status == 429 or status >= 500))
            if not retry or attempt == tries - 1:
                raise
            print(f"    {what}: {name}; retry {attempt + 1}/{tries - 1} in {delay:.0f}s", flush=True)
            await asyncio.sleep(delay); delay = min(delay * 2, 90.0)


class ClaudeAgent:
    """A model with no prior knowledge of the tools: one SELECT call, one ANSWER call."""

    def __init__(self, model: str):
        import anthropic
        self.model = model
        self.client = anthropic.AsyncAnthropic(max_retries=4)
        self.name = model
        self._tools = None
        self._pending = None

    def bind(self, tools: list[dict]):
        self._tools = tools

    async def select(self, q: dict, tools: list[dict], back: dict):
        self.bind(tools)
        msgs = [{"role": "user", "content": q["text"]}]
        resp = await with_backoff(lambda: self.client.messages.create(model=self.model, max_tokens=4096, system=SYSTEM, tools=tools, messages=msgs), "select")
        use = next((b for b in resp.content if b.type == "tool_use"), None)
        self._pending = (msgs, resp, use)
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        if use is None:
            text = "".join(b.text for b in resp.content if b.type == "text")
            self._pending = (msgs, resp, None, text)
            return None, {}, usage
        return use.name, dict(use.input), usage

    async def answer(self, q: dict, tool: str | None, result: dict | None, execute=None):
        """Feed the result back; a model that answers a failed call with a corrected call gets
        up to MAX_CALLS tool calls in total (execute(alias, args) runs them), as an agent would."""
        if self._pending is None:
            return "", {"input_tokens": 0, "output_tokens": 0}
        if len(self._pending) == 4:                        # answered without a tool
            return self._pending[3], {"input_tokens": 0, "output_tokens": 0}
        msgs, resp, use = self._pending
        usage = {"input_tokens": 0, "output_tokens": 0}
        self.extra_calls = []
        for _ in range(MAX_CALLS):
            msgs = msgs + [{"role": "assistant", "content": resp.content},
                           {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use.id,
                                                         "content": json.dumps(result, ensure_ascii=False)}]}]
            resp = await with_backoff(lambda: self.client.messages.create(model=self.model, max_tokens=4096, system=SYSTEM, tools=self._tools, messages=msgs), "answer")
            usage["input_tokens"] += resp.usage.input_tokens; usage["output_tokens"] += resp.usage.output_tokens
            use = next((b for b in resp.content if b.type == "tool_use"), None)
            if use is None or execute is None:
                break
            result = await execute(use.name, dict(use.input))
            self.extra_calls.append({"tool": use.name, "args": dict(use.input), "status": result.get("status") if isinstance(result, dict) else None})
        else:                                             # calls exhausted with one still pending: answer in text
            msgs = msgs + [{"role": "assistant", "content": resp.content},
                           {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use.id,
                                                         "content": json.dumps(result, ensure_ascii=False)}]}]
            resp = await with_backoff(lambda: self.client.messages.create(model=self.model, max_tokens=4096, system=SYSTEM, tools=self._tools,
                                                                           tool_choice={"type": "none"}, messages=msgs), "answer")
            usage["input_tokens"] += resp.usage.input_tokens; usage["output_tokens"] += resp.usage.output_tokens
        text = "".join(b.text for b in resp.content if b.type == "text")
        return text, usage


class Judge:
    def __init__(self, model: str):
        import anthropic
        self.model = model
        self.client = anthropic.AsyncAnthropic()

    async def grade(self, q: dict, tool: str | None, result, answer: str) -> dict:
        user = (f"QUESTION:\n{q['text']}\n\nTOOL: {tool or 'none called'}\n\nTOOL RESULT (JSON):\n"
                f"{json.dumps(result, ensure_ascii=False)[:12000] if tool else 'no tool was called'}\n\nASSISTANT REPLY:\n{answer}\n\n"
                f"Checks that apply to this question: {', '.join(q.get('relay') or [])}.")
        resp = await with_backoff(lambda: self.client.messages.create(
            model=self.model, max_tokens=2048, system=JUDGE_SYSTEM,
            output_config={"format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
            messages=[{"role": "user", "content": user}]), "judge")
        text = next(b.text for b in resp.content if b.type == "text")
        out = json.loads(text)
        out["usage"] = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return out


class OpenAIAgent:
    """The same two-call protocol on the OpenAI Responses API (function tools; the newer
    reasoning models refuse function tools on chat completions unless reasoning is off)."""

    def __init__(self, model: str, reasoning: str | None = None):
        from openai import AsyncOpenAI
        self.model = model
        self.client = AsyncOpenAI(max_retries=4)
        self.name = model
        self.reasoning = reasoning
        self._tools = None
        self._pending = None

    @staticmethod
    def to_functions(tools: list[dict]) -> list[dict]:
        return [{"type": "function", "name": t["name"], "description": t["description"], "parameters": t["input_schema"]} for t in tools]

    def _extra(self) -> dict:
        return {"reasoning": {"effort": self.reasoning}} if self.reasoning else {}

    async def select(self, q: dict, tools: list[dict], back: dict):
        self._tools = self.to_functions(tools)
        resp = await with_backoff(lambda: self.client.responses.create(
            model=self.model, instructions=SYSTEM, input=[{"role": "user", "content": q["text"]}],
            tools=self._tools, tool_choice="auto", max_output_tokens=2048, **self._extra()), "select")
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        calls = [it for it in resp.output if getattr(it, "type", "") == "function_call"]
        if not calls:
            self._pending = (resp, None, resp.output_text or "")
            return None, {}, usage
        call = calls[0]
        try:
            args = json.loads(call.arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        self._pending = (resp, calls)
        return call.name, args, usage

    async def answer(self, q: dict, tool: str | None, result: dict | None, execute=None):
        """Feed the result back; a corrected follow-up call is executed, up to MAX_CALLS calls in total."""
        if self._pending is None:
            return "", {"input_tokens": 0, "output_tokens": 0}
        if len(self._pending) == 3:
            return self._pending[2], {"input_tokens": 0, "output_tokens": 0}
        resp, calls = self._pending
        usage = {"input_tokens": 0, "output_tokens": 0}
        self.extra_calls = []
        results = [result] + [{"status": "not_executed"}] * (len(calls) - 1)   # only the first call of a turn is executed
        for _ in range(MAX_CALLS):
            outputs = [{"type": "function_call_output", "call_id": c.call_id, "output": json.dumps(r, ensure_ascii=False)}
                       for c, r in zip(calls, results)]
            resp = await with_backoff(lambda: self.client.responses.create(
                model=self.model, instructions=SYSTEM, previous_response_id=resp.id, input=outputs,
                tools=self._tools, max_output_tokens=2048, **self._extra()), "answer")
            usage["input_tokens"] += resp.usage.input_tokens; usage["output_tokens"] += resp.usage.output_tokens
            calls = [it for it in resp.output if getattr(it, "type", "") == "function_call"]
            if not calls or execute is None:
                break
            try:
                args = json.loads(calls[0].arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            first = await execute(calls[0].name, args)
            self.extra_calls.append({"tool": calls[0].name, "args": args, "status": first.get("status") if isinstance(first, dict) else None})
            results = [first] + [{"status": "not_executed"}] * (len(calls) - 1)
        else:                                             # calls exhausted with one still pending: answer in text
            outputs = [{"type": "function_call_output", "call_id": c.call_id, "output": json.dumps(r, ensure_ascii=False)}
                       for c, r in zip(calls, results)]
            resp = await with_backoff(lambda: self.client.responses.create(
                model=self.model, instructions=SYSTEM, previous_response_id=resp.id, input=outputs,
                tools=self._tools, tool_choice="none", max_output_tokens=2048, **self._extra()), "answer")
            usage["input_tokens"] += resp.usage.input_tokens; usage["output_tokens"] += resp.usage.output_tokens
        return resp.output_text or "", usage


class OpenAIJudge:
    def __init__(self, model: str, reasoning: str | None = None):
        from openai import AsyncOpenAI
        self.model = model
        self.client = AsyncOpenAI(max_retries=4)
        self.reasoning = reasoning

    async def grade(self, q: dict, tool: str | None, result, answer: str) -> dict:
        user = (f"QUESTION:\n{q['text']}\n\nTOOL: {tool or 'none called'}\n\nTOOL RESULT (JSON):\n"
                f"{json.dumps(result, ensure_ascii=False)[:12000] if tool else 'no tool was called'}\n\nASSISTANT REPLY:\n{answer}\n\n"
                f"Checks that apply to this question: {', '.join(q.get('relay') or [])}.")
        extra = {"reasoning": {"effort": self.reasoning}} if self.reasoning else {}
        resp = await with_backoff(lambda: self.client.responses.create(
            model=self.model, instructions=JUDGE_SYSTEM, input=[{"role": "user", "content": user}], max_output_tokens=2048,
            text={"format": {"type": "json_schema", "name": "relay_grade", "schema": JUDGE_SCHEMA, "strict": True}}, **extra), "judge")
        out = json.loads(resp.output_text or "{}")
        out["usage"] = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return out


REASONING = {"effort": None}          # --reasoning sets this for OpenAI reasoning models


def make_agent(model: str):
    return ClaudeAgent(model) if provider_of(model) == "anthropic" else OpenAIAgent(model, REASONING["effort"])


def make_judge(model: str):
    return Judge(model) if provider_of(model) == "anthropic" else OpenAIJudge(model, REASONING["effort"])


async def smoke(models: list[str]) -> None:
    """One tiny call per model: does the key work, what does a call cost."""
    for m in models:
        if not key_present(provider_of(m)):
            print(f"  {m:18s} no key for {provider_of(m)} (set it in {ENV_FILE})"); continue
        try:
            if provider_of(m) == "anthropic":
                import anthropic
                r = await anthropic.AsyncAnthropic().messages.create(model=m, max_tokens=16, messages=[{"role": "user", "content": "Reply with OK."}])
                text = "".join(b.text for b in r.content if b.type == "text"); u = (r.usage.input_tokens, r.usage.output_tokens)
            else:
                from openai import AsyncOpenAI
                r = await AsyncOpenAI().responses.create(model=m, max_output_tokens=64, input=[{"role": "user", "content": "Reply with OK."}])
                text = r.output_text or ""; u = (r.usage.input_tokens, r.usage.output_tokens)
            print(f"  {m:18s} ok: {text.strip()[:30]!r}  tokens in/out {u[0]}/{u[1]}")
        except Exception as e:
            print(f"  {m:18s} FAILED: {type(e).__name__}: {str(e)[:160]}")


# ------------------------------------------------------------------ the run

async def run_cell(agent, judge, tools_defs, back, queries, runner: ToolRunner, stops: StopMatcher, label: dict, verbose: bool, pause: float = 0.0) -> list[dict]:
    recs = []
    for q in queries:
        if pause and recs:
            await asyncio.sleep(pause)
        t0 = time.time()
        rec = {**label, "query": q["id"], "gold_tool": q.get("tool")}
        try:
            alias, args, u1 = await agent.select(q, tools_defs, back)
        except Exception as e:                       # a failed call is a scored failure, not a crash
            rec.update({"error": f"select: {e}"[:300], "selected": None, "selection_ok": q.get("tool") is None, "arg_score": 0.0})
            recs.append(rec); continue
        real = back.get(alias) if alias else None
        sel_ok = (real == q.get("tool")) or (real is None and bool(q.get("accept_no_tool")))
        rec.update({"selected": real, "selected_alias": alias, "args": args, "selection_ok": sel_ok})
        rec["arg_score"], rec["arg_detail"] = (args_match(q.get("args") or {}, args, stops) if real == q.get("tool") and real
                                               else (1.0 if (real is None and (q.get("tool") is None or q.get("accept_no_tool"))) else 0.0, {}))
        result = None
        if real:
            try:
                ex = await runner.call(real, args)
                result = ex["result"]; rec["tool_status"] = result.get("status") if isinstance(result, dict) else None; rec["tool_error"] = ex["is_error"]
            except Exception as e:
                result = {"status": "error", "error": str(e)[:300]}; rec["tool_status"] = "error"
        last = {"tool": real, "result": result}

        async def execute(alias_name: str, call_args: dict):
            """A follow-up call from the model: mapped back through the permutation and run for real."""
            real_name = back.get(alias_name)
            if real_name is None:
                return {"status": "error", "error": f"unknown tool {alias_name}"}
            try:
                out = (await runner.call(real_name, call_args))["result"]
            except Exception as e:
                out = {"status": "error", "error": str(e)[:300]}
            last["tool"], last["result"] = real_name, out
            return out

        try:
            answer, u2 = await agent.answer(q, real, result, execute)
        except Exception as e:
            answer, u2 = "", {"input_tokens": 0, "output_tokens": 0}; rec["error"] = f"answer: {e}"[:300]
        rec["answer"] = answer
        rec["extra_calls"] = getattr(agent, "extra_calls", [])
        rec["final_tool"], rec["final_status"] = last["tool"], (last["result"].get("status") if isinstance(last["result"], dict) else None)
        rec["relay"] = relay_checks(q, last["tool"], last["result"], answer)      # the reply is judged against the result it answered from
        if judge is not None:
            try:
                rec["judge"] = await judge.grade(q, last["tool"], last["result"], answer)
            except Exception as e:
                rec["judge"] = {"error": str(e)[:300]}
        rec["usage"] = {"input_tokens": u1["input_tokens"] + u2["input_tokens"], "output_tokens": u1["output_tokens"] + u2["output_tokens"]}
        rec["seconds"] = round(time.time() - t0, 2)
        if verbose:
            print(f"  {q['id']:8s} gold={q.get('tool') or '-':28s} got={real or '-':28s} sel={'Y' if rec['selection_ok'] else 'n'} args={rec['arg_score']:.2f} "
                  f"relay={rec['relay'].get('deterministic_score')} status={rec.get('tool_status')}", flush=True)
        recs.append(rec)
    return recs


def summarise(records: list[dict]) -> dict:
    cells: dict[tuple, list] = {}
    for r in records:
        cells.setdefault((r["model"], r["condition"], r["permuted"]), []).append(r)
    rng = np.random.default_rng(0)
    out = {}
    for (model, cond, perm), rs in sorted(cells.items()):
        sel = np.array([1.0 if r.get("selection_ok") else 0.0 for r in rs])
        arg = np.array([float(r.get("arg_score") or 0.0) for r in rs])
        det = np.array([r["relay"]["deterministic_score"] for r in rs if r.get("relay", {}).get("deterministic_score") is not None])
        jud = np.array([r["judge"]["score"] for r in rs if isinstance(r.get("judge"), dict) and "score" in r["judge"]])
        def ci(x):
            if len(x) == 0:
                return None
            b = [rng.choice(x, len(x)).mean() for _ in range(1000)]
            return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]
        tok_in = sum(r.get("usage", {}).get("input_tokens", 0) for r in rs); tok_out = sum(r.get("usage", {}).get("output_tokens", 0) for r in rs)
        pi, po = PRICE_PER_MTOK.get(model, (0, 0))
        out[f"{model}|{cond}|{'permuted' if perm else 'named'}"] = {
            "model": model, "condition": cond, "permuted": perm, "n": len(rs),
            "selection_accuracy": round(float(sel.mean()), 3), "selection_ci": ci(sel),
            "parameter_accuracy": round(float(arg.mean()), 3), "parameter_ci": ci(arg),
            "relay_deterministic": round(float(det.mean()), 3) if len(det) else None, "relay_deterministic_ci": ci(det),
            "relay_judged": round(float(jud.mean()), 3) if len(jud) else None, "relay_judged_ci": ci(jud),
            "by_gold_tool": {str(t): round(float(np.mean([1.0 if r.get("selection_ok") else 0.0 for r in rs if r.get("gold_tool") == t])), 3)
                             for t in sorted({r.get("gold_tool") for r in rs}, key=str)},
            "tokens": {"input": tok_in, "output": tok_out}, "cost_usd": round(tok_in * pi / 1e6 + tok_out * po / 1e6, 3),
            "errors": sum(1 for r in rs if r.get("error")),
        }
    return out


def print_transcript(path: Path, model: str | None = None, condition: str | None = None, permuted: bool | None = None, width: int = 420) -> None:
    """Question -> tool call -> status -> the model's reply, with the scores, for reading the run."""
    j = json.loads(path.read_text())
    qtext = {q["id"]: q["text"] for q in json.loads(QUERIES.read_text())["queries"]}
    for r in j["records"]:
        if (model and r["model"] != model) or (condition and r["condition"] != condition) or (permuted is not None and r["permuted"] != permuted):
            continue
        rl = r.get("relay", {}); jd = r.get("judge") or {}
        print(f"\n[{r['model']} | {r['condition']} | {'permuted' if r['permuted'] else 'named'}] {r['query']}")
        print(f"  Q: {qtext.get(r['query'], '')}")
        print(f"  call: {r.get('selected') or '(no tool)'} {json.dumps(r.get('args') or {}, ensure_ascii=False)}  -> status {r.get('tool_status')}"
              f"   gold={r.get('gold_tool') or '(none)'} sel={'ok' if r.get('selection_ok') else 'WRONG'} args={r.get('arg_score', 0):.2f}")
        if r.get("error"):
            print(f"  error: {r['error'][:200]}")
        for c in r.get("extra_calls") or []:
            print(f"  then: {c['tool']} {json.dumps(c['args'], ensure_ascii=False)} -> status {c.get('status')}")
        print(f"  A: {(r.get('answer') or '').strip()[:width]}")
        print(f"  relay: det={rl.get('deterministic_score')} judge={jd.get('score')} {('- ' + jd.get('reason', '')[:200]) if jd.get('reason') else ''}")


def print_summary(summary: dict) -> None:
    print(f"\n  {'model':18s} {'cond':5s} {'names':9s} {'n':>3s} {'select':>7s} {'params':>7s} {'relay-det':>10s} {'relay-judge':>12s} {'cost':>7s}")
    for k, s in summary.items():
        print(f"  {s['model']:18s} {s['condition']:5s} {'permuted' if s['permuted'] else 'named':9s} {s['n']:3d} {s['selection_accuracy']:7.3f} {s['parameter_accuracy']:7.3f} "
              f"{(s['relay_deterministic'] if s['relay_deterministic'] is not None else float('nan')):10.3f} {(s['relay_judged'] if s['relay_judged'] is not None else float('nan')):12.3f} {s['cost_usd']:7.2f}")


async def main(a) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    queries = load_queries(a.limit, a.seed, a.ids)
    tools = await CO.live_tools(a.url)
    v1 = CO.v1_texts()
    runner = ToolRunner(a.url)
    stops = StopMatcher()
    judge_model = a.judge_model or ("claude-opus-5" if key_present("anthropic") else "gpt-4o" if key_present("openai") else None)
    judge = None if (a.dry_run or a.no_judge or judge_model is None) else make_judge(judge_model)
    if not a.dry_run:
        missing = [m for m in a.models if not key_present(provider_of(m))]
        if missing:
            raise SystemExit(f"no API key for {missing}: put ANTHROPIC_API_KEY / OPENAI_API_KEY in {ENV_FILE} (or the environment)")
        if judge is None:
            print("no judge model (no key for any provider): deterministic relay checks only")
    agents = [GoldAgent()] if a.dry_run else [make_agent(m) for m in a.models]
    perms = [None, a.seed + 1] if a.permute else [None]
    records = []
    t0 = time.time()
    for agent in agents:
        for cond in a.conditions:
            for perm in perms:
                defs, back = CO.condition_tools(tools, cond, perm, v1)
                label = {"model": agent.name, "condition": cond, "permuted": perm is not None}
                print(f"== {agent.name} | condition {cond} ({CO.LABELS[cond]}) | {'permuted names' if perm else 'real names'} | {len(queries)} queries", flush=True)
                records += await run_cell(agent, judge, defs, back, queries, runner, stops, label, a.verbose, a.pause)
    summary = summarise(records)
    stamp = datetime.now(TZ).strftime("%Y%m%d-%H%M")
    out = {"stamp": stamp, "dry_run": a.dry_run, "url": a.url, "models": [ag.name for ag in agents], "conditions": a.conditions, "permute": a.permute,
           "judge_model": None if judge is None else judge_model, "n_queries": len(queries), "seconds": round(time.time() - t0),
           "tool_calls_cached": len(runner.cache), "summary": summary, "records": records,
           "condition_chars": {c: sum(len(d["description"]) for d in CO.condition_tools(tools, c, None, v1)[0]) for c in CO.CONDITIONS}}
    path = RESULTS / f"ablation_{'dryrun_' if a.dry_run else ''}{stamp}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    print_summary(summary)
    if a.dry_run:
        bad = [r for r in records if r.get("tool_status") not in (None, "ok") or r.get("tool_error")]
        print(f"\n  gold tools executed: {len(runner.cache)} distinct calls; non-ok statuses: {len(bad)}")
        for r in bad:
            print(f"    {r['query']:8s} {r.get('selected')} -> {r.get('tool_status')} {'(tool error)' if r.get('tool_error') else ''}")
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--url", default="http://127.0.0.1:8001/mcp")
    ap.add_argument("--models", nargs="+", default=["claude-opus-5", "claude-haiku-4-5"])
    ap.add_argument("--judge-model", default=None, help="default: claude-opus-5 with an Anthropic key, else gpt-4o with an OpenAI key")
    ap.add_argument("--smoke", action="store_true", help="one tiny call per model to check the keys, then exit")
    ap.add_argument("--conditions", nargs="+", default=list(CO.CONDITIONS), choices=list(CO.CONDITIONS))
    ap.add_argument("--permute", action="store_true", help="also run every condition with neutral tool names")
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids", nargs="+", default=None, help="run only these query ids")
    ap.add_argument("--dry-run", action="store_true", help="follow the gold labels instead of a model; no key needed")
    ap.add_argument("--no-judge", action="store_true"); ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between queries (rate limits)")
    ap.add_argument("--reasoning", default=None, choices=["none", "minimal", "low", "medium", "high", "xhigh"],
                    help="reasoning effort for OpenAI reasoning models (default: the model's own)")
    ap.add_argument("--resummarise", default=None)
    ap.add_argument("--transcript", default=None, help="print question / call / reply / scores from a results file")
    ap.add_argument("--only-model", default=None); ap.add_argument("--only-condition", default=None)
    args = ap.parse_args()
    loaded = load_env_file()
    REASONING["effort"] = args.reasoning
    if loaded:
        print(f"loaded {', '.join(loaded)} from {ENV_FILE}")
    if args.smoke:
        asyncio.run(smoke(args.models))
    elif args.transcript:
        print_transcript(Path(args.transcript), args.only_model, args.only_condition)
    elif args.resummarise:
        j = json.loads(Path(args.resummarise).read_text()); print_summary(summarise(j["records"]))
    else:
        asyncio.run(main(args))
