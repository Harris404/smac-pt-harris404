"""
Run the console's preset questions end to end and write down what happened.

Every question goes through the console's own router (ui.run_with_model): the
model picks tools from their descriptions, the console calls them, the model
writes the answer. Nothing is scripted. The record is what a passenger would
have been told, next to what the tool actually returned, so the two can be
compared.

    # the laptop agent
    PT_URL=http://127.0.0.1:8001/mcp python application/run_presets.py

    # the zone, behind its bearer token (read it over ssh; never paste it)
    export MCP_TOKEN=$(ssh <user>@<zone> cat /opt/mcp-agent/TOKEN.txt)
    PT_URL=https://<zone>.uqcloud.net/mcp python application/run_presets.py

Writes review/zone-presets-<date>.md (--out to choose). The file carries the
agent URL, the model and whether a token was in use, never the token or a key.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ui                                   # noqa: E402  (the console, unchanged)
import llm                                  # noqa: E402
from queries import QUERIES, by_id          # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "claude-sonnet-5"


def render(query: dict, trace: list[dict], seconds: float) -> str:
    """One question as Markdown: tools with arguments, headlines, answer, time."""
    lines = [f"## {query['id']}: {query['text']}", ""]
    for step in trace:
        kind = step["kind"]
        if kind == "route":
            lines.append(f"- **Chose** `{step['tool']}` on `{step['agent']}` with "
                         f"`{json.dumps(step['arguments'], ensure_ascii=False)}`")
            if step.get("reason"):
                lines.append(f"  - reason: {step['reason']}")
        elif kind == "call":
            result = step.get("result") or {}
            lines.append(f"- **Returned** (status `{step['status']}`, {step['ms']} ms)")
            headline = result.get("headline")
            if headline:
                lines.append(f"  - headline: {headline}")
            elif result.get("reason"):           # a structured refusal has no headline
                lines.append(f"  - refusal: {result['reason']}")
            else:
                lines.append("  - headline: _none in the response_")
            if step.get("attempts"):
                lines.append(f"  - attempts before success: {json.dumps(step['attempts'])}")
        elif kind == "error":
            lines.append(f"- **Error**: {step.get('text', '')}")
        elif kind == "answer":
            lines += ["", f"**Answer**: {step['text']}"]
    lines += ["", f"_elapsed {seconds:.1f} s_", ""]
    return "\n".join(lines)


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL") or DEFAULT_MODEL,
                    help=f"router model (default: $LLM_MODEL or {DEFAULT_MODEL})")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "review" / f"zone-presets-{datetime.now():%Y-%m-%d}.md")
    ap.add_argument("--json", type=Path, default=None,
                    help="also write the full traces (tool results included) here")
    ap.add_argument("--only", nargs="*", default=None, help="preset ids to run (default: all)")
    a = ap.parse_args()

    llm.check()
    queries = [by_id(q) for q in a.only] if a.only else QUERIES
    if any(q is None for q in queries):
        raise SystemExit(f"unknown preset in {a.only}; known: {[q['id'] for q in QUERIES]}")

    agents = await ui.discover()
    offline = [a_["id"] + ": " + str(a_["error"]) for a_ in agents if not a_["online"]]
    if offline:
        raise SystemExit("agent offline - " + "; ".join(offline))
    agent = agents[0]
    tokened = "yes" if os.environ.get("MCP_TOKEN", "").strip() else "no"

    header = [
        f"# Console presets against {agent['url']}",
        "",
        f"- run at {datetime.now().astimezone():%Y-%m-%d %H:%M %Z}",
        f"- router model `{a.model}`; routing and answering by the console's own "
        f"`run_with_model`, no scripted plans",
        f"- agent `{agent['health'].get('agent')}` v{agent['health'].get('version')}, "
        f"{len(agent['tools'])} tools listed, bearer token in use: {tokened}",
        "",
    ]
    sections, records = [], []
    for query in queries:
        print(f"[{query['id']}] {query['text']}", flush=True)
        started = time.perf_counter()
        try:
            trace = await ui.run_with_model(query, agents, a.model)
        except Exception as exc:                        # record it; keep going
            trace = [{"kind": "error", "text": ui.readable(exc)}]
        seconds = time.perf_counter() - started
        answer = next((s["text"] for s in trace if s["kind"] == "answer"), "")
        print(f"    {seconds:.1f} s -> {answer[:160]}", flush=True)
        sections.append(render(query, trace, seconds))
        records.append({"id": query["id"], "text": query["text"], "seconds": round(seconds, 1),
                        "trace": trace})

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(header + sections), encoding="utf-8")
    print(f"wrote {a.out}")
    if a.json:
        a.json.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
