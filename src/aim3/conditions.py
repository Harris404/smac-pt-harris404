"""
aim3/conditions.py - the three description conditions of the Aim 3 ablation.

Tool names, schemas and implementation are held constant; only the words change
(proposal, Interface layer and description ablation):

    A  minimal            the name and the argument names with their JSON types, nothing else
    B  functional         the v1 text of descriptions.md - an accurate account of behaviour
                          and fields, written before any Orchestrator testing (27 Aug 2026)
    C  uncertainty-aware  the served docstring (tools/list): B plus quantile semantics,
                          applicability conditions, data-quality caveats and relay guidance

The robustness variant (RoTBench) replaces every tool name with a neutral token
(tool_1 .. tool_5, shuffled by seed) in the schema *and* inside the texts, so that a
cross-reference such as "use get_arrival_prediction for delay estimates" cannot leak the
mapping and selection has to rest on the description alone.

For tools whose v2 text is still "pending" in descriptions.md (get_headway_regularity,
plan_journey) B and C differ only by the parameter descriptions; the B-vs-C contrast
therefore lives mainly in get_arrival_prediction, check_service_alerts and
assess_journey_feasibility, which is reported as such.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
DESCRIPTIONS = SRC / "descriptions.md"
CONDITIONS = ("A", "B", "C")
LABELS = {"A": "minimal", "B": "functional", "C": "uncertainty-aware"}


async def live_tools(url: str) -> list[dict]:
    """The served tools (name, description, input_schema) from the MCP server, minus health."""
    from mcp.client import Client
    async with Client(url) as c:
        res = await c.list_tools()
        tools = res.tools if hasattr(res, "tools") else res
        out = []
        for t in tools:
            d = t.model_dump(mode="json")
            if d["name"] == "health":
                continue
            out.append({"name": d["name"], "description": d.get("description") or "",
                        "input_schema": d.get("input_schema") or d.get("inputSchema") or {"type": "object", "properties": {}}})
        return out


def v1_texts(path: Path = DESCRIPTIONS) -> dict[str, dict]:
    """{tool: {"description": v1 text, "params": {name: v1 description}}} parsed from descriptions.md."""
    lines = path.read_text().split("\n")
    heads = [(i, l) for i, l in enumerate(lines) if l.startswith("## Tool")]
    out: dict[str, dict] = {}
    for n, (i, head) in enumerate(heads):
        m = re.search(r"`([a-z_]+)`", head)
        if not m:
            continue
        name = m.group(1)
        end = heads[n + 1][0] if n + 1 < len(heads) else len(lines)
        sec = lines[i:end]
        text, params = "", {}
        for j, s in enumerate(sec):
            if s.startswith("### v1"):
                k, q = j + 1, []
                while k < len(sec) and (sec[k].startswith(">") or not sec[k].strip()):
                    if sec[k].startswith(">"):
                        q.append(sec[k][1:].strip())
                    k += 1
                text = re.sub(r"\s+", " ", " ".join(q)).strip()
                break
        for s in sec:
            pm = re.match(r"\|\s*`([a-z_]+)`\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|", s)
            if pm:
                params[pm.group(1)] = pm.group(2).strip()
        out[name] = {"description": text, "params": params}
    return out


def _signature(alias: str, schema: dict) -> str:
    props = schema.get("properties") or {}
    parts = [p + ": " + str(v.get("type", "string")) for p, v in props.items()]
    return alias + "(" + ", ".join(parts) + ")"


def condition_tools(tools: list[dict], condition: str, permute_seed: int | None = None,
                    v1: dict | None = None) -> tuple[list[dict], dict[str, str]]:
    """Anthropic tool definitions for one condition, plus alias -> real name."""
    if condition not in CONDITIONS:
        raise ValueError(condition)
    v1 = v1 if v1 is not None else v1_texts()
    names = [t["name"] for t in tools]
    if permute_seed is None:
        alias = {n: n for n in names}
    else:
        order = list(range(1, len(names) + 1))
        random.Random(permute_seed).shuffle(order)
        alias = {n: f"tool_{k}" for n, k in zip(names, order)}

    def rename(text: str) -> str:
        for real, al in alias.items():
            if real != al:
                text = re.sub(rf"\b{real}\b", al, text)
        return text

    out = []
    for t in tools:
        schema = t["input_schema"]
        props = schema.get("properties") or {}
        required = list(schema.get("required") or [])
        al = alias[t["name"]]
        if condition == "A":
            desc = _signature(al, schema)
            pdesc = {p: v.get("type", "string") for p, v in props.items()}
        elif condition == "B":
            entry = v1.get(t["name"], {})
            desc = rename(entry.get("description") or t["description"])
            pdesc = {p: rename(entry.get("params", {}).get(p) or v.get("description") or v.get("type", "string"))
                     for p, v in props.items()}
        else:
            desc = rename(t["description"])
            pdesc = {p: rename(v.get("description") or v.get("type", "string")) for p, v in props.items()}
        out.append({
            "name": al,
            "description": desc,
            "input_schema": {
                "type": "object",
                "properties": {p: {"type": v.get("type", "string"), "description": pdesc[p]} for p, v in props.items()},
                "required": required,
            },
        })
    return out, {al: real for real, al in alias.items()}


if __name__ == "__main__":
    import argparse, asyncio
    ap = argparse.ArgumentParser(description="print the three conditions for the served tools")
    ap.add_argument("--url", default="http://127.0.0.1:8001/mcp")
    ap.add_argument("--permute-seed", type=int, default=None)
    a = ap.parse_args()
    tools = asyncio.run(live_tools(a.url))
    for cond in CONDITIONS:
        defs, back = condition_tools(tools, cond, a.permute_seed)
        print(f"\n===== condition {cond} ({LABELS[cond]}) =====")
        for d in defs:
            print(f"\n{d['name']} -> {back[d['name']]}  [{len(d['description'])} chars]\n  {d['description'][:300]}{'…' if len(d['description']) > 300 else ''}")
            for p, v in d["input_schema"]["properties"].items():
                print(f"    {p}: {v['description'][:90]}")
    print("\n", json.dumps({c: sum(len(d["description"]) for d in condition_tools(tools, c)[0]) for c in CONDITIONS}), "description chars per condition")
