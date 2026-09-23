"""Multi-agent root-cause analysis workflow (LangGraph).

    triage ──> investigator ──> verifier ──> reporter ──> END
                   ^                │
                   └── feedback ────┘   (at most one retry if the hypothesis explains the storm poorly)

* triage       - reads the storm and proposes candidate root causes
* investigator - walks the topology and alarm timeline with tool calls and commits to one cause
* verifier     - independently re-simulates the chosen fault; sends it back if it doesn't fit
* reporter     - writes the evidence-backed incident summary and collapses correlated alarms

With an LLM each agent is a model call (the investigator runs a tool-calling loop). With
`llm=None` every agent is replaced by a deterministic equivalent: a model-based graph analyst
that exhaustively tests hypotheses. It is useful as a second baseline and for offline runs.
"""
from __future__ import annotations

import json
import operator
import re
import time
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from .analysis import normalize_entity, rank, score
from .store import GraphStore
from .tools import ALARM_GUIDE, InvestigationContext

PASS_F1 = 0.6
MAX_RETRIES = 1


class RCAState(TypedDict, total=False):
    candidates: list[dict]
    hypothesis: dict
    feedback: str
    retries: int
    verification: dict
    report: dict
    trace: Annotated[list[dict], operator.add]
    tokens: Annotated[int, operator.add]


def _json_from(text: Any) -> dict:
    if isinstance(text, list):   # some providers return content blocks
        text = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in text)
    text = re.sub(r"```(?:json)?", "", str(text))
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start:end + 1])


def _tokens(msg: AIMessage) -> int:
    usage = getattr(msg, "usage_metadata", None) or {}
    return int(usage.get("total_tokens", 0))


def _next_check(fault_type: str, entity: str, ambiguous_with: list[str]) -> str:
    """A concrete field check that separates the tied explanations."""
    if not ambiguous_with:
        return ""
    site = entity[5:].split("--")[-1] if entity.startswith("LINK:") else entity
    kinds = {fault_type} | {a.split(" at ")[0] for a in ambiguous_with}
    if {"power_loss", "link_failure"} <= kinds:
        return f"check mains power and battery status at {site} before dispatching a fibre or microwave crew."
    if "misconfiguration" in kinds:
        return f"review recent configuration changes on {site} and the nodes above it."
    return "gather more evidence before dispatching."


def _step(agent: str, kind: str, content: str, **extra) -> dict:
    return {"agent": agent, "kind": kind, "content": content, **extra}


class RCAWorkflow:
    def __init__(self, store: GraphStore, llm=None, max_steps: int = 14):
        self.store, self.llm, self.max_steps = store, llm, max_steps

    @property
    def mode(self) -> str:
        return "llm-agents" if self.llm is not None else "graph-analyst"

    # ------------------------------------------------------------------ run
    def run(self, alarms: list[dict]) -> dict:
        ctx = InvestigationContext(self.store, alarms)
        graph = StateGraph(RCAState)
        graph.add_node("triage", lambda s: self._triage(ctx, s))
        graph.add_node("investigator", lambda s: self._investigate(ctx, s))
        graph.add_node("verifier", lambda s: self._verify(ctx, s))
        graph.add_node("reporter", lambda s: self._report(ctx, s))
        graph.add_edge(START, "triage")
        graph.add_edge("triage", "investigator")
        graph.add_edge("investigator", "verifier")
        graph.add_conditional_edges("verifier", lambda s: "investigator" if s.get("feedback") else "reporter",
                                    {"investigator": "investigator", "reporter": "reporter"})
        graph.add_edge("reporter", END)

        t0 = time.perf_counter()
        final = graph.compile().invoke({"retries": 0, "trace": [], "tokens": 0},
                                       {"recursion_limit": 25})
        report = final["report"]
        report.update(mode=self.mode, latency_s=round(time.perf_counter() - t0, 2),
                      tokens=final.get("tokens", 0), trace=final.get("trace", []))
        return report

    # ------------------------------------------------------------ triage
    def _triage(self, ctx: InvestigationContext, state: RCAState) -> dict:
        summary = ctx.alarm_summary()
        if self.llm is None:
            cands = [{"entity": s.entity, "fault_type": s.fault_type, "f1": s.f1,
                      "why": f"explains the storm with F1 {s.f1:.2f}"} for s in rank(ctx.topo, ctx.alarms, 5)]
            return {"candidates": cands,
                    "trace": [_step("triage", "decision",
                                    f"{summary['total_alarms']} alarms, {summary['environmental_noise_alarms']} environmental. "
                                    f"Top candidates: " + ", ".join(f"{c['fault_type']} at {c['entity']}" for c in cands[:3]))]}

        prompt = [
            SystemMessage(content="You are the triage agent in a telecom NOC. Read an alarm storm "
                                  "summary and propose the most likely root causes.\n\n" + ALARM_GUIDE),
            HumanMessage(content="Storm summary:\n" + json.dumps(summary, indent=1) +
                                 '\n\nReply with only JSON: {"observations": ["..."], "candidates": '
                                 '[{"entity": "...", "fault_type": "...", "why": "..."}]} with 3-5 candidates, '
                                 "most likely first. Think about which single failure would make all the "
                                 "unreachable and degraded nodes lose service at once."),
        ]
        msg = self.llm.invoke(prompt)
        try:
            data = _json_from(msg.content)
            cands = data.get("candidates", [])[:5]
            note = "; ".join(data.get("observations", [])[:3])
        except (ValueError, json.JSONDecodeError):
            cands, note = [], "could not parse triage output; investigator starts from the raw summary"
        return {"candidates": cands, "tokens": _tokens(msg),
                "trace": [_step("triage", "decision", note or "candidates proposed",
                                candidates=[f"{c.get('fault_type')} at {c.get('entity')}" for c in cands])]}

    # ------------------------------------------------------- investigator
    def _investigate(self, ctx: InvestigationContext, state: RCAState) -> dict:
        if self.llm is None:
            idx = state.get("retries", 0)
            cands = state.get("candidates") or []
            pick = cands[min(idx, len(cands) - 1)] if cands else {"entity": "", "fault_type": "power_loss"}
            s = score(ctx.topo, ctx.alarms, pick["fault_type"], pick["entity"])
            rivals = [c for c in cands if c is not pick and c.get("f1", 0) >= s.f1 - 0.02]
            confidence = s.f1 / (1 + len(rivals))   # a tie with N rivals leaves 1/(N+1) of the belief
            hyp = {"entity": s.entity, "fault_type": s.fault_type,
                   "confidence": round(confidence, 2), "evidence": self._evidence(ctx, s.fault_type, s.entity)}
            return {"hypothesis": hyp, "feedback": "",
                    "trace": [_step("investigator", "decision", f"Selected {s.fault_type} at {s.entity}")]}

        tools = ctx.langchain_tools()
        by_name = {t.name: t for t in tools}
        model = self.llm.bind_tools(tools)
        cands = state.get("candidates") or []
        task = ("Find the single root cause of this alarm storm. Triage suggested: " +
                (", ".join(f"{c.get('fault_type')} at {c.get('entity')} ({c.get('why', '')})" for c in cands)
                 or "nothing useful") + ".")
        if state.get("feedback"):
            task += "\n\nThe verifier rejected your previous answer:\n" + state["feedback"]
        messages = [
            SystemMessage(content=(
                "You are the investigator agent in a telecom NOC. Use the tools to walk the network "
                "topology and the alarm timeline. Check at least two competing hypotheses with "
                "test_hypothesis before deciding. Prefer the hypothesis that explains the most alarms "
                "with the fewest missing ones; environmental alarms are noise.\n\n" + ALARM_GUIDE +
                '\n\nWhen done, reply with only JSON: {"entity": "...", "fault_type": "...", '
                '"confidence": 0.0-1.0, "evidence": ["short factual statements citing node ids, alarm '
                'types and times"]}')),
            HumanMessage(content=task),
        ]
        trace, tokens = [], 0
        for _ in range(self.max_steps):
            msg = model.invoke(messages)
            tokens += _tokens(msg)
            messages.append(msg)
            if not msg.tool_calls:
                break
            for call in msg.tool_calls:
                fn = by_name.get(call["name"])
                try:
                    result = fn.invoke(call["args"]) if fn else json.dumps({"error": "unknown tool"})
                except Exception as e:  # noqa: BLE001 - surface tool errors to the model
                    result = json.dumps({"error": str(e)})
                trace.append(_step("investigator", "tool_call", str(result)[:600],
                                   tool=call["name"], args=call["args"]))
                messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        else:
            messages.append(HumanMessage(content="Step budget used up. Give your final JSON answer now."))
            msg = self.llm.invoke(messages)
            tokens += _tokens(msg)

        try:
            hyp = _json_from(msg.content)
            hyp["entity"] = normalize_entity(ctx.topo, str(hyp.get("entity", "")))
            hyp.setdefault("evidence", [])
        except (ValueError, json.JSONDecodeError):
            hyp = {"entity": "", "fault_type": "", "confidence": 0.0, "evidence": [],
                   "error": "investigator did not return valid JSON"}
        trace.append(_step("investigator", "decision",
                           f"Concluded {hyp.get('fault_type')} at {hyp.get('entity')}"))
        return {"hypothesis": hyp, "feedback": "", "trace": trace, "tokens": tokens}

    # ------------------------------------------------------------ verifier
    def _verify(self, ctx: InvestigationContext, state: RCAState) -> dict:
        hyp = state["hypothesis"]
        s = score(ctx.topo, ctx.alarms, hyp.get("fault_type", ""), hyp.get("entity", ""))
        verification = s.brief()
        retries = state.get("retries", 0)
        if s.f1 < PASS_F1 and retries < MAX_RETRIES:
            feedback = (f"'{verification['hypothesis']}' explains the storm poorly (F1 {s.f1:.2f}). "
                        f"Unexplained alarms: {verification['unexplained_alarms'] or 'none'}. "
                        f"Predicted but missing: {verification['expected_but_missing'] or 'none'}. "
                        "Look further upstream or consider another fault type.")
            return {"verification": verification, "feedback": feedback, "retries": retries + 1,
                    "trace": [_step("verifier", "rejected", feedback)]}
        verdict = "accepted" if s.f1 >= PASS_F1 else "accepted with low confidence (retry budget used)"
        return {"verification": verification, "feedback": "",
                "trace": [_step("verifier", "accepted",
                                f"{verdict}: {verification['hypothesis']} explains "
                                f"{verification['explained_alarms']} alarms (F1 {s.f1:.2f})")]}

    # ------------------------------------------------------------ reporter
    def _report(self, ctx: InvestigationContext, state: RCAState) -> dict:
        hyp, ver = state["hypothesis"], state["verification"]
        s = score(ctx.topo, ctx.alarms, hyp.get("fault_type", ""), hyp.get("entity", ""))
        correlated = set(s.explained_ids)
        total = len(ctx.alarms)
        uncorrelated = [a for a in ctx.alarms if a["id"] not in correlated]
        impact_sites = sorted({a["node"] for a in ctx.alarms if a["id"] in correlated
                               and a["node"] in ctx.topo.nodes and ctx.topo.nodes[a["node"]].type == "site"})
        impact_cells = sorted({a["node"] for a in ctx.alarms
                               if a["id"] in correlated and a["type"] == "CELL_UNAVAILABLE"})
        others = [r for r in rank(ctx.topo, ctx.alarms, 4) if (r.entity, r.fault_type) != (s.entity, s.fault_type)]
        alternatives = [f"{r.fault_type} at {r.entity} (F1 {r.f1:.2f})" for r in others[:3]]
        ambiguous_with = [f"{r.fault_type} at {r.entity}" for r in others if r.f1 >= s.f1 - 0.02 and s.f1 > 0]
        facts = {
            "root_cause": s.entity, "fault_type": s.fault_type,
            "confidence": hyp.get("confidence"), "evidence": hyp.get("evidence", []),
            "verification": ver, "ambiguous_with": ambiguous_with,
            "next_check": _next_check(s.fault_type, s.entity, ambiguous_with),
            "impacted_sites": impact_sites,
            "cells_unavailable": len(impact_cells),
            "correlated_alarms": len(correlated), "total_alarms": total,
            "uncorrelated_alarms": [f"{a['type']} on {a['node']}" for a in uncorrelated],
        }
        tokens, trace = 0, []
        if self.llm is None:
            summary = (f"Most likely root cause: {s.fault_type.replace('_', ' ')} at {s.entity}. "
                       f"It explains {len(correlated)} of {total} alarms (F1 {s.f1:.2f}), affecting "
                       f"{len(impact_sites)} radio sites and {len(impact_cells)} cells. "
                       f"{len(uncorrelated)} alarms are unrelated and left open for separate handling.")
            if ambiguous_with:
                summary += (f" The alarms fit {', '.join(ambiguous_with)} equally well; "
                            f"{facts['next_check']}")
        else:
            msg = self.llm.invoke([
                SystemMessage(content="You are the reporting agent in a telecom NOC. Write a concise incident "
                                      "summary (4-6 sentences) for the on-call engineer: what failed, the "
                                      "evidence, the customer impact, and the first recommended action. "
                                      "Use only the facts given; do not invent anything."),
                HumanMessage(content=json.dumps(facts, indent=1)),
            ])
            tokens = _tokens(msg)
            content = msg.content
            if isinstance(content, list):
                content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
            summary = str(content).strip()
        trace.append(_step("reporter", "decision", f"Collapsed {len(correlated)} of {total} alarms into one incident"))
        report = {
            **facts,
            "confidence": hyp.get("confidence", round(s.f1, 2)),
            "summary": summary,
            "correlated_alarm_ids": sorted(correlated),
            "alarm_reduction": round(1 - (1 + len(uncorrelated)) / total, 3) if total else 0.0,
            "alternatives": alternatives,
        }
        return {"report": report, "trace": trace, "tokens": tokens}

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _evidence(ctx: InvestigationContext, fault_type: str, entity: str) -> list[str]:
        topo, ev = ctx.topo, []
        if entity.startswith("LINK:"):
            a, b = entity[5:].split("--")
            for x, y in ((a, b), (b, a)):
                for al in ctx.alarms:
                    if al["node"] == x and al["type"] == "LINK_DOWN" and al.get("remote") == y:
                        ev.append(f"{x} reported LINK_DOWN towards {y} at t{al['t']:+.0f}s")
            silent = [x for x in (a, b) if not any(al["node"] == x and al["type"] == "LINK_DOWN" for al in ctx.alarms)]
            if silent:
                ev.append(f"No LINK_DOWN from {', '.join(silent)}: consistent with it being cut off from the NMS")
        else:
            own = ctx.alarmed(entity)
            if own:
                ev.append(f"{entity} raised " + ", ".join(f"{a['type']} (t{a['t']:+.0f}s)" for a in own))
            reports = [a for a in ctx.alarms if a.get("remote") == entity]
            if reports:
                ev.append("Neighbours reported links down towards it: " + ", ".join(a["node"] for a in reports))
            if fault_type == "power_loss" and not any(a["type"] == "DYING_GASP" for a in own):
                ev.append("No dying gasp received, so a cut uplink cannot be ruled out")
            if fault_type == "misconfiguration":
                s1 = [a["node"] for a in ctx.alarms if a["type"] == "S1_LINK_FAILURE"]
                ev.append(f"{len(s1)} sites are reachable for management but report S1 failures: data plane broken at {entity}")
        deps = topo.dependents(entity) if entity in topo.nodes else []
        if deps:
            hit = [d for d in deps if ctx.alarmed(d)]
            ev.append(f"{len(hit)} of {len(deps)} nodes that depend on {entity} are alarmed")
        return ev
