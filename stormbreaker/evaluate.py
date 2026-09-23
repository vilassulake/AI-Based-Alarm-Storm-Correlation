"""Evaluate root-cause accuracy and alarm reduction on labelled simulated incidents.

    python -m stormbreaker.evaluate --n 60                          # baseline vs graph analyst
    python -m stormbreaker.evaluate --n 30 --llm anthropic          # + LLM agents
    python -m stormbreaker.evaluate --n 30 --llm ollama --model llama3.1

Methods:
  baseline  rule-based time-window correlation (earliest critical/major alarm = root cause)
  analyst   LangGraph workflow with deterministic agents (model-based diagnosis, no LLM)
  agents    LangGraph workflow with LLM agents (only if --llm is given)

Metrics:
  accuracy          predicted root cause == injected fault location
  within 1 hop      prediction is the fault or directly adjacent to it
  alarm reduction   1 - (1 incident + uncorrelated alarms) / total alarms
  correlation prec. share of alarms grouped into the incident that the fault really caused
  correlation rec.  share of fault-caused alarms that were grouped into the incident
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from .agents import RCAWorkflow
from .baseline import baseline_rca
from .config import get_settings
from .llm import make_llm
from .simulator import FAULT_TYPES, generate_scenario
from .store import InMemoryStore
from .topology import generate_topology


def _row(method, sc, pred_root, pred_type, correlated, topo, latency, tokens=0):
    truth = set(sc.truth()["caused_alarm_ids"])
    corr = set(correlated)
    total = len(sc.alarms)
    uncorrelated = total - len(corr)
    return {
        "method": method, "scenario": sc.id, "seed": sc.seed, "fault_type": sc.fault_type,
        "true_root": sc.root, "pred_root": pred_root or "", "pred_type": pred_type or "",
        "correct": pred_root == sc.root,
        "within_1_hop": bool(pred_root) and topo.exists(pred_root) and topo.hop_distance(pred_root, sc.root) <= 1,
        "alarms": total,
        "alarm_reduction": round(1 - (1 + uncorrelated) / total, 4) if corr else 0.0,
        "corr_precision": round(len(corr & truth) / len(corr), 4) if corr else 0.0,
        "corr_recall": round(len(corr & truth) / len(truth), 4) if truth else 0.0,
        "latency_s": round(latency, 3), "tokens": tokens,
    }


def summarize(rows: list[dict]) -> dict:
    out = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        rs = [r for r in rows if r["method"] == method]
        by_type = defaultdict(list)
        for r in rs:
            by_type[r["fault_type"]].append(r["correct"])
        out[method] = {
            "n": len(rs),
            "accuracy": statistics.mean(r["correct"] for r in rs),
            "within_1_hop": statistics.mean(r["within_1_hop"] for r in rs),
            "alarm_reduction": statistics.mean(r["alarm_reduction"] for r in rs),
            "corr_precision": statistics.mean(r["corr_precision"] for r in rs),
            "corr_recall": statistics.mean(r["corr_recall"] for r in rs),
            "latency_s": statistics.mean(r["latency_s"] for r in rs),
            "tokens": statistics.mean(r["tokens"] for r in rs),
            "accuracy_by_fault": {k: statistics.mean(v) for k, v in sorted(by_type.items())},
        }
    return out


def render(summary: dict, n: int, avg_alarms: float, llm_label: str) -> str:
    lines = ["# StormBreaker evaluation", "",
             f"{n} labelled simulated incidents (balanced across fault types), "
             f"{avg_alarms:.1f} alarms per storm on average. LLM: {llm_label}.", "",
             "| Method | Root-cause accuracy | Within 1 hop | Alarm reduction | Correlation precision | Correlation recall | Latency (s) |",
             "|---|---|---|---|---|---|---|"]
    names = {"baseline": "Rule-based correlation (baseline)", "analyst": "Graph analyst (LangGraph, no LLM)",
             "agents": "LLM agents (LangGraph)"}
    for m, s in summary.items():
        lines.append(f"| {names.get(m, m)} | {s['accuracy']:.1%} | {s['within_1_hop']:.1%} | "
                     f"{s['alarm_reduction']:.1%} | {s['corr_precision']:.1%} | {s['corr_recall']:.1%} | "
                     f"{s['latency_s']:.2f} |")
    lines += ["", "Accuracy by fault type:", "", "| Method | " + " | ".join(FAULT_TYPES) + " |",
              "|---|" + "---|" * len(FAULT_TYPES)]
    for m, s in summary.items():
        lines.append(f"| {names.get(m, m)} | " +
                     " | ".join(f"{s['accuracy_by_fault'].get(f, 0):.1%}" for f in FAULT_TYPES) + " |")
    if "agents" in summary:
        lines += ["", f"LLM agents used {summary['agents']['tokens']:.0f} tokens per incident on average."]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--llm", default=None, help="none | anthropic | bedrock | openai | ollama")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    settings = get_settings()

    topo = generate_topology(settings.topology_seed)
    store = InMemoryStore(topo)
    scenarios = [generate_scenario(topo, seed=args.seed * 1000 + i, fault_type=FAULT_TYPES[i % 3])
                 for i in range(args.n)]
    analyst = RCAWorkflow(store)
    provider = args.llm or settings.llm_provider
    llm = make_llm(provider, args.model or settings.llm_model, aws_region=settings.aws_region,
                   ollama_url=settings.ollama_url)
    agents = RCAWorkflow(store, llm, settings.max_agent_steps) if llm else None

    rows, details = [], []
    for i, sc in enumerate(scenarios, 1):
        alarms = sc.public_alarms()
        t0 = time.perf_counter()
        b = baseline_rca(alarms)
        rows.append(_row("baseline", sc, b["root_cause"], b["fault_type"], b["correlated_alarm_ids"],
                         topo, time.perf_counter() - t0))
        for name, wf in (("analyst", analyst), ("agents", agents)):
            if wf is None:
                continue
            try:
                r = wf.run(alarms)
                rows.append(_row(name, sc, r["root_cause"], r["fault_type"], r["correlated_alarm_ids"],
                                 topo, r["latency_s"], r["tokens"]))
                details.append({"scenario": sc.id, "method": name, "truth": sc.truth(), "report": r})
            except Exception as e:  # noqa: BLE001 - keep evaluating; count as a miss
                print(f"  {name} failed on {sc.id}: {e}")
                rows.append(_row(name, sc, None, None, [], topo, 0.0))
        print(f"[{i}/{len(scenarios)}] {sc.fault_type:17s} {sc.root:22s} " +
              " ".join(f"{r['method']}={'ok' if r['correct'] else r['pred_root'] or '-'}"
                       for r in rows if r["scenario"] == sc.id))

    summary = summarize(rows)
    avg_alarms = statistics.mean(len(s.alarms) for s in scenarios)
    md = render(summary, len(scenarios), avg_alarms,
                f"{provider} ({llm.__class__.__name__})" if llm else "none")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"eval-{stamp}.md").write_text(md, encoding="utf-8")
    with open(out / f"eval-{stamp}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / f"eval-{stamp}-reports.json").write_text(json.dumps(details, indent=1, default=str), encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
