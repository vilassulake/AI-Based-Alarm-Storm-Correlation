"""Rule-based time-window correlation: the classic NOC baseline.

1. The earliest critical/major alarm is declared the root cause
   (LINK_DOWN alarms point at the link itself).
2. Every alarm within the correlation window after it is grouped into the same incident.
No topology knowledge is used.
"""
from __future__ import annotations

from .topology import link_id

WINDOW_S = 300


def baseline_rca(alarms: list[dict], window_s: float = WINDOW_S) -> dict:
    ordered = sorted(alarms, key=lambda a: a["t"])
    primary = next((a for a in ordered if a["severity"] in ("critical", "major")), None)
    if primary is None:
        return {"root_cause": None, "fault_type": None, "correlated_alarm_ids": []}
    root = link_id(primary["node"], primary["remote"]) if primary["type"] == "LINK_DOWN" and primary["remote"] else primary["node"]
    fault_type = {"LINK_DOWN": "link_failure", "DYING_GASP": "power_loss",
                  "NODE_UNREACHABLE": "power_loss"}.get(primary["type"], "unknown")
    correlated = [a["id"] for a in ordered if primary["t"] <= a["t"] <= primary["t"] + window_s]
    return {
        "root_cause": root, "fault_type": fault_type,
        "correlated_alarm_ids": correlated,
        "evidence": [f"Earliest critical/major alarm: {primary['type']} on {primary['node']} at t{primary['t']:+.0f}s",
                     f"{len(correlated) - 1} alarms within {window_s:.0f}s grouped into the incident"],
    }
