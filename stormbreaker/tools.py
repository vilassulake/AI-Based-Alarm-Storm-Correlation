"""Investigation tools shared by the LLM agents and the deterministic analyst."""
from __future__ import annotations

import json
from collections import Counter

from langchain_core.tools import tool

from .analysis import normalize_entity, score
from .simulator import NOISE_TYPES
from .store import GraphStore

ALARM_GUIDE = """Alarm semantics in this network:
- NODE_UNREACHABLE: raised by the NMS when polling fails. Polling is slow (core 30s, agg 60s,
  sites up to 180s), so the failed node is often NOT the earliest alarm.
- LINK_DOWN (remote=X): trap from a live, reachable node saying its link to X went down.
  A node cut off from the NMS cannot deliver its traps, so the far side is often silent.
- DYING_GASP: last message from a node losing power (sent only ~60% of the time).
- REDUNDANCY_LOST: a dual-homed aggregation switch lost one of its two core uplinks.
- S1_LINK_FAILURE: a reachable site whose user-plane path to the core is broken.
  Sites that are reachable but have S1 failures point to a misconfiguration upstream.
- CELL_UNAVAILABLE: reported by the core network for each cell of a site with no service.
- CONFIG_CHANGE: configuration event, often minutes before the symptoms.
- HIGH_TEMPERATURE, FAN_FAILURE, HIGH_CPU, POWER_SUPPLY_DEGRADED, LICENSE_EXPIRY_WARNING:
  environmental noise, never caused by transport faults.
Fault types: power_loss (node), link_failure (link, written LINK:A--B), misconfiguration (node)."""


def _compact(a: dict) -> str:
    remote = f" remote={a['remote']}" if a.get("remote") else ""
    return f"{a['id']} t{a['t']:+.0f}s {a['severity']} {a['type']} on {a['node']}{remote}"


class InvestigationContext:
    def __init__(self, store: GraphStore, alarms: list[dict]):
        self.store = store
        self.topo = store.snapshot()
        self.alarms = sorted(alarms, key=lambda a: a["t"])

    def alarmed(self, entity: str) -> list[dict]:
        return [a for a in self.alarms if a["node"] == entity]

    # ---- tool implementations (plain Python, JSON-friendly) -----------
    def alarm_summary(self) -> dict:
        causal = [a for a in self.alarms if a["type"] not in NOISE_TYPES]
        sites_cut = sorted({a["node"] for a in causal
                            if a["type"] == "NODE_UNREACHABLE" and self.topo.nodes[a["node"]].type == "site"})
        return {
            "total_alarms": len(self.alarms),
            "by_type": dict(Counter(a["type"] for a in self.alarms).most_common()),
            "environmental_noise_alarms": len(self.alarms) - len(causal),
            "first_alarms": [_compact(a) for a in causal[:8]],
            "nodes_with_transport_alarms": sorted({self.topo.cell_site.get(a["node"], a["node"])
                                                   for a in causal})[:40],
            "unreachable_sites": sites_cut,
        }

    def alarms_on(self, node: str) -> dict:
        topo = self.topo
        if not topo.exists(node):
            return {"error": f"unknown node {node}"}
        own = [_compact(a) for a in self.alarmed(node)]
        cells = topo.nodes[node].cells if node in topo.nodes else []
        cell_alarms = [a for a in self.alarms if a["node"] in cells]
        return {"node": node, "alarms": own,
                "cells_unavailable": sorted({a["node"] for a in cell_alarms if a["type"] == "CELL_UNAVAILABLE"}),
                "remote_link_down_reports": [_compact(a) for a in self.alarms if a.get("remote") == node]}

    def timeline(self, offset: int = 0, limit: int = 30) -> dict:
        page = self.alarms[offset:offset + limit]
        return {"offset": offset, "total": len(self.alarms), "alarms": [_compact(a) for a in page]}

    def node_info(self, node: str) -> dict:
        n = self.topo.nodes.get(node)
        if not n:
            return {"error": f"unknown node {node}"}
        return {"id": n.id, "type": n.type, "role": n.role, "layer": n.layer, "region": n.region,
                "cells": n.cells, "alarm_count": len(self.alarmed(node))}

    def neighbours(self, node: str) -> dict:
        if node not in self.topo.nodes:
            return {"error": f"unknown node {node}"}
        me = self.topo.nodes[node].layer
        out = []
        for n in self.store.neighbours(node):
            direction = "upstream" if n["layer"] < me else "downstream" if n["layer"] > me else "peer"
            out.append({**n, "direction": direction, "alarms": [a["type"] for a in self.alarmed(n["id"])]})
        return {"node": node, "neighbours": out}

    def upstream(self, node: str) -> dict:
        path = self.store.upstream_path(node)
        return {"node": node, "path_to_core": path,
                "alarmed_on_path": [p for p in path if self.alarmed(p)]}

    def downstream(self, node: str) -> dict:
        deps = self.topo.dependents(node)
        alarmed = [d for d in deps if self.alarmed(d)]
        return {"node": node, "dependent_nodes": deps, "dependent_nodes_with_alarms": alarmed,
                "coverage": f"{len(alarmed)}/{len(deps)}" if deps else "no single-homed dependents"}

    def test_hypothesis(self, entity: str, fault_type: str) -> dict:
        return score(self.topo, self.alarms, fault_type, normalize_entity(self.topo, entity)).brief()

    # ---- LangChain tool wrappers ---------------------------------------
    def langchain_tools(self) -> list:
        ctx = self

        @tool
        def get_alarm_summary() -> str:
            """Overview of the alarm storm: counts by type, first causal alarms, affected nodes."""
            return json.dumps(ctx.alarm_summary())

        @tool
        def get_alarm_timeline(offset: int = 0, limit: int = 30) -> str:
            """Time-ordered alarms (t is seconds relative to the fault). Page with offset/limit."""
            return json.dumps(ctx.timeline(offset, limit))

        @tool
        def get_alarms_for_node(node_id: str) -> str:
            """Alarms raised on a node, its cells, and LINK_DOWN reports from neighbours about it."""
            return json.dumps(ctx.alarms_on(node_id.strip().upper()))

        @tool
        def get_node(node_id: str) -> str:
            """Node details: type (core/agg/site), role (hub/tail), layer, region, cells."""
            return json.dumps(ctx.node_info(node_id.strip().upper()))

        @tool
        def get_neighbours(node_id: str) -> str:
            """Directly linked nodes with link ids, direction (upstream/downstream) and their alarms."""
            return json.dumps(ctx.neighbours(node_id.strip().upper()))

        @tool
        def get_upstream_path(node_id: str) -> str:
            """Path from a node (or cell) towards the core, and which nodes on it have alarms."""
            return json.dumps(ctx.upstream(node_id.strip().upper()))

        @tool
        def get_downstream_dependents(node_id: str) -> str:
            """Nodes that lose connectivity if this node fails, and how many of them are alarmed."""
            return json.dumps(ctx.downstream(node_id.strip().upper()))

        @tool
        def test_hypothesis(entity: str, fault_type: str) -> str:
            """Simulate a fault and compare its predicted alarms with the observed storm.
            entity: node id (e.g. AGG-02) or link (LINK:AGG-02--RS-005).
            fault_type: power_loss | link_failure | misconfiguration.
            Returns f1/precision/recall, unexplained observed alarms and expected-but-missing alarms."""
            return json.dumps(ctx.test_hypothesis(entity, fault_type))

        return [get_alarm_summary, get_alarm_timeline, get_alarms_for_node, get_node,
                get_neighbours, get_upstream_path, get_downstream_dependents, test_hypothesis]
