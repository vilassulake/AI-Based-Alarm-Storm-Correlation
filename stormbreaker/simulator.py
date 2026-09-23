"""Fault injection and alarm-storm propagation.

The same propagation model is used in two ways:
  * `signature()` - deterministic: which alarms a fault *should* raise (used to test hypotheses)
  * `generate_scenario()` - stochastic: realistic timing, lost/optional alarms and noise

Realism built in:
  * Traps from nodes cut off from the NMS are lost (an isolated site can't report its own link down).
  * Unreachability is detected by polling, so the failed node is often *not* the earliest alarm.
  * Dying-gasp messages are sent only some of the time.
  * A misconfigured node stays manageable; only the data plane breaks, and the node itself may
    raise nothing (or a config-change event minutes before the symptoms).
  * Cell outages are reported by the core network, independently of the transport path.
  * Unrelated environmental alarms (fans, temperature, CPU) are mixed in.
"""
from __future__ import annotations

import random
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

from .topology import Topology

FAULT_TYPES = ("power_loss", "link_failure", "misconfiguration")

ALARM_SEVERITY = {
    "NODE_UNREACHABLE": "critical", "DYING_GASP": "critical", "CELL_UNAVAILABLE": "critical",
    "LINK_DOWN": "major", "S1_LINK_FAILURE": "major", "REDUNDANCY_LOST": "minor",
    "CONFIG_CHANGE": "warning",
}
NOISE_SEVERITY = {
    "HIGH_TEMPERATURE": "minor", "FAN_FAILURE": "major", "HIGH_CPU": "minor",
    "POWER_SUPPLY_DEGRADED": "minor", "LICENSE_EXPIRY_WARNING": "warning",
}
NOISE_TYPES = frozenset(NOISE_SEVERITY)
OPTIONAL_PROB = {"DYING_GASP": 0.6, "CONFIG_CHANGE": 0.6}
POLL_INTERVAL_S = {"core": 30, "agg": 60, "site": 180}

Key = tuple[str, str, str]   # (entity, alarm type, remote end or "")


@dataclass
class Alarm:
    id: str
    node: str
    type: str
    severity: str
    t: float                     # seconds relative to the fault (negative = before)
    time: str                    # ISO timestamp
    remote: str = ""             # for LINK_DOWN: the far end of the link
    caused_by_fault: bool = True  # ground truth, hidden from the analysers

    def public(self) -> dict:
        d = asdict(self)
        d.pop("caused_by_fault")
        return d


@dataclass
class Scenario:
    id: str
    fault_type: str
    root: str
    seed: int
    alarms: list[Alarm] = field(default_factory=list)

    def public_alarms(self) -> list[dict]:
        return [a.public() for a in self.alarms]

    def truth(self) -> dict:
        return {"fault_type": self.fault_type, "root": self.root,
                "caused_alarm_ids": [a.id for a in self.alarms if a.caused_by_fault]}


def _fault_sets(topo: Topology, fault_type: str, root: str):
    dead_nodes, dead_links, misconfig = set(), set(), None
    if fault_type == "power_loss":
        dead_nodes = {root}
    elif fault_type == "link_failure":
        dead_links = {root}
    elif fault_type == "misconfiguration":
        misconfig = root
    else:
        raise ValueError(f"unknown fault type {fault_type}")
    return dead_nodes, dead_links, misconfig


def signature(topo: Topology, fault_type: str, root: str) -> dict[Key, bool]:
    """Alarms a fault should produce. Value True = optional (may legitimately be absent)."""
    dead_nodes, dead_links, misconfig = _fault_sets(topo, fault_type, root)
    mgmt = topo.reachable(dead_nodes, dead_links)
    data = topo.reachable(dead_nodes | ({misconfig} if misconfig else set()), dead_links)
    sig: dict[Key, bool] = {}

    for n, node in topo.nodes.items():
        if n in dead_nodes:
            sig[(n, "NODE_UNREACHABLE", "")] = False
            sig[(n, "DYING_GASP", "")] = True
            continue
        if n not in mgmt:                      # alive but cut off: its own traps are lost
            sig[(n, "NODE_UNREACHABLE", "")] = False
            continue
        lost_uplinks = 0
        for m, lid in topo.adj[n]:
            if m in dead_nodes or lid in dead_links:
                sig[(n, "LINK_DOWN", m)] = False
                if topo.nodes[m].layer < node.layer:
                    lost_uplinks += 1
        if node.type == "agg" and lost_uplinks:
            sig[(n, "REDUNDANCY_LOST", "")] = False
        if node.type == "site" and n not in data:
            sig[(n, "S1_LINK_FAILURE", "")] = False

    for n, node in topo.nodes.items():
        if node.type == "site" and n not in data:
            for c in node.cells:
                sig[(c, "CELL_UNAVAILABLE", "")] = False
    if misconfig:
        sig[(misconfig, "CONFIG_CHANGE", "")] = True
    return sig


def eligible_targets(topo: Topology, fault_type: str) -> list[str]:
    if fault_type == "power_loss":
        return [n for n, v in topo.nodes.items()]
    if fault_type == "link_failure":
        return list(topo.links)
    return [n for n, v in topo.nodes.items() if v.type == "agg" or v.role == "hub"]


def _delay(rng: random.Random, topo: Topology, entity: str, alarm_type: str) -> float:
    if alarm_type == "NODE_UNREACHABLE":
        return round(rng.uniform(3, POLL_INTERVAL_S[topo.nodes[entity].type]), 1)
    lo, hi = {"DYING_GASP": (0, 1), "LINK_DOWN": (1, 5), "REDUNDANCY_LOST": (2, 10),
              "CELL_UNAVAILABLE": (5, 30), "S1_LINK_FAILURE": (3, 20),
              "CONFIG_CHANGE": (-600, -30)}[alarm_type]
    return round(rng.uniform(lo, hi), 1)


def generate_scenario(topo: Topology, seed: int | None = None, fault_type: str | None = None,
                      target: str | None = None, noise: int = 4) -> Scenario:
    seed = seed if seed is not None else random.randrange(1_000_000)
    rng = random.Random(seed)
    fault_type = fault_type or rng.choice(FAULT_TYPES)
    targets = eligible_targets(topo, fault_type)
    if target is None:
        # sites fail far more often than core equipment
        weights = [1 if (topo.nodes.get(t) and topo.nodes[t].type == "core") else 3 for t in targets]
        target = rng.choices(targets, weights=weights)[0]
    elif target not in targets:
        raise ValueError(f"{target} is not a valid target for {fault_type}")

    base = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=rng.randrange(0, 30 * 86400))
    raw: list[tuple[float, str, str, str, bool]] = []
    for (entity, atype, remote), optional in signature(topo, fault_type, target).items():
        if optional and rng.random() > OPTIONAL_PROB[atype]:
            continue
        host = topo.cell_site.get(entity, entity)
        raw.append((_delay(rng, topo, host, atype), entity, atype, remote, True))

    transport = list(topo.nodes)
    for _ in range(rng.randint(max(0, noise - 2), noise + 2)):
        atype = rng.choice(list(NOISE_SEVERITY))
        raw.append((round(rng.uniform(-600, 300), 1), rng.choice(transport), atype, "", False))

    raw.sort(key=lambda r: r[0])
    alarms = []
    for i, (t, entity, atype, remote, caused) in enumerate(raw, 1):
        sev = ALARM_SEVERITY.get(atype) or NOISE_SEVERITY[atype]
        alarms.append(Alarm(f"A{i:04d}", entity, atype, sev, t,
                            (base + timedelta(seconds=t)).isoformat(timespec="seconds"),
                            remote, caused))
    return Scenario(uuid.uuid4().hex[:12], fault_type, target, seed, alarms)
