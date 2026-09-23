"""Model-based hypothesis testing: how well does a candidate fault explain the observed alarms?

For a hypothesis (fault type + entity) we compute the alarms it predicts (`signature`) and
compare with what was observed, ignoring environmental alarm types that are never symptoms of
transport faults. This powers the `test_hypothesis` tool, the verifier, and the
deterministic graph analyst.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .simulator import FAULT_TYPES, NOISE_TYPES, eligible_targets, signature
from .topology import Topology

# Tie-break order when two hypotheses explain the alarms equally well. Without a dying-gasp,
# a leaf site losing power looks exactly like its uplink failing; link cuts are the more common
# explanation, so they are ranked first.
_PRIOR_ORDER = {"link_failure": 0, "power_loss": 1, "misconfiguration": 2}


def normalize_entity(topo: Topology, entity: str) -> str:
    e = entity.strip().strip("'\"")
    if "--" in e:
        from .topology import link_id
        a, _, b = e.replace("LINK:", "").replace("link:", "").partition("--")
        return link_id(a.strip(), b.strip())
    return e.upper()


@dataclass
class HypothesisScore:
    fault_type: str
    entity: str
    f1: float
    precision: float
    recall: float
    explained_ids: list[str] = field(default_factory=list)
    unexplained: list[dict] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def brief(self, limit: int = 8) -> dict:
        return {
            "hypothesis": f"{self.fault_type} at {self.entity}",
            "f1": round(self.f1, 3), "precision": round(self.precision, 3),
            "recall": round(self.recall, 3), "explained_alarms": len(self.explained_ids),
            "unexplained_alarms": [f"{u['node']} {u['type']}{' -> ' + u['remote'] if u['remote'] else ''}"
                                   for u in self.unexplained[:limit]],
            "expected_but_missing": self.missing[:limit],
        }


def observed(alarms: list[dict]) -> dict[tuple, list[str]]:
    obs: dict[tuple, list[str]] = {}
    for a in alarms:
        if a["type"] in NOISE_TYPES:
            continue
        obs.setdefault((a["node"], a["type"], a.get("remote", "")), []).append(a["id"])
    return obs


def score(topo: Topology, alarms: list[dict], fault_type: str, entity: str) -> HypothesisScore:
    entity = normalize_entity(topo, entity)
    if fault_type not in FAULT_TYPES or entity not in eligible_targets(topo, fault_type):
        return HypothesisScore(fault_type, entity, 0.0, 0.0, 0.0,
                               missing=[f"{fault_type} at {entity} is not a valid hypothesis"])
    sig = signature(topo, fault_type, entity)
    obs = observed(alarms)
    required = {k for k, optional in sig.items() if not optional}
    matched = obs.keys() & sig.keys()
    missing = required - obs.keys()
    extra = obs.keys() - sig.keys()
    tp = len(matched)
    precision = tp / (tp + len(missing)) if tp + len(missing) else 0.0
    recall = tp / (tp + len(extra)) if tp + len(extra) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    by_key = {(a["node"], a["type"], a.get("remote", "")): a for a in alarms}
    return HypothesisScore(
        fault_type, entity, f1, precision, recall,
        explained_ids=sorted(i for k in matched for i in obs[k]),
        unexplained=[by_key[k] for k in sorted(extra)],
        missing=[f"{k[0]} {k[1]}{' -> ' + k[2] if k[2] else ''}" for k in sorted(missing)],
    )


def rank(topo: Topology, alarms: list[dict], top_k: int = 5) -> list[HypothesisScore]:
    obs_nodes = {k[0] for k in observed(alarms)} | {k[2] for k in observed(alarms) if k[2]}
    obs_nodes |= {topo.cell_site.get(n, n) for n in obs_nodes}
    scores = []
    for ft in FAULT_TYPES:
        for e in eligible_targets(topo, ft):
            # cheap pruning: a fault must touch at least one alarmed node or its neighbours
            ends = set(e[5:].split("--")) if e.startswith("LINK:") else {e}
            near = ends | {m for x in ends for m, _ in topo.adj.get(x, [])}
            if near & obs_nodes:
                scores.append(score(topo, alarms, ft, e))
    scores.sort(key=lambda s: (-round(s.f1, 6), -s.recall, _PRIOR_ORDER[s.fault_type], s.entity))
    return scores[:top_k]
