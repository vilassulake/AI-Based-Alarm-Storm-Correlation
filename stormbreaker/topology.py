"""Telecom transport network model and generator.

Layout (a simplified mobile backhaul):
    CORE-1 === CORE-2                 core routers (the NMS reaches the network through them)
      \\  \\    /  /
       AGG-01 .. AGG-04               aggregation switches, dual-homed to both cores
         |
       RS-001 (hub site)              radio sites, single-homed; hubs can chain tail sites
         |
       RS-002 (tail site)             over microwave
Each radio site hosts cells (e.g. RS-001-C1..C3). Cells are not transport nodes.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import asdict, dataclass, field


def link_id(a: str, b: str) -> str:
    x, y = sorted((a, b))
    return f"LINK:{x}--{y}"


def parse_link(entity: str) -> tuple[str, str] | None:
    if not entity.startswith("LINK:"):
        return None
    a, _, b = entity[5:].partition("--")
    return (a, b) if a and b else None


@dataclass
class Node:
    id: str
    type: str            # core | agg | site
    layer: int           # 0 core, 1 agg, 2 hub site, 3 tail site
    region: str
    role: str = ""       # hub | tail for sites
    cells: list[str] = field(default_factory=list)


@dataclass
class Link:
    id: str
    up: str              # end closer to the core
    down: str
    medium: str          # fibre | microwave


class Topology:
    def __init__(self, nodes: dict[str, Node], links: dict[str, Link]):
        self.nodes, self.links = nodes, links
        self.adj: dict[str, list[tuple[str, str]]] = {n: [] for n in nodes}
        for l in links.values():
            self.adj[l.up].append((l.down, l.id))
            self.adj[l.down].append((l.up, l.id))
        self.cell_site = {c: n.id for n in nodes.values() for c in n.cells}
        self.cores = [n.id for n in nodes.values() if n.type == "core"]

    # ---- queries -------------------------------------------------------
    def exists(self, entity: str) -> bool:
        return entity in self.nodes or entity in self.links or entity in self.cell_site

    def neighbours(self, node: str) -> list[tuple[str, str]]:
        return list(self.adj.get(node, []))

    def reachable(self, dead_nodes: set[str] = frozenset(), dead_links: set[str] = frozenset()) -> set[str]:
        """Transport nodes reachable from any live core."""
        seen = {c for c in self.cores if c not in dead_nodes}
        queue = deque(seen)
        while queue:
            n = queue.popleft()
            for m, lid in self.adj[n]:
                if m not in seen and m not in dead_nodes and lid not in dead_links:
                    seen.add(m)
                    queue.append(m)
        return seen

    def dependents(self, node: str) -> list[str]:
        """Nodes that lose connectivity if `node` fails (single points of failure below it)."""
        if node not in self.nodes:
            return []
        base = self.reachable()
        return sorted(base - self.reachable(dead_nodes={node}) - {node})

    def upstream_path(self, node: str) -> list[str]:
        if node in self.cell_site:
            return [node] + self.upstream_path(self.cell_site[node])
        if node not in self.nodes:
            return []
        prev = {node: None}
        queue = deque([node])
        while queue:
            n = queue.popleft()
            if self.nodes[n].type == "core":
                path = []
                while n is not None:
                    path.append(n)
                    n = prev[n]
                return path
            for m, _ in sorted(self.adj[n]):
                if m not in prev:
                    prev[m] = n
                    queue.append(m)
        return [node]

    def hop_distance(self, a: str, b: str) -> int:
        """Hops between two entities (nodes, cells or links); links count as their endpoints."""
        def ends(e):
            if e in self.cell_site:
                return {self.cell_site[e]}
            p = parse_link(e)
            return set(p) if p else {e}
        src, dst = ends(a), ends(b)
        if src & dst:
            return 0
        dist = {s: 0 for s in src if s in self.nodes}
        queue = deque(dist)
        while queue:
            n = queue.popleft()
            for m, _ in self.adj[n]:
                if m not in dist:
                    dist[m] = dist[n] + 1
                    if m in dst:
                        return dist[m]
                    queue.append(m)
        return 99

    # ---- serialisation -------------------------------------------------
    def to_dict(self) -> dict:
        return {"nodes": [asdict(n) for n in self.nodes.values()],
                "links": [asdict(l) for l in self.links.values()]}

    @classmethod
    def from_dict(cls, d: dict) -> "Topology":
        return cls({n["id"]: Node(**n) for n in d["nodes"]},
                   {l["id"]: Link(**l) for l in d["links"]})


def generate_topology(seed: int = 42, n_agg: int = 4, hubs_per_agg: int = 4,
                      max_tails: int = 2, cells_per_site: int = 6) -> Topology:
    rng = random.Random(seed)
    nodes: dict[str, Node] = {}
    links: dict[str, Link] = {}

    def add_link(up: str, down: str, medium: str) -> None:
        lid = link_id(up, down)
        links[lid] = Link(lid, up, down, medium)

    for i in (1, 2):
        nodes[f"CORE-{i}"] = Node(f"CORE-{i}", "core", 0, "core")
    add_link("CORE-1", "CORE-2", "fibre")

    site_no = 0
    for a in range(1, n_agg + 1):
        region = f"Region {chr(64 + a)}"
        agg = f"AGG-{a:02d}"
        nodes[agg] = Node(agg, "agg", 1, region)
        add_link("CORE-1", agg, "fibre")
        add_link("CORE-2", agg, "fibre")
        for _ in range(hubs_per_agg):
            site_no += 1
            hub = f"RS-{site_no:03d}"
            nodes[hub] = Node(hub, "site", 2, region, "hub")
            add_link(agg, hub, "fibre")
            for _ in range(rng.randint(0, max_tails)):
                site_no += 1
                tail = f"RS-{site_no:03d}"
                nodes[tail] = Node(tail, "site", 3, region, "tail")
                add_link(hub, tail, "microwave")

    for n in nodes.values():
        if n.type == "site":
            n.cells = [f"{n.id}-C{k}" for k in range(1, cells_per_site + 1)]
    return Topology(nodes, links)
