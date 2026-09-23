"""Graph stores: Neo4j for real deployments, in-memory for tests and quick demos.

Both expose the queries the agents' tools need. Neo4j answers neighbour and path queries with
Cypher; whole-graph what-if simulation runs on a snapshot of the topology.
"""
from __future__ import annotations

import logging
import time
from typing import Protocol

from .topology import Link, Node, Topology

log = logging.getLogger(__name__)


class GraphStore(Protocol):
    backend: str
    def snapshot(self) -> Topology: ...
    def neighbours(self, node: str) -> list[dict]: ...
    def upstream_path(self, node: str) -> list[str]: ...
    def save_alarms(self, scenario_id: str, alarms: list[dict]) -> None: ...


class InMemoryStore:
    backend = "in-memory"

    def __init__(self, topo: Topology):
        self.topo = topo

    def snapshot(self) -> Topology:
        return self.topo

    def neighbours(self, node: str) -> list[dict]:
        out = []
        for m, lid in self.topo.neighbours(node):
            other = self.topo.nodes[m]
            out.append({"id": m, "type": other.type, "layer": other.layer, "link": lid,
                        "medium": self.topo.links[lid].medium})
        return out

    def upstream_path(self, node: str) -> list[str]:
        return self.topo.upstream_path(node)

    def save_alarms(self, scenario_id: str, alarms: list[dict]) -> None:
        return None


class Neo4jStore:
    backend = "neo4j"

    def __init__(self, uri: str, user: str, password: str, retries: int = 30):
        from neo4j import GraphDatabase
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        for attempt in range(retries):
            try:
                self.driver.verify_connectivity()
                break
            except Exception as e:  # noqa: BLE001 - Neo4j may still be starting
                if attempt == retries - 1:
                    raise
                log.info("waiting for Neo4j (%s)", e)
                time.sleep(2)
        self._snapshot: Topology | None = None

    def _run(self, query: str, **params) -> list[dict]:
        with self.driver.session() as s:
            return [r.data() for r in s.run(query, **params)]

    def load_topology(self, topo: Topology) -> None:
        self._run("MATCH (n) WHERE n:NetworkElement OR n:Cell OR n:Alarm DETACH DELETE n")
        self._run("CREATE CONSTRAINT ne_id IF NOT EXISTS FOR (n:NetworkElement) REQUIRE n.id IS UNIQUE")
        self._run("""UNWIND $nodes AS n
                     CREATE (:NetworkElement {id: n.id, type: n.type, layer: n.layer,
                                              region: n.region, role: n.role})""",
                  nodes=[{k: v for k, v in n.__dict__.items() if k != "cells"} for n in topo.nodes.values()])
        self._run("""UNWIND $cells AS c
                     MATCH (s:NetworkElement {id: c.site})
                     CREATE (s)-[:HOSTS]->(:Cell {id: c.id})""",
                  cells=[{"id": c, "site": s} for c, s in topo.cell_site.items()])
        self._run("""UNWIND $links AS l
                     MATCH (a:NetworkElement {id: l.up}), (b:NetworkElement {id: l.down})
                     CREATE (a)-[:LINK {id: l.id, medium: l.medium}]->(b)""",
                  links=[l.__dict__ for l in topo.links.values()])
        self._snapshot = None

    def snapshot(self) -> Topology:
        if self._snapshot is None:
            nodes = {r["id"]: Node(r["id"], r["type"], r["layer"], r["region"], r["role"] or "",
                                   sorted(r["cells"]))
                     for r in self._run("""MATCH (n:NetworkElement)
                                           OPTIONAL MATCH (n)-[:HOSTS]->(c:Cell)
                                           RETURN n.id AS id, n.type AS type, n.layer AS layer,
                                                  n.region AS region, n.role AS role,
                                                  collect(c.id) AS cells""")}
            links = {r["id"]: Link(r["id"], r["up"], r["down"], r["medium"])
                     for r in self._run("""MATCH (a)-[l:LINK]->(b)
                                           RETURN l.id AS id, a.id AS up, b.id AS down,
                                                  l.medium AS medium""")}
            self._snapshot = Topology(nodes, links)
        return self._snapshot

    def neighbours(self, node: str) -> list[dict]:
        return self._run("""MATCH (n:NetworkElement {id: $id})-[l:LINK]-(m:NetworkElement)
                            RETURN m.id AS id, m.type AS type, m.layer AS layer,
                                   l.id AS link, l.medium AS medium ORDER BY m.id""", id=node)

    def upstream_path(self, node: str) -> list[str]:
        topo = self.snapshot()
        if node in topo.cell_site:
            return [node] + self.upstream_path(topo.cell_site[node])
        if node in topo.nodes and topo.nodes[node].type == "core":
            return [node]
        rows = self._run("""MATCH (n:NetworkElement {id: $id}), (c:NetworkElement {type: 'core'})
                            MATCH p = shortestPath((n)-[:LINK*..12]-(c))
                            RETURN [x IN nodes(p) | x.id] AS path
                            ORDER BY length(p), c.id LIMIT 1""", id=node)
        return rows[0]["path"] if rows else []

    def save_alarms(self, scenario_id: str, alarms: list[dict]) -> None:
        """Write alarms into the graph so storms can be explored in Neo4j Browser."""
        self._run("""UNWIND $alarms AS a
                     MATCH (n) WHERE (n:NetworkElement OR n:Cell) AND n.id = a.node
                     CREATE (:Alarm {id: a.id, scenario: $sid, type: a.type, severity: a.severity,
                                     t: a.t, time: a.time, remote: a.remote})-[:RAISED_ON]->(n)""",
                  alarms=alarms, sid=scenario_id)

    def close(self) -> None:
        self.driver.close()


def build_store(settings, topo: Topology) -> GraphStore:
    if settings.neo4j_uri:
        store = Neo4jStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
        store.load_topology(topo)
        log.info("topology loaded into Neo4j at %s", settings.neo4j_uri)
        return store
    return InMemoryStore(topo)
