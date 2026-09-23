from stormbreaker.analysis import rank, score
from stormbreaker.baseline import baseline_rca
from stormbreaker.simulator import NOISE_TYPES, generate_scenario, signature
from stormbreaker.topology import generate_topology, link_id

topo = generate_topology()


def test_topology_shape():
    assert len(topo.cores) == 2
    aggs = [n for n in topo.nodes.values() if n.type == "agg"]
    assert all(len(topo.adj[a.id]) >= 2 for a in aggs)          # dual-homed
    assert topo.dependents("CORE-1") == []                       # redundancy: no single point of failure


def test_isolated_node_traps_are_lost():
    hub = next(n.id for n in topo.nodes.values() if n.role == "hub" and topo.dependents(n.id))
    agg = topo.upstream_path(hub)[1]
    sig = signature(topo, "link_failure", link_id(agg, hub))
    assert (agg, "LINK_DOWN", hub) in sig                        # reachable side reports
    assert (hub, "LINK_DOWN", agg) not in sig                    # isolated side can't
    assert (hub, "NODE_UNREACHABLE", "") in sig


def test_misconfiguration_keeps_management_plane():
    sig = signature(topo, "misconfiguration", "AGG-01")
    assert not any(t == "NODE_UNREACHABLE" for _, t, _ in sig)
    assert any(t == "S1_LINK_FAILURE" for _, t, _ in sig)


def test_scenario_labels_and_noise():
    sc = generate_scenario(topo, seed=1, fault_type="power_loss", target="AGG-02", noise=5)
    noise = [a for a in sc.alarms if a.type in NOISE_TYPES]
    assert noise and all(not a.caused_by_fault for a in noise)
    assert "caused_by_fault" not in sc.public_alarms()[0]
    assert score(topo, sc.public_alarms(), "power_loss", "AGG-02").f1 == 1.0


def test_analyst_beats_baseline():
    ok_rank = ok_base = 0
    for s in range(60):
        sc = generate_scenario(topo, seed=s)
        alarms = sc.public_alarms()
        ok_rank += rank(topo, alarms, 1)[0].entity == sc.root
        ok_base += baseline_rca(alarms)["root_cause"] == sc.root
    assert ok_rank / 60 > 0.75 and ok_rank > ok_base
