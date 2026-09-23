from fastapi.testclient import TestClient

from stormbreaker.api import app


def test_end_to_end():
    with TestClient(app) as c:
        assert c.get("/api/health").json()["status"] == "ok"
        topo = c.get("/api/topology").json()
        assert len(topo["nodes"]) > 20
        sc = c.post("/api/scenarios", json={"fault_type": "link_failure", "seed": 11}).json()
        assert sc["alarms"]
        agent = c.post(f"/api/scenarios/{sc['id']}/analyze", json={"method": "agents"}).json()
        base = c.post(f"/api/scenarios/{sc['id']}/analyze", json={"method": "baseline"}).json()
        truth = c.get(f"/api/scenarios/{sc['id']}/truth").json()
        assert agent["root_cause"] and base["root_cause"]
        assert truth["fault_type"] == "link_failure"
        assert c.post("/api/scenarios", json={"fault_type": "misconfiguration", "target": "CORE-1"}).status_code == 422
