import json

from langchain_core.messages import AIMessage

from stormbreaker.agents import RCAWorkflow
from stormbreaker.simulator import generate_scenario
from stormbreaker.store import InMemoryStore
from stormbreaker.topology import generate_topology

topo = generate_topology()
store = InMemoryStore(topo)


class ScriptedLLM:
    """Duck-typed chat model that replays a script (supports bind_tools + invoke)."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def bind_tools(self, tools):
        self.tool_names = [t.name for t in tools]
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        return self.script.pop(0)


def tool_call(name, args, i):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}])


def test_graph_analyst_workflow():
    sc = generate_scenario(topo, seed=3, fault_type="power_loss", target="AGG-02")
    r = RCAWorkflow(store).run(sc.public_alarms())
    assert r["root_cause"] == "AGG-02" and r["mode"] == "graph-analyst"
    assert 0 < r["alarm_reduction"] < 1
    assert [t["agent"] for t in r["trace"]] == ["triage", "investigator", "verifier", "reporter"]


def test_llm_agents_use_tools_and_verifier_retries():
    sc = generate_scenario(topo, seed=5, fault_type="power_loss", target="AGG-03")
    llm = ScriptedLLM([
        AIMessage(content=json.dumps({"observations": ["storm"], "candidates": [
            {"entity": "RS-001", "fault_type": "power_loss", "why": "guess"}]})),
        tool_call("get_downstream_dependents", {"node_id": "AGG-03"}, 1),
        AIMessage(content=json.dumps({"entity": "RS-001", "fault_type": "power_loss",
                                      "confidence": 0.4, "evidence": ["wrong on purpose"]})),
        # verifier rejects -> investigator runs again
        tool_call("test_hypothesis", {"entity": "AGG-03", "fault_type": "power_loss"}, 2),
        AIMessage(content='```json\n{"entity": "agg-03", "fault_type": "power_loss", '
                          '"confidence": 0.9, "evidence": ["CORE-1 and CORE-2 lost links to AGG-03"]}\n```'),
        AIMessage(content="AGG-03 lost power; 5 sites are down."),
    ])
    r = RCAWorkflow(store, llm).run(sc.public_alarms())
    agents = [t["agent"] for t in r["trace"]]
    assert r["root_cause"] == "AGG-03" and r["mode"] == "llm-agents"
    assert "test_hypothesis" in llm.tool_names
    assert any(t["kind"] == "rejected" for t in r["trace"])
    assert agents.count("investigator") >= 4       # 2 tool calls + 2 decisions
    assert r["summary"].startswith("AGG-03 lost power")
