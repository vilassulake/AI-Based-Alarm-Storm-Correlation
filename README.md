# StormBreaker: agentic root-cause analysis for telecom alarm storms

![StormBreaker console](docs/stormbreaker-console.png)

## The problem

When one piece of network equipment fails, everything that depends on it starts alarming too. A single aggregation switch losing power can produce 60+ alarms in a minute: unreachable sites, links down, dozens of cells out of service. The operator on shift has to work out which alarm is the *cause* and which are *symptoms*. The obvious rule ("the earliest alarm is the cause") is usually wrong, because unreachable devices are detected by slow polling and isolated devices can't report anything at all.

StormBreaker models the network as a graph and uses a multi-agent LangGraph workflow that walks the topology and the alarm timeline with tool calls. It names the root cause, backs it with evidence, and collapses the storm into a single incident.

```mermaid
flowchart LR
    S[Alarm storm] --> T[Triage agent<br/>candidate causes]
    T --> I[Investigator agent<br/>tool calls over the graph]
    I --> V{Verifier<br/>re-simulates the fault}
    V -- explains storm poorly --> I
    V -- accepted --> R[Reporter agent<br/>incident summary]
    I <--> N[(Neo4j topology)]
    I <--> A[(Alarm timeline)]
```

## Results

Results from 90 labelled simulated incidents (30 each of power loss, link failure and misconfiguration), averaging 19.8 alarms per storm. Reproduce them with `python -m stormbreaker.evaluate --n 90`.

| Method | Root-cause accuracy | Within 1 hop | Alarm reduction | Correlation precision |
|---|---|---|---|---|
| Rule-based correlation (baseline) | 36.7% | 58.9% | 61.2% | 70.4% |
| Graph analyst (LangGraph, no LLM) | 88.9% | 100.0% | 67.7% | 100.0% |
| LLM agents (LangGraph) | *run with `--llm`* | | | |

The baseline gets misconfigurations right only 13% of the time: a misconfigured switch stays reachable and often raises nothing itself, so time-based rules can't see it. The graph analyst's misses are power losses at leaf sites where no dying-gasp message arrived. Those are genuinely indistinguishable from a cut uplink, and in that case the report says so, lowers its confidence to 50%, and recommends checking site power before dispatching a crew.

## How it works

**Network model** (`topology.py`). The network is a simplified mobile backhaul: 2 core routers, 4 dual-homed aggregation switches, and 32 radio sites (hubs plus microwave tail sites) with 6 cells each. It is loaded into **Neo4j** as `(:NetworkElement)-[:LINK]->(:NetworkElement)` and `(:NetworkElement)-[:HOSTS]->(:Cell)`, and alarms are written as `(:Alarm)-[:RAISED_ON]->(...)` so storms can be explored in Neo4j Browser.

**Alarm-storm simulator** (`simulator.py`). It injects power losses, link failures or misconfigurations and propagates realistic alarms:
- Traps from nodes cut off from the network management system (NMS) are lost.
- Unreachability is detected by polling, which takes 30–180 s, so the failed node is often *not* the first alarm.
- Dying-gasp messages arrive only 60% of the time.
- Misconfigured nodes stay manageable, and only the data plane breaks.
- Cell outages are reported by the core network.
- Environmental noise such as fans, temperature and CPU alarms is mixed in.

Every scenario keeps its ground truth, which gives labelled incidents for free.

**Multi-agent workflow** (`agents.py`, LangGraph):
- **Triage** reads the storm summary and proposes candidate causes.
- **Investigator** runs a tool-calling loop with eight tools: alarm summary, timeline, alarms per node, node details, neighbours, upstream path, downstream dependents, and `test_hypothesis`, which simulates a candidate fault and compares its predicted alarms with the observed ones.
- **Verifier** independently re-simulates the chosen fault. If it explains the storm poorly (F1 < 0.6), the verifier sends it back to the investigator with the unexplained alarms, allowing one retry.
- **Reporter** writes the incident summary and collapses every alarm the root cause explains into one incident. Unrelated alarms stay open.

With `STORMBREAKER_LLM_PROVIDER=none`, each agent is replaced by a deterministic equivalent: a model-based **graph analyst** that tests every hypothesis. It serves as an offline mode and as a strong non-LLM reference point.

**Console** (React). It shows the network map with the storm replayed in timestamp order, the alarm feed, the agent's step-by-step investigation (including every tool call), and the incident report. You can reveal the injected fault to check the answer.

## Run it on Windows (PowerShell)

```powershell
cd C:\path\to\stormbreaker
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

python -m pytest -q                              # 8 tests
python -m stormbreaker.evaluate --n 90           # results table
uvicorn stormbreaker.api:app                     # open http://127.0.0.1:8000
```

The console is prebuilt in `frontend/dist`, so you don't need Node.js unless you change the UI. In that case, run `cd frontend; npm install; npm run build`.

### Turn on the LLM agents

The agents need an LLM. Pick one option, then restart the app:

```powershell
# Anthropic API (paid, pay-as-you-go)
$env:STORMBREAKER_LLM_PROVIDER = "anthropic"
$env:ANTHROPIC_API_KEY = "sk-ant-..."

# AWS Bedrock (uses your AWS credentials)
$env:STORMBREAKER_LLM_PROVIDER = "bedrock"

# Ollama: free, runs on your own computer (install from ollama.com, then: ollama pull llama3.1)
pip install langchain-ollama
$env:STORMBREAKER_LLM_PROVIDER = "ollama"
```

Then measure the agents against both baselines:

```powershell
python -m stormbreaker.evaluate --n 30 --llm anthropic
```

### With Neo4j (Docker Desktop)

```powershell
docker compose up --build
```

- **Console:** http://localhost:8000
- **Neo4j Browser:** http://localhost:7474 (username `neo4j`, password `stormbreaker123`). Try `MATCH (n)-[r]-(m) RETURN n, r, m LIMIT 200`.

## Deploy to Kubernetes

```powershell
docker build -t stormbreaker:0.1.0 .
Copy-Item deploy\k8s\secret.example.yaml deploy\k8s\secret.yaml   # fill in, never commit
kubectl apply -f deploy\k8s\namespace.yaml
kubectl apply -f deploy\k8s\secret.yaml -n stormbreaker
kubectl apply -k deploy\k8s
```

This deploys Neo4j as a StatefulSet with a persistent volume and the app as a 2-replica Deployment with health probes. Secrets are injected from a Kubernetes Secret.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/topology` | Nodes and links |
| `POST /api/scenarios` `{"fault_type": "power_loss"}` | Inject a fault and get the alarm storm (the ground truth stays hidden) |
| `POST /api/scenarios/{id}/analyze` `{"method": "agents"}` | Run the agents, or `"baseline"` for the rule-based method |
| `GET /api/scenarios/{id}/truth` | Reveal the injected fault |

Interactive docs are at `/docs`.

## Honest limitations

- **The data is simulated.** Real alarm streams have vendor-specific formats, duplicates and flapping, and their propagation doesn't follow a clean model. The simulator is designed to be hard for time-based rules, but it is still a simplification.
- **The graph analyst is an optimistic reference point.** It uses the same propagation model that generated the data, so its accuracy is an upper bound for a model-based approach. The LLM agents are the realistic system: their value is reasoning over incomplete knowledge and writing explanations an engineer can check. Compare all three with `evaluate`.
- **Some faults are ambiguous by nature.** Without a dying gasp, a leaf site losing power is indistinguishable from its uplink failing. StormBreaker reports the tie instead of guessing with false confidence.

## Project layout

```
stormbreaker/  topology, simulator, analysis (hypothesis testing), baseline,
               tools, agents (LangGraph), graph stores (Neo4j / in-memory), API, evaluation
frontend/      React console (Vite); prebuilt in frontend/dist
deploy/k8s/    Kubernetes manifests (kustomize)
tests/         simulator, agents (including a scripted LLM exercising the tool loop), API
```
