"""FastAPI backend for the StormBreaker console."""
from __future__ import annotations

import logging
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .agents import RCAWorkflow
from .baseline import baseline_rca
from .config import get_settings
from .llm import make_llm
from .simulator import FAULT_TYPES, Scenario, eligible_targets, generate_scenario
from .store import build_store
from .topology import generate_topology

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("stormbreaker")
FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "dist"
MAX_SCENARIOS = 200


class ScenarioRequest(BaseModel):
    fault_type: Literal["power_loss", "link_failure", "misconfiguration"] | None = None
    target: str | None = None
    seed: int | None = None
    noise: int = Field(4, ge=0, le=30)


class AnalyzeRequest(BaseModel):
    method: Literal["agents", "baseline"] = "agents"


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    topo = generate_topology(s.topology_seed)
    store = build_store(s, topo)
    llm = make_llm(s.llm_provider, s.llm_model, aws_region=s.aws_region, ollama_url=s.ollama_url)
    app.state.topo = store.snapshot()
    app.state.store = store
    app.state.workflow = RCAWorkflow(store, llm, s.max_agent_steps)
    app.state.scenarios: OrderedDict[str, Scenario] = OrderedDict()
    log.info("StormBreaker %s: graph=%s, agents=%s (%s)", __version__, store.backend,
             app.state.workflow.mode, s.llm_provider)
    yield
    if hasattr(store, "close"):
        store.close()


app = FastAPI(title="StormBreaker", version=__version__, lifespan=lifespan)


def _scenario(sid: str) -> Scenario:
    sc = app.state.scenarios.get(sid)
    if not sc:
        raise HTTPException(404, "Scenario not found. Generate a new alarm storm.")
    return sc


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/config")
def config():
    s = get_settings()
    return {"graph_backend": app.state.store.backend, "agent_mode": app.state.workflow.mode,
            "llm_provider": s.llm_provider, "fault_types": list(FAULT_TYPES)}


@app.get("/api/topology")
def topology():
    return app.state.topo.to_dict()


@app.post("/api/scenarios")
def create_scenario(req: ScenarioRequest):
    topo = app.state.topo
    if req.target and req.fault_type and req.target not in eligible_targets(topo, req.fault_type):
        raise HTTPException(422, f"{req.target} can't have a {req.fault_type}.")
    sc = generate_scenario(topo, seed=req.seed, fault_type=req.fault_type, target=req.target, noise=req.noise)
    store = app.state.scenarios
    store[sc.id] = sc
    while len(store) > MAX_SCENARIOS:
        store.popitem(last=False)
    app.state.store.save_alarms(sc.id, sc.public_alarms())
    return {"id": sc.id, "seed": sc.seed, "alarms": sc.public_alarms()}


@app.get("/api/scenarios/{sid}/truth")
def truth(sid: str):
    return _scenario(sid).truth()


@app.post("/api/scenarios/{sid}/analyze")
def analyze(sid: str, req: AnalyzeRequest):
    sc = _scenario(sid)
    alarms = sc.public_alarms()
    if req.method == "baseline":
        r = baseline_rca(alarms)
        total = len(alarms)
        r.update(mode="rule-based", summary="Time-window correlation: the earliest critical or major "
                 "alarm is treated as the root cause.", trace=[],
                 alarm_reduction=round(1 - (1 + total - len(r["correlated_alarm_ids"])) / total, 3))
        return r
    try:
        return app.state.workflow.run(alarms)
    except Exception as e:  # noqa: BLE001
        log.exception("analysis failed")
        raise HTTPException(502, f"Analysis failed: {e}") from e


if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
