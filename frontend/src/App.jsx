import { useEffect, useMemo, useRef, useState } from "react";
import TopologyMap from "./TopologyMap.jsx";
import { ALARM_LABEL, FAULT_LABEL, api } from "./api.js";

const REPLAY_MS = 2600;
const prefersReducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function fmtT(t) {
  const s = Math.round(t);
  const sign = s < 0 ? "−" : "+";
  const a = Math.abs(s);
  return a >= 60 ? `${sign}${Math.floor(a / 60)}m ${String(a % 60).padStart(2, "0")}s` : `${sign}${a}s`;
}

const entityLabel = (e) => (e ? e.replace("LINK:", "Link ").replace("--", " – ") : "none");

export default function App() {
  const [topo, setTopo] = useState(null);
  const [config, setConfig] = useState(null);
  const [fault, setFault] = useState("");
  const [method, setMethod] = useState("agents");
  const [scenario, setScenario] = useState(null);
  const [shown, setShown] = useState(0);
  const [result, setResult] = useState(null);
  const [truth, setTruth] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [selected, setSelected] = useState(null);
  const timer = useRef(null);

  useEffect(() => {
    Promise.all([api.topology(), api.config()])
      .then(([t, c]) => { setTopo(t); setConfig(c); })
      .catch(() => setError("Can't reach the StormBreaker API. Start it with: uvicorn stormbreaker.api:app"));
  }, []);

  const alarms = scenario?.alarms ?? [];
  const visible = useMemo(() => alarms.slice(0, shown), [alarms, shown]);
  const correlated = useMemo(() => new Set(result?.correlated_alarm_ids ?? []), [result]);

  function replay(list) {
    cancelAnimationFrame(timer.current);
    if (prefersReducedMotion()) return setShown(list.length);
    const start = performance.now();
    const tick = (now) => {
      const k = Math.min(1, (now - start) / REPLAY_MS);
      setShown(Math.ceil(k * list.length));
      if (k < 1) timer.current = requestAnimationFrame(tick);
    };
    timer.current = requestAnimationFrame(tick);
  }

  async function inject() {
    setBusy("inject"); setError(""); setResult(null); setTruth(null); setSelected(null);
    try {
      const sc = await api.inject(fault);
      setScenario(sc); setShown(0); replay(sc.alarms);
    } catch (e) { setError(e.message); } finally { setBusy(""); }
  }

  async function analyze() {
    setBusy("analyze"); setError(""); setShown(alarms.length);
    try { setResult(await api.analyze(scenario.id, method)); }
    catch (e) { setError(e.message); } finally { setBusy(""); }
  }

  async function reveal() {
    try { setTruth(await api.truth(scenario.id)); } catch (e) { setError(e.message); }
  }

  const feed = selected ? alarms.filter((a) => a.node === selected || a.node.startsWith(`${selected}-C`)) : visible;
  const correct = truth && result && truth.root === result.root_cause;

  return (
    <div className="app">
      <header className="bar">
        <div className="brand">
          <h1>StormBreaker</h1>
          <p>Root-cause analysis for telecom alarm storms</p>
        </div>
        <div className="controls">
          <label className="field">
            <span>Fault to inject</span>
            <select value={fault} onChange={(e) => setFault(e.target.value)}>
              <option value="">Random</option>
              {Object.entries(FAULT_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
            </select>
          </label>
          <button className="primary" onClick={inject} disabled={!topo || busy}>
            {busy === "inject" ? "Injecting…" : "Inject fault"}
          </button>
          <div className="segmented" role="radiogroup" aria-label="Analysis method">
            {[["agents", "Agents"], ["baseline", "Rule baseline"]].map(([k, v]) => (
              <button key={k} role="radio" aria-checked={method === k}
                      className={method === k ? "on" : ""} onClick={() => setMethod(k)}>{v}</button>
            ))}
          </div>
          <button className="find" onClick={analyze} disabled={!scenario || busy}>
            {busy === "analyze" ? "Investigating…" : "Find root cause"}
          </button>
        </div>
      </header>

      {error && <div className="error" role="alert">{error}</div>}

      <main className="grid">
        <section className="panel map-panel">
          <div className="panel-head">
            <h2>Network</h2>
            <span className="meta">
              {config ? `${config.graph_backend} graph, ${config.agent_mode === "llm-agents" ? `${config.llm_provider} agents` : "offline graph analyst"}` : ""}
            </span>
          </div>
          {topo ? (
            <div className="map-scroll">
              <TopologyMap topo={topo} alarms={visible} finding={result?.root_cause}
                           truth={truth?.root} selected={selected}
                           onSelect={(id) => setSelected(selected === id ? null : id)} />
            </div>
          ) : <p className="empty">Loading topology…</p>}
          <ul className="legend">
            <li><i className="sw crit" />Critical</li><li><i className="sw maj" />Major</li>
            <li><i className="sw min" />Minor or warning</li><li><i className="sw found" />Root cause found</li>
            <li><i className="sw truth" />Injected fault</li>
          </ul>
        </section>

        <section className="panel feed-panel">
          <div className="panel-head">
            <h2>{selected ? `Alarms on ${selected}` : "Alarm feed"}</h2>
            <span className="meta">
              {selected ? <button className="textlink" onClick={() => setSelected(null)}>Show all</button>
                : scenario ? `${visible.length} of ${alarms.length}` : ""}
            </span>
          </div>
          {!scenario && <p className="empty">Inject a fault to start an alarm storm.</p>}
          <ol className="feed">
            {feed.map((a) => (
              <li key={a.id} className={`sev-${a.severity} ${result ? (correlated.has(a.id) ? "in" : "out") : ""}`}>
                <span className="t">{fmtT(a.t)}</span>
                <span className="what">{ALARM_LABEL[a.type] ?? a.type}{a.remote && <em> towards {a.remote}</em>}</span>
                <button className="node-id textlink" onClick={() => setSelected(a.node.replace(/-C\d+$/, ""))}>{a.node}</button>
              </li>
            ))}
          </ol>
        </section>

        <section className="panel report-panel">
          <div className="panel-head"><h2>Incident</h2>
            {result && scenario && !truth && <button className="textlink" onClick={reveal}>Show injected fault</button>}
          </div>
          {!result && <p className="empty">{scenario ? "Run “Find root cause” to investigate this storm." : "No incident yet."}</p>}
          {result && (
            <div className="report">
              <p className="root">{entityLabel(result.root_cause)}</p>
              <p className="kind">
                {FAULT_LABEL[result.fault_type] ?? result.fault_type}
                {typeof result.confidence === "number" && `, ${Math.round(result.confidence * 100)}% confidence`}
              </p>
              {result.ambiguous_with?.length > 0 && (
                <p className="ambiguous">
                  Equally consistent with {result.ambiguous_with.map((a) => a.replace("_", " ").replace("LINK:", "link ")).join(", ")}.
                  {result.next_check && <> Next: {result.next_check}</>}
                </p>
              )}
              {truth && (
                <p className={`verdict ${correct ? "ok" : "miss"}`}>
                  {correct ? "Matches the injected fault" : `Injected fault was ${FAULT_LABEL[truth.fault_type].toLowerCase()} at ${entityLabel(truth.root)}`}
                </p>
              )}
              <p className="reduction">
                <strong>{result.correlated_alarm_ids.length}</strong> of {alarms.length} alarms collapsed into one incident
                <span> ({Math.round(result.alarm_reduction * 100)}% fewer items to handle)</span>
              </p>
              <p className="summary">{result.summary}</p>
              {result.evidence?.length > 0 && (
                <>
                  <h3>Evidence</h3>
                  <ul className="evidence">{result.evidence.map((e, i) => <li key={i}>{e}</li>)}</ul>
                </>
              )}
              {result.alternatives?.length > 0 && (
                <>
                  <h3>Also considered</h3>
                  <ul className="alts">{result.alternatives.map((e) => <li key={e}>{e.replace("_", " ")}</li>)}</ul>
                </>
              )}
            </div>
          )}
        </section>

        <section className="panel trace-panel">
          <div className="panel-head"><h2>Investigation</h2>
            {result?.latency_s !== undefined && <span className="meta">{result.latency_s}s{result.tokens ? `, ${result.tokens} tokens` : ""}</span>}
          </div>
          {!result?.trace?.length && <p className="empty">{result ? "The rule baseline has no reasoning steps." : "Agent steps appear here."}</p>}
          <ol className="trace">
            {result?.trace?.map((s, i) => (
              <li key={i} className={`step ${s.kind}`}>
                <span className="who">{s.agent}</span>
                {s.tool ? (
                  <details>
                    <summary><code>{s.tool}</code>({Object.values(s.args || {}).join(", ")})</summary>
                    <pre>{s.content}</pre>
                  </details>
                ) : <p>{s.content}</p>}
              </li>
            ))}
          </ol>
        </section>
      </main>
    </div>
  );
}
