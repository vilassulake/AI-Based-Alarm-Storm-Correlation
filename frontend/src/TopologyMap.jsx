import { useMemo } from "react";
import { SEVERITY_RANK } from "./api.js";

const COL = 46;
const ROW = { 0: 40, 1: 130, 2: 225, 3: 310 };
const PAD = 30;

function layout(topo) {
  const nodes = Object.fromEntries(topo.nodes.map((n) => [n.id, { ...n }]));
  const children = {};
  for (const l of topo.links) (children[l.up] ||= []).push(l.down);
  const aggs = topo.nodes.filter((n) => n.type === "agg").map((n) => n.id).sort();
  let slot = 0;
  for (const agg of aggs) {
    const hubs = (children[agg] || []).filter((id) => nodes[id].role === "hub").sort();
    for (const hub of hubs) {
      const tails = (children[hub] || []).sort();
      if (tails.length) {
        tails.forEach((t) => (nodes[t].x = PAD + COL * slot++));
        nodes[hub].x = (nodes[tails[0]].x + nodes[tails[tails.length - 1]].x) / 2;
      } else {
        nodes[hub].x = PAD + COL * slot++;
      }
    }
    const xs = hubs.map((h) => nodes[h].x);
    nodes[agg].x = (Math.min(...xs) + Math.max(...xs)) / 2;
    slot += 0.6; // breathing room between regions
  }
  const width = PAD * 2 + COL * (slot - 1.6);
  const cores = topo.nodes.filter((n) => n.type === "core").map((n) => n.id).sort();
  cores.forEach((c, i) => (nodes[c].x = width * (i + 1) / (cores.length + 1)));
  for (const n of Object.values(nodes)) n.y = ROW[n.layer];
  return { nodes, width: Math.max(width, 320), height: 350 };
}

function worstSeverity(alarms) {
  let best = null;
  for (const a of alarms) if (!best || SEVERITY_RANK[a.severity] > SEVERITY_RANK[best]) best = a.severity;
  return best;
}

export default function TopologyMap({ topo, alarms, finding, truth, onSelect, selected }) {
  const { nodes, width, height } = useMemo(() => layout(topo), [topo]);

  const byNode = useMemo(() => {
    const m = {};
    for (const a of alarms) (m[a.node] ||= []).push(a);
    return m;
  }, [alarms]);

  const downLinks = useMemo(() => {
    const s = new Set();
    for (const a of alarms) if (a.type === "LINK_DOWN" && a.remote) s.add([a.node, a.remote].sort().join("--"));
    return s;
  }, [alarms]);

  const isRoot = (id, root) => root && (root === id || root === `LINK:${id}`);

  return (
    <svg className="map" viewBox={`0 0 ${width} ${height}`} role="img"
         aria-label="Network topology with alarm states">
      {topo.links.map((l) => {
        const a = nodes[l.up], b = nodes[l.down];
        const key = [l.up, l.down].sort().join("--");
        const cls = ["link", l.medium, downLinks.has(key) && "down",
          isRoot(key, finding) && "found", isRoot(key, truth) && "truth"].filter(Boolean).join(" ");
        return <line key={l.id} className={cls} x1={a.x} y1={a.y} x2={b.x} y2={b.y} />;
      })}
      {Object.values(nodes).map((n) => {
        const own = byNode[n.id] || [];
        const cellAlarms = n.cells.filter((c) => byNode[c]);
        const sev = worstSeverity([...own, ...cellAlarms.flatMap((c) => byNode[c])]);
        const r = n.type === "core" ? 13 : n.type === "agg" ? 10 : 7;
        const cls = ["node", n.type, sev && `sev-${sev}`, finding === n.id && "found",
          truth === n.id && "truth", selected === n.id && "selected"].filter(Boolean).join(" ");
        return (
          <g key={n.id} className={cls} transform={`translate(${n.x},${n.y})`}
             onClick={() => onSelect(n.id)} tabIndex={0} role="button"
             onKeyDown={(e) => e.key === "Enter" && onSelect(n.id)}
             aria-label={`${n.id}${own.length ? `, ${own.length} alarms` : ""}`}>
            {finding === n.id && <circle className="ring" r={r + 7} />}
            {truth === n.id && <circle className="truth-ring" r={r + 12} />}
            {n.type === "site"
              ? <rect x={-r} y={-r} width={r * 2} height={r * 2} rx={2} />
              : <circle r={r} />}
            {n.type === "site" && (
              <g className="cells" transform={`translate(${-n.cells.length * 2.5},${r + 4})`}>
                {n.cells.map((c, i) => (
                  <rect key={c} x={i * 5} width={4} height={6} className={byNode[c] ? "cell off" : "cell"} />
                ))}
              </g>
            )}
            <text className="label" y={n.type === "site" ? r + 22 : -r - 7}>
              {n.id.replace("RS-", "")}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
