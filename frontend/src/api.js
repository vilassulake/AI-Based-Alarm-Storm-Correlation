async function request(path, options = {}) {
  const res = await fetch(`/api${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`);
  return body;
}

export const api = {
  config: () => request("/config"),
  topology: () => request("/topology"),
  inject: (fault_type) =>
    request("/scenarios", { method: "POST", body: JSON.stringify({ fault_type: fault_type || null }) }),
  analyze: (id, method) =>
    request(`/scenarios/${id}/analyze`, { method: "POST", body: JSON.stringify({ method }) }),
  truth: (id) => request(`/scenarios/${id}/truth`),
};

export const ALARM_LABEL = {
  NODE_UNREACHABLE: "Node unreachable",
  DYING_GASP: "Dying gasp",
  CELL_UNAVAILABLE: "Cell unavailable",
  LINK_DOWN: "Link down",
  S1_LINK_FAILURE: "S1 link failure",
  REDUNDANCY_LOST: "Redundancy lost",
  CONFIG_CHANGE: "Config change",
  HIGH_TEMPERATURE: "High temperature",
  FAN_FAILURE: "Fan failure",
  HIGH_CPU: "High CPU",
  POWER_SUPPLY_DEGRADED: "Power supply degraded",
  LICENSE_EXPIRY_WARNING: "Licence expiring",
};

export const FAULT_LABEL = {
  power_loss: "Power loss",
  link_failure: "Link failure",
  misconfiguration: "Misconfiguration",
};

export const SEVERITY_RANK = { critical: 4, major: 3, minor: 2, warning: 1 };
