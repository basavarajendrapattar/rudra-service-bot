/* Platform & AI Management Views: Knowledge Base, AI Prompt & Telemetry Studio, Orgs/Policy Config, Security & Access */

import {
  api,
  arrayBufferToBase64,
  confirmDialog,
  esc,
  fmtDateTime,
  fmtMs,
  fmtPct,
  hasPerm,
  state,
  statusPill,
  toast,
} from "./api.js";

/* ================= KNOWLEDGE BASE ================= */
export async function loadKB(silent = false) {
  try {
    state.kb = await api(`/api/v1/kb/documents?q=${encodeURIComponent(state.kbSearch)}`);
    if (state.view === "kb") renderKB(state.kb);
  } catch (err) {
    if (!silent) toast(err.message, "error");
  }
}

function renderKB(kb) {
  const ws = document.getElementById("workspace-body");
  const canIngest = hasPerm("ingest");
  const canActivate = hasPerm("activate");
  const canRollback = hasPerm("rollback");

  const docsList = kb.documents || kb.source_files || [];
  ws.innerHTML = `<div class="view-section">
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Active Version</div><div class="kpi-value">${esc(kb.active_version_id || "None")}</div></div>
      <div class="kpi-card"><div class="kpi-label">Indexed Documents</div><div class="kpi-value">${docsList.length}</div><div class="kpi-meta">${(kb.versions || []).length} snapshot(s)</div></div>
      <div class="kpi-card"><div class="kpi-label">Quarantined</div><div class="kpi-value">${(kb.quarantined || []).length}</div></div>
      <div class="kpi-card"><div class="kpi-label">Pending Approval</div><div class="kpi-value">${esc(kb.pending_version_id || "None")}</div></div>
    </div>

    ${
      canIngest
        ? `<div class="card">
            <div class="card-header">
              <div><h3>Upload Knowledge Document</h3><span class="muted-xs">Auto-scanned for prompt injections &amp; PII</span></div>
              <div class="btn-row">
                <button id="kb-run-update" class="btn btn-primary btn-sm">Run Pipeline Update</button>
                ${kb.pending_version_id && canActivate ? `<button id="kb-activate-pending" class="btn btn-secondary btn-sm">Activate ${esc(kb.pending_version_id)}</button>` : ""}
              </div>
            </div>
            <div class="card-body">
              <label class="dropzone" for="kb-file-upload" style="display:block">
                <strong>Click to upload <code>.md</code>, <code>.txt</code>, <code>.json</code>, or <code>.csv</code></strong>
                <input id="kb-file-upload" type="file" accept=".md,.txt,.json,.csv" hidden />
              </label>
            </div>
          </div>`
        : ""
    }

    <div class="panel-grid-2">
      <div class="card">
        <div class="card-header">
          <h3>Documents</h3>
          <div class="filter-bar">
            <input id="kb-search-in" class="input-sm" type="search" placeholder="Filter docs..." value="${esc(state.kbSearch)}" />
            <button id="kb-search-go" class="btn btn-secondary btn-sm">Search</button>
          </div>
        </div>
        <div class="card-body table-wrap">
          <table class="data-table">
            <thead><tr><th>Doc ID</th><th>Size</th><th>Status</th><th>Action</th></tr></thead>
            <tbody>
              ${docsList.map((f) => `<tr>
                <td><strong>${esc(f.doc_id)}</strong></td>
                <td class="muted-xs">${f.size_bytes} B</td>
                <td>${statusPill(f.status)}</td>
                <td>${canActivate ? `<button class="btn btn-danger btn-sm kb-del-btn" data-doc="${esc(f.doc_id)}">Delete</button>` : "--"}</td>
              </tr>`).join("") || `<tr><td colspan="4" class="empty-state">No source documents yet.</td></tr>`}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-header"><h3>Version Snapshots</h3></div>
        <div class="card-body table-wrap">
          <table class="data-table">
            <thead><tr><th>Version</th><th>Docs</th><th>Status</th><th>Action</th></tr></thead>
            <tbody>
              ${(kb.versions || []).map((v) => `<tr>
                <td><code>${esc(v.version_id)}</code></td>
                <td>${v.doc_count}</td>
                <td>${statusPill(v.status)}</td>
                <td>${canRollback && v.status !== "active" ? `<button class="btn btn-secondary btn-sm kb-rb-btn" data-ver="${esc(v.version_id)}">Rollback Here</button>` : "--"}</td>
              </tr>`).join("") || `<tr><td colspan="4" class="empty-state">No versions yet.</td></tr>`}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>`;

  document.getElementById("kb-search-go")?.addEventListener("click", () => {
    state.kbSearch = document.getElementById("kb-search-in").value;
    loadKB();
  });
  document.getElementById("kb-file-upload")?.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      const content = await file.text();
      await api("/api/v1/kb/upload", { method: "POST", body: { filename: file.name, content } });
      toast(`Uploaded & synced ${file.name}`, "success");
      loadKB();
    } catch (err) {
      toast(err.message, "error");
    }
  });
  document.getElementById("kb-run-update")?.addEventListener("click", async () => {
    try {
      const res = await api("/api/v1/kb/update", { method: "POST", body: {} });
      toast(`Pipeline update: ${res.status}`, "info");
      loadKB();
    } catch (err) {
      toast(err.message, "error");
    }
  });
  document.getElementById("kb-activate-pending")?.addEventListener("click", async () => {
    try {
      await api("/api/v1/kb/activate", { method: "POST", body: { version_id: kb.pending_version_id } });
      toast(`Activated ${kb.pending_version_id}`, "success");
      loadKB();
    } catch (err) {
      toast(err.message, "error");
    }
  });
  document.querySelectorAll(".kb-del-btn").forEach((b) => {
    b.onclick = async () => {
      if (!(await confirmDialog("Delete KB Document", `Remove ${b.dataset.doc}?`))) return;
      try {
        await api(`/api/v1/kb/documents/${encodeURIComponent(b.dataset.doc)}`, { method: "DELETE" });
        toast(`Deleted ${b.dataset.doc}`, "success");
        loadKB();
      } catch (err) {
        toast(err.message, "error");
      }
    };
  });
  document.querySelectorAll(".kb-rb-btn").forEach((b) => {
    b.onclick = async () => {
      try {
        await api("/api/v1/kb/rollback", { method: "POST", body: { target_version_id: b.dataset.ver, reason: "Operator rollback" } });
        toast(`Rolled back to ${b.dataset.ver}`, "warning");
        loadKB();
      } catch (err) {
        toast(err.message, "error");
      }
    };
  });
}

/* ================= AI & PROMPT MANAGEMENT ================= */
export async function loadAIAdmin() {
  try {
    const [pr, tel, cfg] = await Promise.all([
      api("/api/v1/ai/prompts"),
      api("/api/v1/ai/telemetry"),
      api("/api/v1/config"),
    ]);
    state.aiPromptsData = pr;
    state.aiTelemetry = tel;
    state.configData = cfg;
    renderAIAdmin();
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderAIAdmin() {
  const ws = document.getElementById("workspace-body");
  const p = state.aiPromptsData?.active || {};
  const t = state.aiTelemetry || {};
  const g = state.configData?.gemini || {};

  ws.innerHTML = `<div class="view-section">
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">AI Turns Logged</div><div class="kpi-value">${t.turns_total || 0}</div><div class="kpi-meta">${t.rag_turns || 0} RAG turns</div></div>
      <div class="kpi-card"><div class="kpi-label">Token Usage (Est.)</div><div class="kpi-value">${(t.total_prompt_tokens || 0) + (t.total_completion_tokens || 0)}</div><div class="kpi-meta">${t.total_prompt_tokens || 0} in / ${t.total_completion_tokens || 0} out</div></div>
      <div class="kpi-card"><div class="kpi-label">Avg Latency &amp; Conf</div><div class="kpi-value">${fmtMs(t.avg_latency_ms)}</div><div class="kpi-meta">Conf: ${fmtPct(t.avg_confidence)}</div></div>
      <div class="kpi-card"><div class="kpi-label">CSAT &amp; Errors</div><div class="kpi-value">${t.avg_feedback_rating ?? "--"}/5</div><div class="kpi-meta">${t.error_count || 0} tool/AI errors</div></div>
    </div>

    <div class="panel-grid-2">
      <div class="card">
        <div class="card-header"><div><h3>System Prompt &amp; Retrieval Studio</h3><span class="pill pill-accent">v${p.version || 1}</span></div></div>
        <div class="card-body">
          <form id="ai-prompt-form" class="form-stack">
            <div class="field"><label>Prompt Name</label><input id="ap-name" type="text" value="${esc(p.name || "Default Support Prompt")}" required /></div>
            <div class="field"><label>System Prompt Instructions</label><textarea id="ap-sys" rows="4" required>${esc(p.system_prompt || "")}</textarea></div>
            <div class="form-grid-2">
              <div class="field"><label>Response Tone</label><select id="ap-tone">${["helpful_concise","empathetic_formal","technical_direct"].map((x) => `<option ${p.tone===x?"selected":""}>${x}</option>`).join("")}</select></div>
              <div class="field"><label>Top-K Chunks</label><input id="ap-topk" type="number" min="1" max="10" value="${p.top_k ?? 3}" /></div>
              <div class="field"><label>Temperature</label><input id="ap-temp" type="number" step="0.05" min="0" max="1" value="${p.temperature ?? 0.15}" /></div>
              <div class="field"><label>Min Confidence</label><input id="ap-conf" type="number" step="0.05" min="0.1" max="0.95" value="${p.min_confidence ?? 0.35}" /></div>
            </div>
            <div class="btn-row">
              <label style="font-size:13px"><input id="ap-sem" type="checkbox" ${p.use_semantic !== false ? "checked" : ""} /> Hybrid Semantic Scoring</label>
              <label style="font-size:13px"><input id="ap-tools" type="checkbox" ${p.allow_tool_calls !== false ? "checked" : ""} /> E-Commerce Tool Calling</label>
            </div>
            <button type="submit" class="btn btn-primary btn-sm">Publish New Prompt Version</button>
          </form>
        </div>
      </div>

      <div class="card">
        <div class="card-header"><div><h3>Model &amp; Provider Integration</h3><span class="pill ${g.enabled ? "pill-success" : "pill-neutral"}">${g.enabled ? "LLM Active" : "Deterministic Local Mode"}</span></div></div>
        <div class="card-body">
          <form id="ai-model-form" class="form-stack">
            <div class="field"><label>Provider</label><select id="am-prov"><option value="gemini" ${g.provider==="gemini"?"selected":""}>Google Gemini API</option><option value="openai" ${g.provider==="openai"?"selected":""}>OpenAI-Compatible</option></select></div>
            <div class="field"><label>Model Name</label><input id="am-model" type="text" value="${esc(g.model || "gemini-2.0-flash")}" /></div>
            <div class="field"><label>API Key ${g.key_hint ? `(active: <code>${esc(g.key_hint)}</code>)` : ""}</label><input id="am-key" type="password" placeholder="Leave blank to keep existing or use local fallback" /></div>
            <div class="btn-row">
              <button type="submit" class="btn btn-primary btn-sm">Save Model Config</button>
              <button type="button" id="am-clear" class="btn btn-secondary btn-sm">Disconnect Key</button>
            </div>
          </form>
          <div style="margin-top:14px">
            <h4>Tool Execution Breakdown</h4>
            <div class="kv-list">${Object.entries(t.tool_usage || {}).map(([k, v]) => `<div class="kv-row"><code>${esc(k)}</code><strong>${v}</strong></div>`).join("") || `<div class="muted-xs">No tool invocations logged yet.</div>`}</div>
          </div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-header"><h3>Recent AI Execution &amp; Feedback Telemetry</h3></div>
      <div class="card-body table-wrap">
        <table class="data-table">
          <thead><tr><th>Intent</th><th>Model</th><th>Tools</th><th>Tokens</th><th>Latency</th><th>Conf</th><th>Time</th></tr></thead>
          <tbody>
            ${(t.recent_events || []).map((ev) => `<tr>
              <td><strong>${esc(ev.intent)}</strong></td>
              <td class="muted-xs">${esc(ev.provider)}/${esc(ev.model)}</td>
              <td class="muted-xs">${(ev.tools_called || []).map((x) => `<code>${esc(x)}</code>`).join(" ") || "--"}</td>
              <td>${ev.prompt_tokens + ev.completion_tokens}</td>
              <td>${fmtMs(ev.latency_ms)}</td>
              <td>${fmtPct(ev.confidence)}</td>
              <td class="muted-xs">${fmtDateTime(ev.created_at)}</td>
            </tr>`).join("") || `<tr><td colspan="7" class="empty-state">No telemetry events yet.</td></tr>`}
          </tbody>
        </table>
      </div>
    </div>
  </div>`;

  document.getElementById("ai-prompt-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const saved = await api("/api/v1/ai/prompts", {
        method: "POST",
        body: {
          name: document.getElementById("ap-name").value,
          system_prompt: document.getElementById("ap-sys").value,
          tone: document.getElementById("ap-tone").value,
          top_k: Number(document.getElementById("ap-topk").value),
          temperature: Number(document.getElementById("ap-temp").value),
          min_confidence: Number(document.getElementById("ap-conf").value),
          use_semantic: document.getElementById("ap-sem").checked,
          allow_tool_calls: document.getElementById("ap-tools").checked,
        },
      });
      toast(`Prompt v${saved.version} published & activated!`, "success");
      loadAIAdmin();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("ai-model-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const key = document.getElementById("am-key").value.trim();
      await api("/api/v1/config", {
        method: "PATCH",
        body: {
          gemini: {
            provider: document.getElementById("am-prov").value,
            model: document.getElementById("am-model").value.trim(),
            ...(key ? { api_key: key } : {}),
          },
        },
      });
      toast("Model configuration updated.", "success");
      loadAIAdmin();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("am-clear")?.addEventListener("click", async () => {
    try {
      await api("/api/v1/config", { method: "PATCH", body: { gemini: { clear_key: true } } });
      toast("API key cleared; local hybrid mode active.", "info");
      loadAIAdmin();
    } catch (err) {
      toast(err.message, "error");
    }
  });
}

/* ================= ORGANIZATIONS & POLICY CONFIG ================= */
export async function loadConfig() {
  try {
    const [cfg, orgs] = await Promise.all([api("/api/v1/config"), api("/api/v1/orgs")]);
    state.configData = cfg;
    state.orgsList = Array.isArray(orgs) ? orgs : [];
    renderConfig(cfg);
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderConfig(cfg) {
  const ws = document.getElementById("workspace-body");
  const pc = cfg.pipeline_config || {};
  const sla = cfg.sla_policy || {};
  const curOrg = state.orgsList.find((o) => o.org_id === state.auth?.org_id) || state.orgsList[0] || { settings: {} };

  ws.innerHTML = `<div class="view-section">
    <div class="panel-grid-2">
      <div class="card">
        <div class="card-header"><div><h3>Active Organization Rules</h3><span class="pill pill-accent">${esc(curOrg.org_id || "org-store")}</span></div></div>
        <div class="card-body">
          <form id="org-settings-form" class="form-stack">
            <div class="form-grid-2">
              <div class="field"><label>Organization Name</label><input id="os-name" type="text" value="${esc(curOrg.name || "")}" /></div>
              <div class="field"><label>Currency</label><input id="os-cur" type="text" value="${esc(curOrg.settings?.currency || "USD")}" /></div>
              <div class="field"><label>Return Window (days)</label><input id="os-ret" type="number" min="0" value="${curOrg.settings?.return_window_days ?? 30}" /></div>
              <div class="field"><label>Auto-Refund Max ($)</label><input id="os-maxref" type="number" step="5" value="${curOrg.settings?.auto_refund_max_amount ?? 150}" /></div>
            </div>
            <label style="font-size:13px"><input id="os-cancel" type="checkbox" ${curOrg.settings?.allow_self_service_cancellation !== false ? "checked" : ""} /> Allow customer self-service cancellation before shipping</label>
            <button type="submit" class="btn btn-primary btn-sm">Save Organization Policy</button>
          </form>
        </div>
      </div>

      <div class="card">
        <div class="card-header"><h3>Onboard New Tenant Organization</h3></div>
        <div class="card-body">
          <form id="onboard-org-form" class="form-stack">
            <div class="form-grid-2">
              <div class="field"><label>Business Name</label><input id="no-name" type="text" required placeholder="e.g. Zenith Apparel Co" /></div>
              <div class="field"><label>Industry</label><select id="no-ind"><option value="ecommerce">E-Commerce</option><option value="edtech">EdTech</option><option value="saas">SaaS</option></select></div>
            </div>
            <button type="submit" class="btn btn-secondary btn-sm">Onboard Tenant Workspace</button>
          </form>
          <div style="margin-top:12px" class="kv-list">
            ${state.orgsList.map((o) => `<div class="kv-row"><span><strong>${esc(o.name)}</strong> (<code>${esc(o.org_id)}</code>)</span>${statusPill(o.industry)}</div>`).join("")}
          </div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-header"><h3>Global Pipeline &amp; SLA Configuration</h3></div>
      <div class="card-body">
        <form id="global-cfg-form" class="form-stack">
          <div class="form-grid-2">
            <div class="field"><label>Min RAG Confidence</label><input id="gc-conf" type="number" step="0.05" value="${pc.confidence_escalation_threshold ?? 0.35}" /></div>
            <div class="field"><label>Maint Window UTC (Start - End)</label><div style="display:grid;grid-template-columns:1fr 1fr;gap:6px"><input id="gc-ms" type="text" value="${esc(pc.maintenance_window_start_utc || "01:00")}" /><input id="gc-me" type="text" value="${esc(pc.maintenance_window_end_utc || "04:00")}" /></div></div>
            <div class="field"><label>SLA P1 Minutes</label><input id="gc-p1" type="number" value="${sla.allowed_minutes_by_priority?.P1 ?? 60}" /></div>
            <div class="field"><label>Session Timeout (mins)</label><input id="gc-sess" type="number" value="${pc.session_inactivity_timeout_minutes ?? 30}" /></div>
          </div>
          <button type="submit" class="btn btn-primary btn-sm">Update Pipeline &amp; SLA Rules</button>
        </form>
      </div>
    </div>
  </div>`;

  document.getElementById("org-settings-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await api(`/api/v1/orgs/${encodeURIComponent(curOrg.org_id)}`, {
        method: "PATCH",
        body: {
          name: document.getElementById("os-name").value.trim(),
          settings: {
            currency: document.getElementById("os-cur").value.trim(),
            return_window_days: Number(document.getElementById("os-ret").value),
            auto_refund_max_amount: Number(document.getElementById("os-maxref").value),
            allow_self_service_cancellation: document.getElementById("os-cancel").checked,
          },
        },
      });
      toast("Organization business rules saved.", "success");
      loadConfig();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("onboard-org-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const created = await api("/api/v1/orgs", {
        method: "POST",
        body: {
          name: document.getElementById("no-name").value.trim(),
          industry: document.getElementById("no-ind").value,
        },
      });
      toast(`Onboarded ${created.name} (${created.org_id})!`, "success");
      loadConfig();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("global-cfg-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const curPrio = { ...(sla.allowed_minutes_by_priority || { P1: 60, P2: 240, P3: 480, P4: 1440 }) };
      curPrio.P1 = Number(document.getElementById("gc-p1").value);
      await api("/api/v1/config", {
        method: "PATCH",
        body: {
          pipeline_config: {
            confidence_escalation_threshold: Number(document.getElementById("gc-conf").value),
            maintenance_window_start_utc: document.getElementById("gc-ms").value.trim(),
            maintenance_window_end_utc: document.getElementById("gc-me").value.trim(),
            session_inactivity_timeout_minutes: Number(document.getElementById("gc-sess").value),
          },
          sla_policy: { ...sla, allowed_minutes_by_priority: curPrio },
        },
      });
      toast("Pipeline & SLA rules updated.", "success");
      loadConfig();
    } catch (err) {
      toast(err.message, "error");
    }
  });
}

/* ================= SECURITY & ACCESS ================= */
export async function loadSettings() {
  try {
    const [agents, health] = await Promise.all([api("/api/v1/agents"), api("/api/v1/health")]);
    let users = [];
    let audit = [];
    if (hasPerm("configure")) users = await api("/api/v1/users").catch(() => []);
    if (hasPerm("view_audit")) audit = await api("/api/v1/audit?limit=40").catch(() => []);
    state.settingsData = { agents, health, users, audit };
    renderSettings();
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderSettings() {
  const ws = document.getElementById("workspace-body");
  const d = state.settingsData;
  ws.innerHTML = `<div class="view-section">
    <div class="panel-grid-2">
      <div class="card">
        <div class="card-header"><h3>Support Agents</h3></div>
        <div class="card-body">
          <div class="kv-list">
            ${(d.agents || []).map((a) => `<div class="kv-row"><span><strong>${esc(a.name)}</strong> (${esc(a.team)}) · ${esc((a.skills || []).join(", "))}</span><span class="pill ${a.available ? "pill-success" : "pill-neutral"}">${a.active_tickets}/${a.max_capacity}</span></div>`).join("") || `<div class="muted-xs">No agents registered yet.</div>`}
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-header"><h3>System Health &amp; Security</h3>${statusPill(d.health?.healthy ? "active" : "escalated")}</div>
        <div class="card-body">
          <div class="kv-list">
            <div class="kv-row"><span>Active KB Snapshot</span><strong>${esc(d.health?.active_version_id || "None")}</strong></div>
            <div class="kv-row"><span>Tenant Users Registered</span><strong>${(d.users || []).length}</strong></div>
            <div class="kv-row"><span>Error Rate</span><strong>${fmtPct(d.health?.error_rate ?? 0)}</strong></div>
          </div>
          ${
            hasPerm("configure")
              ? `<form id="add-user-form" class="form-stack" style="margin-top:12px">
                  <div class="form-grid-2">
                    <input id="au-uid" type="text" placeholder="user_id" required />
                    <select id="au-role"><option value="operator">operator</option><option value="editor">editor</option><option value="viewer">viewer</option><option value="chatbot_user">chatbot_user</option><option value="admin">admin</option></select>
                  </div>
                  <div style="display:flex;gap:8px">
                    <input id="au-tok" type="password" placeholder="Access secret token" required style="flex:1" />
                    <button type="submit" class="btn btn-primary btn-sm">Register Principal</button>
                  </div>
                </form>`
              : ""
          }
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-header"><h3>Immutable Audit Log</h3></div>
      <div class="card-body table-wrap">
        <table class="data-table">
          <thead><tr><th>Event</th><th>Actor</th><th>Outcome</th><th>Details</th><th>Time</th></tr></thead>
          <tbody>
            ${(d.audit || []).slice().reverse().map((a) => `<tr>
              <td><strong>${esc(a.event_type)}</strong></td>
              <td>${esc(a.actor)}</td>
              <td>${statusPill(a.outcome)}</td>
              <td class="muted-xs">${esc(JSON.stringify(a.details || {}))}</td>
              <td class="muted-xs">${fmtDateTime(a.timestamp)}</td>
            </tr>`).join("") || `<tr><td colspan="5" class="empty-state">No audit records.</td></tr>`}
          </tbody>
        </table>
      </div>
    </div>
  </div>`;

  document.getElementById("add-user-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await api("/api/v1/users", {
        method: "POST",
        body: {
          user_id: document.getElementById("au-uid").value.trim(),
          role: document.getElementById("au-role").value,
          token: document.getElementById("au-tok").value,
        },
      });
      toast("Principal registered in tenant RBAC store.", "success");
      loadSettings();
    } catch (err) {
      toast(err.message, "error");
    }
  });
}
