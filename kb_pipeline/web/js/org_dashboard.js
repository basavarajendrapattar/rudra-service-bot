/* Organization Operations Console: Overview, Live Conversations (+Takeover/Notes/Assign), Customers 360, Tickets & SLAs, History & Analytics */

import {
  api,
  arrayBufferToBase64,
  confirmDialog,
  esc,
  fmtDateTime,
  fmtMs,
  fmtPct,
  fmtTime,
  formatPrettyReplyHtml,
  hasPerm,
  openDetailModal,
  renderActivityChart,
  renderPeakHoursChart,
  sentimentPill,
  state,
  statusPill,
  toast,
  upsertConversationInList,
} from "./api.js";

/* ================= OVERVIEW ================= */
export async function loadOverview(silent = false) {
  try {
    state.overview = await api("/api/v1/overview");
    if (Array.isArray(state.overview.recent_conversations)) {
      for (const c of state.overview.recent_conversations) {
        upsertConversationInList(c);
      }
      window.__rudraUpdateChrome?.();
    }
    if (state.view === "overview") renderOverview(state.overview);
  } catch (err) {
    if (!silent) toast(err.message, "error");
  }
}

function renderOverview(d) {
  const k = d.kpis;
  const ai = d.ai_performance;
  const dist = d.status_distribution;
  const totalDist = Math.max(1, dist.active + dist.resolved + dist.escalated);
  const ws = document.getElementById("workspace-body");

  ws.innerHTML = `<div class="view-section">
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Total Conversations</div><div class="kpi-value">${k.total_conversations}</div><div class="kpi-meta">${dist.active} active · ${dist.escalated} escalated</div></div>
      <div class="kpi-card"><div class="kpi-label">AI Resolution Rate</div><div class="kpi-value">${fmtPct(k.ai_resolution_rate)}</div><div class="kpi-meta">${k.resolved_conversations} resolved</div></div>
      <div class="kpi-card"><div class="kpi-label">Avg Response Time</div><div class="kpi-value">${fmtMs(k.avg_response_time_ms)}</div><div class="kpi-meta">P95: ${fmtMs(k.p95_response_time_ms)}</div></div>
      <div class="kpi-card"><div class="kpi-label">CSAT &amp; Escalation</div><div class="kpi-value">${k.csat_score !== null ? `${k.csat_score}/5` : "--"}</div><div class="kpi-meta">Escalation: ${fmtPct(ai.escalation_rate)} · ${k.csat_count} ratings</div></div>
    </div>

    <div class="panel-grid-2">
      <div class="card">
        <div class="card-header"><div><h3>Conversation Volume</h3><span class="muted-xs">Live timestamps across customer sessions</span></div></div>
        <div class="card-body">${renderActivityChart(d.activity_series, "bucket")}</div>
      </div>
      <div class="card">
        <div class="card-header"><h3>Status &amp; Guardrail Health</h3><span class="pill pill-neutral">${esc(ai.active_kb_version || "No KB")}</span></div>
        <div class="card-body">
          <div class="dist-stack">
            <div class="dist-seg" style="width:${(dist.active / totalDist) * 100}%;background:#2563eb"></div>
            <div class="dist-seg" style="width:${(dist.resolved / totalDist) * 100}%;background:#12b76a"></div>
            <div class="dist-seg" style="width:${(dist.escalated / totalDist) * 100}%;background:#f79009"></div>
          </div>
          <div class="dist-legend">
            <span><i class="legend-dot" style="background:#2563eb"></i>Active (${dist.active})</span>
            <span><i class="legend-dot" style="background:#12b76a"></i>Resolved (${dist.resolved})</span>
            <span><i class="legend-dot" style="background:#f79009"></i>Escalated (${dist.escalated})</span>
          </div>
          <div style="margin-top:16px" class="kv-list">
            <div class="kv-row"><span>Queries processed</span><strong>${ai.queries_total}</strong></div>
            <div class="kv-row"><span>Avg AI confidence</span><strong>${fmtPct(ai.avg_confidence)}</strong></div>
            <div class="kv-row"><span>Prompt injections blocked</span><strong>${ai.prompt_injection_blocked}</strong></div>
            <div class="kv-row"><span>PII redactions performed</span><strong>${ai.pii_redactions}</strong></div>
          </div>
        </div>
      </div>
    </div>

    <div class="panel-grid-equal">
      <div class="card">
        <div class="card-header"><h3>Recent Conversations</h3><button class="btn btn-secondary btn-sm" id="ov-open-live">Open Desk</button></div>
        <div class="card-body table-wrap">
          <table class="data-table">
            <thead><tr><th>Conversation</th><th>Customer</th><th>Sentiment</th><th>Status</th><th>Updated</th></tr></thead>
            <tbody>
              ${(d.recent_conversations || []).map((c) => `<tr class="clickable-row" data-open-conv="${esc(c.conversation_id)}">
                <td><code>${esc(c.conversation_id)}</code></td>
                <td>${esc(c.customer_id)}</td>
                <td>${sentimentPill(c.sentiment)}</td>
                <td>${statusPill(c.status)}</td>
                <td class="muted-xs">${fmtTime(c.updated_at)}</td>
              </tr>`).join("") || `<tr><td colspan="5" class="muted-xs">No conversations yet.</td></tr>`}
            </tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <div class="card-header"><h3>Audit &amp; Security Feed</h3></div>
        <div class="card-body table-wrap">
          <table class="data-table">
            <thead><tr><th>Event</th><th>Actor</th><th>Outcome</th><th>Time</th></tr></thead>
            <tbody>
              ${(d.recent_activity || []).slice(0, 6).map((a) => `<tr>
                <td><strong>${esc(a.event_type)}</strong></td>
                <td class="muted-xs">${esc(a.actor)}</td>
                <td>${statusPill(a.outcome)}</td>
                <td class="muted-xs">${fmtTime(a.timestamp)}</td>
              </tr>`).join("") || `<tr><td colspan="4" class="muted-xs">No audit events recorded yet.</td></tr>`}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>`;

  document.getElementById("ov-open-live")?.addEventListener("click", () => {
    window.__rudraSetView?.("live");
  });
  document.querySelectorAll("[data-open-conv]").forEach((row) => {
    row.onclick = () => {
      state.selectedConvId = row.dataset.openConv;
      window.__rudraSetView?.("live");
    };
  });
}

/* ================= LIVE CONVERSATIONS (WITH TAKEOVER, ASSIGN & INTERNAL NOTES) ================= */
export async function loadLiveConversations() {
  try {
    const [res, ag] = await Promise.all([
      api("/api/v1/conversations?page=1&page_size=50"),
      api("/api/v1/agents").catch(() => []),
    ]);
    state.conversations = res.items || [];
    state.agentsList = Array.isArray(ag) ? ag : [];
    window.__rudraUpdateChrome?.();
    if (!state.selectedConvId && state.conversations.length) {
      state.selectedConvId = state.conversations[0].conversation_id;
    }
    if (state.selectedConvId) {
      state.selectedConvDetail = await api(`/api/v1/conversations/${encodeURIComponent(state.selectedConvId)}`);
    } else {
      state.selectedConvDetail = null;
    }
    renderLiveConversations();
  } catch (err) {
    toast(err.message, "error");
  }
}

export async function fetchSelectedConversation(cid) {
  try {
    state.selectedConvDetail = await api(`/api/v1/conversations/${encodeURIComponent(cid)}`);
    if (state.view === "live" && state.selectedConvId === cid) renderLiveConversations();
  } catch {}
}

export function renderTimelineOnly() {
  const el = document.getElementById("chat-timeline");
  if (el && state.selectedConvDetail) {
    el.innerHTML = renderTimelineHtml(state.selectedConvDetail);
    el.scrollTop = el.scrollHeight;
  }
}

function getFilteredLiveConvs() {
  return state.conversations.filter((c) => {
    if (state.liveFilter !== "all" && c.status !== state.liveFilter) return false;
    if (state.liveSearch) {
      const hay = `${c.conversation_id} ${c.customer_id} ${c.last_message_preview}`.toLowerCase();
      if (!hay.includes(state.liveSearch.toLowerCase())) return false;
    }
    return true;
  });
}

function renderTimelineHtml(detail) {
  const cid = detail.conversation_id;
  const turns = (detail.turns || []).map((t) => {
    const sender = t.sender || "ai";
    const cls = sender === "customer" ? "msg-customer" : sender === "agent" ? "msg-agent" : "msg-ai";
    const bodyHtml = sender === "customer" ? esc(t.text) : formatPrettyReplyHtml(t.text);
    return `<div class="msg-row ${cls}">
      <div class="msg-meta"><strong>${esc(sender.toUpperCase())}</strong><span>${fmtTime(t.timestamp)}</span>${t.sentiment ? sentimentPill(t.sentiment) : ""}</div>
      <div class="msg-bubble">${bodyHtml}</div>
    </div>`;
  });
  const stream = state.streamingByConv[cid];
  if (stream?.text) {
    turns.push(`<div class="msg-row msg-ai"><div class="msg-meta"><strong>AI STREAMING</strong></div><div class="msg-bubble">${esc(stream.text)}<span class="stream-caret"></span></div></div>`);
  }
  return turns.join("") || `<div class="empty-state">No turns yet.</div>`;
}

function renderLiveConversations() {
  const ws = document.getElementById("workspace-body");
  const list = getFilteredLiveConvs();
  const detail = state.selectedConvDetail;
  const canAct = hasPerm("activate");

  const listHtml = list.length
    ? list.map((c) => `<div class="conv-item ${c.conversation_id === state.selectedConvId ? "active" : ""}" data-conv-id="${esc(c.conversation_id)}">
        <div class="conv-item-top">
          <strong>${esc(c.customer_id)}</strong>
          ${statusPill(c.status)}
        </div>
        <div class="conv-item-preview">${esc(c.last_message_preview || "Empty thread")}</div>
        <div class="conv-item-foot">
          ${sentimentPill(c.sentiment)}
          <span>${c.ai_paused ? "Human Lock" : esc(c.assigned_agent_id || "AI Auto")} · ${fmtTime(c.updated_at)}</span>
        </div>
      </div>`).join("")
    : `<div class="empty-state">No conversations match filter.</div>`;

  const agentOptions = [
    `<option value="">Unassigned</option>`,
    `<option value="${esc(state.auth?.user_id || "operator")}">${esc(state.auth?.user_id || "operator")} (You)</option>`,
    ...state.agentsList.map((a) => `<option value="${esc(a.agent_id)}">${esc(a.name)} (${esc(a.team)})</option>`),
  ].join("");

  const notesHtml = (detail?.internal_notes || []).length
    ? detail.internal_notes
        .map(
          (n) => `<div class="internal-note-card">
            <div style="display:flex;justify-content:space-between;font-weight:600"><span>${esc(n.author)} (${esc(n.role)})</span><span>${fmtTime(n.timestamp)}</span></div>
            <div style="margin-top:3px">${esc(n.text)}</div>
          </div>`
        )
        .join("")
    : `<div class="muted-xs">No internal team notes yet. Notes are hidden from customers.</div>`;

  const threadHtml = detail
    ? `<div class="chat-header">
        <div>
          <strong>${esc(detail.conversation_id)}</strong> · Customer <strong>${esc(detail.customer_id)}</strong>
          ${statusPill(detail.status)}
          ${detail.ai_paused ? `<span class="pill pill-warning">AI Paused (Agent Takeover)</span>` : ""}
        </div>
        <div class="btn-row">
          ${
            canAct
              ? detail.ai_paused
                ? `<button id="live-resume-ai-btn" class="btn btn-secondary btn-sm">Resume AI</button>`
                : `<button id="live-takeover-btn" class="btn btn-primary btn-sm">Take Over from AI</button>`
              : ""
          }
          ${canAct && !detail.escalated ? `<button id="live-escalate-btn" class="btn btn-secondary btn-sm">Escalate + Ticket</button>` : ""}
          ${canAct && !detail.resolved ? `<button id="live-resolve-btn" class="btn btn-secondary btn-sm">Resolve</button>` : ""}
        </div>
      </div>
      <div class="chat-timeline" id="chat-timeline">${renderTimelineHtml(detail)}</div>
      <div class="composer-box">
        <form id="live-reply-form" style="display:flex;gap:8px">
          <input id="live-reply-input" type="text" placeholder="Type agent reply to customer (pauses need manual send)..." style="flex:1" />
          <button type="submit" class="btn btn-primary btn-sm">Send Agent Reply</button>
        </form>
      </div>`
    : `<div class="empty-state">Select a conversation to inspect history, notes &amp; handoff.</div>`;

  const inspectorHtml = detail
    ? `<div class="inspector-scroll">
        <div class="inspector-section">
          <h4>Assignment &amp; Status</h4>
          <div class="form-stack">
            <div class="field">
              <label>Assigned Agent</label>
              <div style="display:flex;gap:6px">
                <select id="insp-assign-select">${agentOptions}</select>
                ${canAct ? `<button id="insp-assign-btn" class="btn btn-secondary btn-sm" type="button">Assign</button>` : ""}
              </div>
            </div>
            ${
              canAct
                ? `<div class="field">
                    <label>Lifecycle Status</label>
                    <select id="insp-status-select">
                      <option value="active" ${detail.status === "active" ? "selected" : ""}>active</option>
                      <option value="escalated" ${detail.status === "escalated" ? "selected" : ""}>escalated</option>
                      <option value="pending_customer">pending_customer</option>
                      <option value="resolved" ${detail.status === "resolved" ? "selected" : ""}>resolved</option>
                    </select>
                  </div>`
                : ""
            }
          </div>
        </div>
        <div class="inspector-section">
          <h4>Internal Notes (Team Only)</h4>
          ${notesHtml}
          ${
            canAct
              ? `<form id="insp-note-form" class="form-stack" style="margin-top:8px">
                  <input id="insp-note-input" type="text" placeholder="Add private team note..." />
                  <button class="btn btn-secondary btn-sm" type="submit">Add Internal Note</button>
                </form>`
              : ""
          }
        </div>
        <div class="inspector-section">
          <h4>Context &amp; Sources</h4>
          <div class="kv-list">
            <div class="kv-row"><span>Intent</span><strong>${esc(detail.intent || "faq")}</strong></div>
            <div class="kv-row"><span>Sentiment</span>${sentimentPill(detail.sentiment)}</div>
            <div class="kv-row"><span>Language</span><strong>${esc(detail.language || "en")}</strong></div>
            ${detail.linked_ticket ? `<div class="kv-row"><span>Ticket</span><code>${esc(detail.linked_ticket.ticket_id)}</code></div>` : ""}
          </div>
          <div style="margin-top:8px">${(detail.kb_sources || []).map((s) => `<span class="pill pill-neutral">${esc(s.doc_id)}</span>`).join(" ")}</div>
        </div>
      </div>`
    : `<div class="empty-state">No selection</div>`;

  ws.innerHTML = `<div class="live-layout">
    <div class="live-left">
      <div class="live-left-header">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <strong>Queue (${list.length})</strong>
          <button id="live-sim-chat-btn" class="btn btn-secondary btn-sm">+ Test Customer Chat</button>
        </div>
        <input id="live-search" type="search" placeholder="Search customer or text..." value="${esc(state.liveSearch)}" />
        <div class="filter-bar">
          ${["all", "active", "escalated", "resolved"].map((f) => `<button type="button" class="filter-pill ${state.liveFilter === f ? "active" : ""}" data-lfilter="${f}">${f}</button>`).join("")}
        </div>
      </div>
      <div class="conv-list">${listHtml}</div>
    </div>
    <div class="live-center">${threadHtml}</div>
    <div class="live-right">${inspectorHtml}</div>
  </div>`;

  bindLiveEvents();
}

function bindLiveEvents() {
  document.getElementById("live-search")?.addEventListener("input", (e) => {
    state.liveSearch = e.target.value;
    renderLiveConversations();
  });
  document.querySelectorAll("[data-lfilter]").forEach((b) => {
    b.onclick = () => {
      state.liveFilter = b.dataset.lfilter;
      renderLiveConversations();
    };
  });
  document.querySelectorAll("[data-conv-id]").forEach((item) => {
    item.onclick = async () => {
      state.selectedConvId = item.dataset.convId;
      await fetchSelectedConversation(state.selectedConvId);
    };
  });
  const sel = document.getElementById("insp-assign-select");
  if (sel && state.selectedConvDetail?.assigned_agent_id) {
    sel.value = state.selectedConvDetail.assigned_agent_id;
  }

  document.getElementById("live-takeover-btn")?.addEventListener("click", async () => {
    try {
      state.selectedConvDetail = await api(`/api/v1/conversations/${encodeURIComponent(state.selectedConvId)}/takeover`, {
        method: "POST",
        body: { reason: "Operator manual takeover" },
      });
      upsertConversationInList(state.selectedConvDetail);
      toast("Conversation taken over — AI replies paused.", "success");
      renderLiveConversations();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("live-resume-ai-btn")?.addEventListener("click", async () => {
    try {
      state.selectedConvDetail = await api(`/api/v1/conversations/${encodeURIComponent(state.selectedConvId)}/resume-ai`, { method: "POST", body: {} });
      upsertConversationInList(state.selectedConvDetail);
      toast("AI assistant resumed.", "info");
      renderLiveConversations();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("insp-assign-btn")?.addEventListener("click", async () => {
    const aid = document.getElementById("insp-assign-select")?.value || "";
    try {
      state.selectedConvDetail = await api(`/api/v1/conversations/${encodeURIComponent(state.selectedConvId)}/assign`, {
        method: "POST",
        body: { agent_id: aid },
      });
      toast(`Assigned to ${aid || "Unassigned"}`, "success");
      renderLiveConversations();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("insp-status-select")?.addEventListener("change", async (e) => {
    try {
      state.selectedConvDetail = await api(`/api/v1/conversations/${encodeURIComponent(state.selectedConvId)}/status`, {
        method: "POST",
        body: { status: e.target.value },
      });
      upsertConversationInList(state.selectedConvDetail);
      toast(`Status updated to ${e.target.value}`, "success");
      renderLiveConversations();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("insp-note-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const note = document.getElementById("insp-note-input")?.value.trim();
    if (!note) return;
    try {
      state.selectedConvDetail = await api(`/api/v1/conversations/${encodeURIComponent(state.selectedConvId)}/notes`, {
        method: "POST",
        body: { note },
      });
      toast("Internal note saved (PII auto-masked)", "success");
      renderLiveConversations();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("live-reply-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = document.getElementById("live-reply-input")?.value.trim();
    if (!msg) return;
    try {
      state.selectedConvDetail = await api(`/api/v1/conversations/${encodeURIComponent(state.selectedConvId)}/agent-reply`, {
        method: "POST",
        body: { message: msg },
      });
      upsertConversationInList(state.selectedConvDetail);
      renderLiveConversations();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("live-escalate-btn")?.addEventListener("click", async () => {
    try {
      state.selectedConvDetail = await api(`/api/v1/conversations/${encodeURIComponent(state.selectedConvId)}/escalate`, {
        method: "POST",
        body: { reason: "Escalated from Operations Desk", create_ticket: true },
      });
      upsertConversationInList(state.selectedConvDetail);
      toast("Escalated and support ticket created.", "warning");
      renderLiveConversations();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("live-resolve-btn")?.addEventListener("click", async () => {
    try {
      state.selectedConvDetail = await api(`/api/v1/conversations/${encodeURIComponent(state.selectedConvId)}/resolve`, { method: "POST", body: {} });
      upsertConversationInList(state.selectedConvDetail);
      toast("Conversation resolved.", "success");
      renderLiveConversations();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("live-sim-chat-btn")?.addEventListener("click", () => {
    openDetailModal("Simulate Customer Conversation", "Test end-to-end AI + Ops intake", `
      <form id="sim-chat-form" class="form-stack">
        <div class="field"><label>Customer ID</label><input id="sim-cust" type="text" value="customer" required /></div>
        <div class="field"><label>Message</label><textarea id="sim-msg" rows="3" required>Where is my order ORD-5001?</textarea></div>
        <button class="btn btn-primary" type="submit">Send as Customer</button>
      </form>
    `);
    document.getElementById("sim-chat-form")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      try {
        const res = await api("/api/v1/conversations", {
          method: "POST",
          body: { customer_id: document.getElementById("sim-cust").value, message: document.getElementById("sim-msg").value },
        });
        document.getElementById("detail-modal").classList.add("hidden");
        state.selectedConvId = res.conversation.conversation_id;
        await loadLiveConversations();
      } catch (err) {
        toast(err.message, "error");
      }
    });
  });
}

/* ================= CUSTOMERS & ORDERS DIRECTORY ================= */
export async function loadCustomers() {
  try {
    const res = await api(`/api/v1/customers?q=${encodeURIComponent(state.customerSearch)}`);
    state.customersList = res.items || [];
    renderCustomers();
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderCustomers() {
  const ws = document.getElementById("workspace-body");
  ws.innerHTML = `<div class="view-section">
    <div class="card">
      <div class="card-header">
        <div><h3>Customer Directory &amp; Order Insights</h3><span class="muted-xs">Tenant-isolated profiles (${state.auth?.role === "viewer" ? "PII masked for viewer" : "Authorized desk access"})</span></div>
        <div class="filter-bar">
          <input id="cust-dir-search" class="input-sm" type="search" placeholder="Filter by name, ID, email..." value="${esc(state.customerSearch)}" />
          <button id="cust-dir-go" class="btn btn-secondary btn-sm">Search</button>
        </div>
      </div>
      <div class="card-body table-wrap">
        <table class="data-table">
          <thead><tr><th>Customer ID</th><th>Name</th><th>Tier</th><th>Email</th><th>Orders</th><th>Lifetime Spend</th><th>Tickets</th><th>Action</th></tr></thead>
          <tbody>
            ${state.customersList.map((c) => `<tr>
              <td><code>${esc(c.customer_id)}</code></td>
              <td><strong>${esc(c.name)}</strong></td>
              <td><span class="pill pill-accent">${esc(c.tier)}</span></td>
              <td class="muted-xs">${esc(c.email)}</td>
              <td>${c.order_count}</td>
              <td>$${Number(c.total_spend || 0).toFixed(2)}</td>
              <td>${c.ticket_count}</td>
              <td><button class="btn btn-secondary btn-sm cust-360-btn" data-cid="${esc(c.customer_id)}">Inspect 360</button></td>
            </tr>`).join("") || `<tr><td colspan="8" class="empty-state">No customer records found.</td></tr>`}
          </tbody>
        </table>
      </div>
    </div>
  </div>`;

  document.getElementById("cust-dir-go")?.addEventListener("click", () => {
    state.customerSearch = document.getElementById("cust-dir-search").value;
    loadCustomers();
  });

  document.querySelectorAll(".cust-360-btn").forEach((btn) => {
    btn.onclick = async () => {
      try {
        const d = await api(`/api/v1/customers/${encodeURIComponent(btn.dataset.cid)}`);
        const p = d.profile;
        openDetailModal(`Customer 360: ${p.name}`, `${p.customer_id} · ${p.tier} · ${p.email}`, `
          <div class="form-stack">
            <h4>Orders (${d.orders.length})</h4>
            ${d.orders.map((o) => `<div class="tool-card"><div class="tool-card-head"><span>${esc(o.order_id)}</span>${statusPill(o.status)}</div><div class="muted-xs">${esc(o.currency)} ${Number(o.total_amount).toFixed(2)} · Placed ${fmtDateTime(o.placed_at)}</div></div>`).join("") || `<div class="muted-xs">No orders.</div>`}
            <h4>Returns &amp; Refunds (${d.returns.length})</h4>
            ${d.returns.map((r) => `<div class="tool-card"><div class="tool-card-head"><span>${esc(r.return_id)} (${esc(r.order_id)})</span>${statusPill(r.status)}</div><div class="muted-xs">${esc(r.policy_notes)}</div></div>`).join("") || `<div class="muted-xs">No return requests.</div>`}
            <h4>Conversations (${d.conversations.length}) · Tickets (${d.ticket_ids.length})</h4>
            <div class="muted-xs">${d.ticket_ids.map((id) => `<code>${esc(id)}</code>`).join(", ") || "None"}</div>
          </div>
        `);
      } catch (err) {
        toast(err.message, "error");
      }
    };
  });
}

/* ================= TICKETS & SLAS ================= */
export async function loadTickets() {
  try {
    const [tks, ags] = await Promise.all([
      api("/api/v1/tickets"),
      api("/api/v1/agents").catch(() => []),
    ]);
    state.ticketsList = Array.isArray(tks) ? tks : [];
    state.agentsList = Array.isArray(ags) ? ags : [];
    renderTickets();
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderTickets() {
  const ws = document.getElementById("workspace-body");
  const canEdit = hasPerm("manage_tickets") || hasPerm("activate");
  const filtered = state.ticketsList.filter((t) => {
    if (state.ticketFilter === "breached") return t.sla_breached;
    if (state.ticketFilter === "warning") return t.sla_warning_triggered && !t.sla_breached;
    if (state.ticketFilter !== "all") return t.status === state.ticketFilter;
    return true;
  });

  ws.innerHTML = `<div class="view-section">
    <div class="card">
      <div class="card-header">
        <div><h3>Support Tickets &amp; SLA Compliance</h3><span class="muted-xs">Weekends &amp; holidays excluded automatically · 75% SLA warnings</span></div>
        <div class="btn-row">
          <button id="tkt-create-btn" class="btn btn-secondary btn-sm">+ Create Ticket</button>
          ${canEdit ? `<button id="tkt-eval-sla-btn" class="btn btn-primary btn-sm">Evaluate SLAs</button>` : ""}
        </div>
      </div>
      <div class="card-body">
        <div class="filter-bar" style="margin-bottom:12px">
          ${["all", "open", "assigned", "escalated", "breached", "resolved"].map((f) => `<button class="filter-pill ${state.ticketFilter === f ? "active" : ""}" data-tfilter="${f}">${f}</button>`).join("")}
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Ticket</th><th>Customer</th><th>Category &amp; Issue</th><th>Priority</th><th>Status</th><th>Assignee</th><th>SLA Usage</th><th>Actions</th></tr></thead>
            <tbody>
              ${filtered.map((t) => {
                const pct = t.sla_allowed_minutes ? Math.round((t.sla_elapsed_minutes / t.sla_allowed_minutes) * 100) : 0;
                const slaCls = t.sla_breached ? "pill-danger" : t.sla_warning_triggered ? "pill-warning" : "pill-success";
                return `<tr>
                  <td><code>${esc(t.ticket_id)}</code></td>
                  <td>${esc(t.customer_id)}</td>
                  <td><div style="font-weight:600">${esc(t.issue_category || "general")}</div><div class="muted-xs">${esc((t.issue_summary_masked || t.issue_summary || "").slice(0, 80))}</div></td>
                  <td>${statusPill(t.priority)}</td>
                  <td>${statusPill(t.status)}</td>
                  <td>${esc(t.assigned_agent_id || "Unassigned")}</td>
                  <td><span class="pill ${slaCls}">${pct}% (${Math.round(t.sla_elapsed_minutes)}/${t.sla_allowed_minutes}m)</span></td>
                  <td>
                    <button class="btn btn-secondary btn-sm tkt-view-btn" data-tid="${esc(t.ticket_id)}">Inspect</button>
                    ${canEdit && t.status !== "resolved" ? `<button class="btn btn-primary btn-sm tkt-resolve-btn" data-tid="${esc(t.ticket_id)}">Resolve</button>` : ""}
                  </td>
                </tr>`;
              }).join("") || `<tr><td colspan="8" class="empty-state">No tickets match filter.</td></tr>`}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>`;

  document.querySelectorAll("[data-tfilter]").forEach((b) => {
    b.onclick = () => {
      state.ticketFilter = b.dataset.tfilter;
      renderTickets();
    };
  });

  document.getElementById("tkt-eval-sla-btn")?.addEventListener("click", async () => {
    try {
      await api("/api/v1/tickets/evaluate-slas", { method: "POST", body: {} });
      toast("SLAs evaluated across active tickets.", "success");
      loadTickets();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("tkt-create-btn")?.addEventListener("click", () => {
    openDetailModal("Create Structured Ticket", "Auto-calculates priority & routes by skill", `
      <form id="new-tkt-modal-form" class="form-stack">
        <div class="field"><label>Customer ID</label><input id="nt-cid" type="text" value="customer" required /></div>
        <div class="field"><label>Contact Email</label><input id="nt-email" type="email" value="maya.lin@example.com" required /></div>
        <div class="field"><label>Order ID (optional)</label><input id="nt-oid" type="text" placeholder="ORD-5001" /></div>
        <div class="field"><label>Issue Summary</label><textarea id="nt-issue" rows="3" required placeholder="Describe the issue..."></textarea></div>
        <button type="submit" class="btn btn-primary">Create Ticket</button>
      </form>
    `);
    document.getElementById("new-tkt-modal-form")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        await api("/api/v1/tickets", {
          method: "POST",
          body: {
            customer_id: document.getElementById("nt-cid").value.trim(),
            contact_email: document.getElementById("nt-email").value.trim(),
            order_id: document.getElementById("nt-oid").value.trim(),
            issue: document.getElementById("nt-issue").value.trim(),
          },
        });
        document.getElementById("detail-modal").classList.add("hidden");
        toast("Ticket created & routed.", "success");
        loadTickets();
      } catch (err) {
        toast(err.message, "error");
      }
    });
  });

  document.querySelectorAll(".tkt-resolve-btn").forEach((b) => {
    b.onclick = async () => {
      try {
        await api(`/api/v1/tickets/${encodeURIComponent(b.dataset.tid)}`, {
          method: "PATCH",
          body: { status: "resolved" },
        });
        toast(`Ticket ${b.dataset.tid} resolved.`, "success");
        loadTickets();
      } catch (err) {
        toast(err.message, "error");
      }
    };
  });

  document.querySelectorAll(".tkt-view-btn").forEach((b) => {
    b.onclick = () => {
      const t = state.ticketsList.find((x) => x.ticket_id === b.dataset.tid);
      if (!t) return;
      openDetailModal(`Ticket ${t.ticket_id}`, `${t.priority} · ${t.status} · ${t.customer_id}`, `
        <div class="form-stack">
          <div class="card"><div class="card-body"><pre style="white-space:pre-wrap;font-size:12px">${esc(t.handoff_summary_masked || t.issue_summary)}</pre></div></div>
          ${
            canEdit
              ? `<form id="edit-tkt-form" class="form-grid-2">
                  <div class="field"><label>Priority</label><select id="et-prio">${["P1","P2","P3","P4"].map((p) => `<option ${t.priority===p?"selected":""}>${p}</option>`).join("")}</select></div>
                  <div class="field"><label>Status</label><select id="et-stat">${["open","assigned","escalated","resolved"].map((s) => `<option ${t.status===s?"selected":""}>${s}</option>`).join("")}</select></div>
                  <div class="field"><label>Assignee</label><input id="et-agent" type="text" value="${esc(t.assigned_agent_id || "")}" /></div>
                  <div class="field"><label>Category</label><input id="et-cat" type="text" value="${esc(t.issue_category || "general")}" /></div>
                  <button type="submit" class="btn btn-primary btn-sm">Update Ticket</button>
                </form>`
              : ""
          }
        </div>
      `);
      document.getElementById("edit-tkt-form")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        try {
          await api(`/api/v1/tickets/${encodeURIComponent(t.ticket_id)}`, {
            method: "PATCH",
            body: {
              priority: document.getElementById("et-prio").value,
              status: document.getElementById("et-stat").value,
              assigned_agent_id: document.getElementById("et-agent").value.trim(),
              issue_category: document.getElementById("et-cat").value.trim(),
            },
          });
          document.getElementById("detail-modal").classList.add("hidden");
          toast("Ticket updated.", "success");
          loadTickets();
        } catch (err) {
          toast(err.message, "error");
        }
      });
    };
  });
}

/* ================= HISTORY & ANALYTICS ================= */
export async function loadHistory() {
  const f = state.historyFilters;
  const qs = new URLSearchParams({
    q: f.q,
    status: f.status,
    resolution: f.resolution,
    customer: f.customer,
    date_from: f.date_from,
    date_to: f.date_to,
    page: String(f.page),
    page_size: "15",
  });
  try {
    state.historyData = await api(`/api/v1/conversations?${qs}`);
    renderHistory(state.historyData);
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderHistory(data) {
  const f = state.historyFilters;
  const ws = document.getElementById("workspace-body");
  ws.innerHTML = `<div class="view-section">
    <div class="card">
      <div class="card-header">
        <div><h3>Conversation Archive</h3><span class="muted-xs">${data.total} conversations matched</span></div>
        <div class="filter-bar">
          <input id="hf-q" type="search" placeholder="Search transcripts..." value="${esc(f.q)}" />
          <select id="hf-status">${["all", "active", "escalated", "resolved"].map((s) => `<option value="${s}" ${f.status === s ? "selected" : ""}>${s}</option>`).join("")}</select>
          <select id="hf-res">${["all", "ai", "escalated", "unresolved"].map((r) => `<option value="${r}" ${f.resolution === r ? "selected" : ""}>${r}</option>`).join("")}</select>
          <button id="hf-apply" class="btn btn-primary btn-sm">Filter</button>
        </div>
      </div>
      <div class="card-body table-wrap">
        <table class="data-table">
          <thead><tr><th>ID</th><th>Customer</th><th>Preview</th><th>Sentiment</th><th>Status</th><th>Updated</th></tr></thead>
          <tbody>
            ${(data.items || []).map((c) => `<tr>
              <td><code>${esc(c.conversation_id)}</code></td>
              <td>${esc(c.customer_id)}</td>
              <td class="muted-xs">${esc((c.last_message_preview || "").slice(0, 75))}</td>
              <td>${sentimentPill(c.sentiment)}</td>
              <td>${statusPill(c.status)}</td>
              <td class="muted-xs">${fmtDateTime(c.updated_at)}</td>
            </tr>`).join("") || `<tr><td colspan="6" class="empty-state">No records match filters.</td></tr>`}
          </tbody>
        </table>
      </div>
    </div>
  </div>`;
  document.getElementById("hf-apply")?.addEventListener("click", () => {
    state.historyFilters.q = document.getElementById("hf-q").value.trim();
    state.historyFilters.status = document.getElementById("hf-status").value;
    state.historyFilters.resolution = document.getElementById("hf-res").value;
    state.historyFilters.page = 1;
    loadHistory();
  });
}

export async function loadAnalytics() {
  try {
    state.analytics = await api("/api/v1/analytics");
    renderAnalytics(state.analytics);
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderAnalytics(a) {
  const ws = document.getElementById("workspace-body");
  ws.innerHTML = `<div class="view-section">
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Total Conversations</div><div class="kpi-value">${a.total_conversations}</div></div>
      <div class="kpi-card"><div class="kpi-label">AI Resolution Rate</div><div class="kpi-value">${fmtPct(a.ai_resolution_rate)}</div></div>
      <div class="kpi-card"><div class="kpi-label">Escalation Rate</div><div class="kpi-value">${fmtPct(a.escalation_rate)}</div></div>
      <div class="kpi-card"><div class="kpi-label">Avg / P95 Latency</div><div class="kpi-value">${fmtMs(a.avg_response_time_ms)}</div><div class="kpi-meta">P95: ${fmtMs(a.p95_response_time_ms)}</div></div>
    </div>
    <div class="card">
      <div class="card-header">
        <div><h3>Export Reports</h3><span class="muted-xs">Download CSV or JSON operational metrics</span></div>
        <div class="btn-row">
          <a class="btn btn-secondary btn-sm" href="/api/v1/analytics/export?format=csv&token=${encodeURIComponent(state.auth?.token || "")}" download="rudra_analytics.csv">Export CSV</a>
          <a class="btn btn-secondary btn-sm" href="/api/v1/analytics/export?format=json&token=${encodeURIComponent(state.auth?.token || "")}" download="rudra_analytics.json">Export JSON</a>
        </div>
      </div>
      <div class="card-body">
        <div class="panel-grid-2">
          <div><h4>Daily Conversations</h4>${renderActivityChart(a.conversations_over_time, "date")}</div>
          <div><h4>Peak Traffic Hours (UTC)</h4>${renderPeakHoursChart(a.peak_hours)}</div>
        </div>
        <div class="panel-grid-2" style="margin-top:16px">
          <div><h4>Top Customer Intents</h4><div class="kv-list">${(a.top_intents || []).map((i) => `<div class="kv-row"><span>${esc(i.intent)}</span><strong>${i.count}</strong></div>`).join("") || `<div class="muted-xs">None recorded</div>`}</div></div>
          <div><h4>Sentiment Breakdown</h4><div class="kv-list">${Object.entries(a.sentiment_breakdown || {}).map(([k, v]) => `<div class="kv-row"><span>${sentimentPill(k)}</span><strong>${v}</strong></div>`).join("") || `<div class="muted-xs">None recorded</div>`}</div></div>
        </div>
      </div>
    </div>
  </div>`;
}
