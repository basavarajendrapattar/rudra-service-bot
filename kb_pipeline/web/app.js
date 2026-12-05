/* Rudra — The Service Bot | Enterprise SaaS Frontend */

const state = {
  view: "chat",
  auth: null, // { token, user_id, role, permissions }
  eventSource: null,
  sseState: "connecting",

  // Beginner-friendly ChatGPT/Gemini view state
  askConvId: null,
  askPendingFile: null, // { filename, kind, content_base64 }
  askSending: false,

  // Live Conversations state
  conversations: [],
  selectedConvId: null,
  selectedConvDetail: null,
  liveFilter: "all",
  liveSearch: "",
  composerMode: "agent", // "agent" | "customer"
  typingByConv: {},
  streamingByConv: {}, // { [convId]: { id, text } }

  // History state
  historyFilters: {
    q: "",
    status: "all",
    resolution: "all",
    customer: "",
    date_from: "",
    date_to: "",
    page: 1,
  },
  historyData: null,

  // Other views cache
  overview: null,
  analytics: null,
  kb: null,
  kbSearch: "",
  configData: null,
  settingsData: { users: [], agents: [], audit: [], health: null },
};

const VIEW_META = {
  chat: ["Ask Rudra", "Chat naturally about Nullclass courses, internships, BI/SQL doubts, or attach receipts and screenshots"],
  overview: ["Overview", "Real-time operational metrics and system health"],
  live: ["Live Conversations", "Real-time customer queue, AI streaming, and agent handoff"],
  history: ["Conversation History", "Searchable transcripts, summaries, and escalation logs"],
  kb: ["Knowledge Base", "Manage documents, indexing states, quality gates, and versions"],
  analytics: ["AI Analytics", "Resolution rates, latency, intents, and peak hours from live data"],
  config: ["Bot Configuration", "Identity, thresholds, languages, sessions, and SLA rules"],
  settings: ["Settings", "Access control, support agents, system health, and audit log"],
};

const ROLE_VIEWS = {
  chatbot_user: ["chat"],
  viewer: ["chat", "overview", "live", "history", "analytics"],
  editor: ["chat", "overview", "kb", "analytics"],
  operator: ["chat", "overview", "live", "history", "kb", "analytics", "settings"],
  admin: ["chat", "overview", "live", "history", "kb", "analytics", "config", "settings"],
};

const DEFAULT_VIEW_BY_ROLE = {
  chatbot_user: "chat",
  viewer: "overview",
  editor: "kb",
  operator: "live",
  admin: "overview",
};

const ROLE_PORTAL_LABELS = {
  chatbot_user: "Customer Portal",
  viewer: "Read-Only Analyst",
  editor: "KB Editor",
  operator: "Support Operator",
  admin: "Admin Console",
};

function hasPerm(perm) {
  return Boolean(state.auth?.permissions?.includes(perm));
}

function allowedViewsForCurrentRole() {
  const role = state.auth?.role || "chatbot_user";
  return ROLE_VIEWS[role] || ["chat"];
}

function defaultViewForCurrentRole() {
  const role = state.auth?.role || "chatbot_user";
  return DEFAULT_VIEW_BY_ROLE[role] || "chat";
}

function applyRoleVisibility() {
  const allowed = allowedViewsForCurrentRole();
  const role = state.auth?.role || "chatbot_user";
  const isCustomer = role === "chatbot_user";

  document.querySelectorAll(".nav-item[data-view]").forEach((btn) => {
    btn.classList.toggle("hidden", !allowed.includes(btn.dataset.view));
  });

  const opsLabel = document.getElementById("ops-section-label");
  if (opsLabel) opsLabel.classList.toggle("hidden", isCustomer);

  const kbPill = document.getElementById("kb-version-pill");
  if (kbPill) kbPill.classList.toggle("hidden", !hasPerm("view_metrics"));

  const refreshBtn = document.getElementById("refresh-btn");
  if (refreshBtn) refreshBtn.classList.toggle("hidden", isCustomer);

  const rolePill = document.getElementById("role-view-pill");
  if (rolePill) rolePill.textContent = ROLE_PORTAL_LABELS[role] || role;

  const badge = document.getElementById("nav-live-badge");
  if (badge && !allowed.includes("live")) {
    badge.classList.add("hidden");
  }
}

/* ---------- Utilities ---------- */
function arrayBufferToBase64(buf) {
  const bytes = new Uint8Array(buf);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 8192) {
    bin += String.fromCharCode(...bytes.subarray(i, i + 8192));
  }
  return btoa(bin);
}

function prettyDocLabel(rawDoc) {
  const clean = String(rawDoc || "").split("(")[0].trim().split("#")[0].split("/").pop();
  const known = {
    "training_faq_dataset.csv": "Nullclass Training FAQ",
    "course_refund_policy.md": "Course Refund Policy",
    "billing_and_security.md": "Billing, EMI & Security Policy",
    "internship_and_certificate_policy.md": "Internship & Certification Policy",
    "portal_and_lab_guide.md": "Portal & Lab Setup Guide",
    "kb_nullclass_mentor_schedule.md": "Daily Live Mentor Sessions Policy",
  };
  if (known[clean]) return known[clean];
  return clean
    .replace(/\.(md|txt|json)$/i, "")
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function formatPrettyReplyHtml(rawText) {
  let text = String(rawText || "").trim();
  const sources = [];

  // Pull [Source: ...] metadata out of customer prose into clean policy badges
  text = text.replace(/\[Source:\s*([^\]]+)\]/gi, (_, inner) => {
    inner.split(";").forEach((part) => {
      const lbl = prettyDocLabel(part);
      if (lbl && !sources.includes(lbl)) sources.push(lbl);
    });
    return "";
  });

  // Strip raw YAML frontmatter if an unparsed excerpt appears
  text = text.replace(/---\s*title:\s*[^\n]*(?:\n[a-z_]+:[^\n]*)*/gi, "").trim();
  // Soften technical confidence tag in fallback replies
  text = text.replace(/\s*\(confidence=[0-9.]+\)/gi, "");
  text = text.replace(/Closest reference:\s*/gi, "Here is the closest helpful guide I found: ");

  const blocks = text
    .split(/\n{2,}/)
    .map((b) => b.trim())
    .filter(Boolean);

  const renderedBlocks = blocks
    .map((block) => {
      const low = block.toLowerCase();
      if (low.includes("escalated") && (low.startsWith("i have also escalated") || low.startsWith("i've escalated") || low.startsWith("escalating to"))) {
        return `<div class="ask-callout">${esc(block)}</div>`;
      }
      return `<p class="ask-para">${esc(block)}</p>`;
    })
    .join("");

  const sourcesHtml = sources.length
    ? `<div class="ask-sources-row"><span class="muted-xs">Verified from:</span>${sources
        .map((s) => `<span class="ask-source-chip">${esc(s)}</span>`)
        .join("")}</div>`
    : "";

  return `${renderedBlocks || `<p class="ask-para">${esc(rawText)}</p>`}${sourcesHtml}`;
}

function getActiveTheme() {
  const cur = document.documentElement.dataset.theme;
  if (cur === "dark" || cur === "light") return cur;
  try {
    const saved = localStorage.getItem("rudra_theme");
    if (saved === "dark" || saved === "light") return saved;
  } catch {}
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function applyTheme(theme) {
  const next = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = next;
  try {
    localStorage.setItem("rudra_theme", next);
  } catch {}
  const moon = document.getElementById("theme-icon-moon");
  const sun = document.getElementById("theme-icon-sun");
  const lbl = document.getElementById("theme-label");
  const btn = document.getElementById("theme-toggle-btn");
  if (moon && sun) {
    moon.classList.toggle("hidden", next === "dark");
    sun.classList.toggle("hidden", next === "light");
  }
  if (lbl) lbl.textContent = next === "dark" ? "Light" : "Dark";
  if (btn) btn.title = next === "dark" ? "Switch to light mode" : "Switch to dark mode";
}

function toggleTheme() {
  applyTheme(getActiveTheme() === "dark" ? "light" : "dark");
}

function esc(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmtTime(iso) {
  if (!iso) return "--";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function fmtDateTime(iso) {
  if (!iso) return "--";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function fmtPct(ratio) {
  if (ratio === null || ratio === undefined) return "N/A";
  return `${(Number(ratio) * 100).toFixed(1)}%`;
}

function fmtMs(ms) {
  if (ms === null || ms === undefined) return "0 ms";
  return `${Number(ms).toFixed(1)} ms`;
}

function toast(message, type = "info") {
  const container = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.innerHTML = `<span>${esc(message)}</span>`;
  container.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

function confirmDialog(title, message) {
  return new Promise((resolve) => {
    const modal = document.getElementById("confirm-modal");
    document.getElementById("confirm-title").textContent = title;
    document.getElementById("confirm-message").textContent = message;
    modal.classList.remove("hidden");

    const okBtn = document.getElementById("confirm-ok");
    const cancelBtn = document.getElementById("confirm-cancel");
    const cleanup = (val) => {
      modal.classList.add("hidden");
      okBtn.replaceWith(okBtn.cloneNode(true));
      cancelBtn.replaceWith(cancelBtn.cloneNode(true));
      resolve(val);
    };
    okBtn.addEventListener("click", () => cleanup(true), { once: true });
    cancelBtn.addEventListener("click", () => cleanup(false), { once: true });
  });
}

function openDetailModal(title, subtitle, bodyHtml) {
  document.getElementById("detail-modal-title").textContent = title;
  document.getElementById("detail-modal-sub").textContent = subtitle || "";
  document.getElementById("detail-modal-body").innerHTML = bodyHtml;
  document.getElementById("detail-modal").classList.remove("hidden");
}

function statusPill(status) {
  const map = {
    active: "pill-info",
    resolved: "pill-success",
    escalated: "pill-danger",
    Indexed: "pill-success",
    Pending: "pill-warning",
    Processing: "pill-info",
    Failed: "pill-danger",
    approved: "pill-success",
    rejected: "pill-danger",
    rolled_back: "pill-warning",
    superseded: "pill-neutral",
  };
  return `<span class="pill ${map[status] || "pill-neutral"}">${esc(status)}</span>`;
}

function sentimentPill(sentiment) {
  const map = {
    positive: "pill-success",
    neutral: "pill-neutral",
    negative: "pill-warning",
    frustrated: "pill-danger",
    urgent: "pill-danger",
    sarcastic: "pill-accent",
  };
  return `<span class="pill ${map[sentiment] || "pill-neutral"}">${esc(sentiment || "neutral")}</span>`;
}

/* ---------- API Client ---------- */
async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (state.auth?.token) {
    headers["Authorization"] = `Bearer ${state.auth.token}`;
  }
  if (options.body && !(options.body instanceof FormData) && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  const res = await fetch(path, { ...options, headers });
  const text = await res.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { error: text };
  }
  if (res.status === 401) {
    showAuthModal(false);
    throw new Error(data.error || "Authentication required");
  }
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

/* ---------- Auth & SSE ---------- */
function saveAuth(auth) {
  state.auth = auth;
  sessionStorage.setItem("rudra_auth", JSON.stringify(auth));
  updateUserCard();
  applyRoleVisibility();
}

function updateUserCard() {
  const avatar = document.getElementById("user-avatar");
  const name = document.getElementById("user-name");
  const role = document.getElementById("user-role");
  if (!state.auth) {
    avatar.textContent = "--";
    name.textContent = "Not signed in";
    role.textContent = "Authentication required";
    return;
  }
  avatar.textContent = state.auth.user_id.slice(0, 2).toUpperCase();
  name.textContent = state.auth.user_id;
  role.textContent = state.auth.role;
}

function showAuthModal(canCancel = true) {
  const modal = document.getElementById("auth-modal");
  document.getElementById("auth-cancel-btn").classList.toggle("hidden", !canCancel);
  document.getElementById("auth-error").classList.add("hidden");
  modal.classList.remove("hidden");
}

function setSseStatus(status, label) {
  state.sseState = status;
  const dot = document.getElementById("sse-dot");
  dot.className = `status-dot ${status}`;
  document.getElementById("sse-label").textContent = label;
}

function connectSSE() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
  if (!state.auth?.token) return;
  setSseStatus("connecting", "Connecting...");

  const es = new EventSource(`/api/events?token=${encodeURIComponent(state.auth.token)}`);
  state.eventSource = es;

  es.addEventListener("connected", () => {
    setSseStatus("connected", "Live · SSE Connected");
  });

  es.addEventListener("ai_typing", (ev) => {
    const data = JSON.parse(ev.data);
    state.typingByConv[data.conversation_id] = !!data.typing;
    if (!data.typing) {
      delete state.streamingByConv[data.conversation_id];
    }
    if (state.view === "live" && state.selectedConvId === data.conversation_id) {
      renderTimelineOnly();
    } else if (state.view === "chat" && state.askConvId === data.conversation_id) {
      renderAskThreadOnly();
    }
  });

  es.addEventListener("ai_stream_chunk", (ev) => {
    const data = JSON.parse(ev.data);
    const cur = state.streamingByConv[data.conversation_id] || { id: data.message_id, text: "" };
    if (cur.id !== data.message_id) {
      cur.id = data.message_id;
      cur.text = "";
    }
    cur.text += data.chunk;
    state.streamingByConv[data.conversation_id] = cur;
    if (data.done) {
      delete state.streamingByConv[data.conversation_id];
    }
    if (state.view === "live" && state.selectedConvId === data.conversation_id) {
      renderTimelineOnly();
    } else if (state.view === "chat" && state.askConvId === data.conversation_id) {
      renderAskThreadOnly();
    }
  });

  es.addEventListener("conversation_updated", (ev) => {
    const conv = JSON.parse(ev.data);
    upsertConversationInList(conv);
    if (state.selectedConvId === conv.conversation_id) {
      state.selectedConvDetail = conv;
    }
    updateLiveBadge();
    renderRecentChatsSidebar();
    if (state.view === "live") {
      renderLiveConversations();
    } else if (state.view === "chat" && state.askConvId === conv.conversation_id) {
      renderAskChat();
    } else if (state.view === "overview") {
      loadOverview(true);
    }
  });

  es.addEventListener("escalation_triggered", (ev) => {
    const escData = JSON.parse(ev.data);
    toast(`Escalation (${escData.queue_type}): ${escData.activated_condition}`, "warning");
  });

  es.addEventListener("kb_status_changed", () => {
    if (state.view === "kb") {
      loadKB();
    }
    refreshKbPill();
  });

  es.onerror = () => {
    setSseStatus("disconnected", "Reconnecting...");
  };
}

function upsertConversationInList(conv) {
  const idx = state.conversations.findIndex((c) => c.conversation_id === conv.conversation_id);
  if (idx >= 0) {
    state.conversations[idx] = { ...state.conversations[idx], ...conv };
  } else {
    state.conversations.unshift(conv);
  }
  state.conversations.sort((a, b) => (b.updated_at || "").localeCompare(a.updated_at || ""));
}

function updateLiveBadge() {
  const badge = document.getElementById("nav-live-badge");
  if (!allowedViewsForCurrentRole().includes("live")) {
    badge.classList.add("hidden");
    return;
  }
  const activeOrEsc = state.conversations.filter((c) => !c.resolved).length;
  badge.textContent = String(activeOrEsc);
  badge.classList.toggle("hidden", activeOrEsc === 0);
}

async function refreshKbPill() {
  try {
    const kb = await api("/api/kb/documents");
    const pill = document.getElementById("kb-version-pill");
    pill.textContent = kb.active_version_id ? `KB: ${kb.active_version_id}` : "KB: unindexed";
  } catch {
    // ignore for roles without view_metrics
  }
}

/* ---------- SVG Charts (Crisp, Zero-Library) ---------- */
function renderActivityChart(series, labelKey = "bucket") {
  if (!series || series.length === 0) {
    return `<div class="empty-state"><h3>No conversation activity yet</h3><p>Start a live conversation to see real-time volume.</p></div>`;
  }
  const w = 540;
  const h = 165;
  const padL = 34;
  const padR = 12;
  const padT = 14;
  const padB = 26;
  const maxVal = Math.max(1, ...series.map((s) => s.count));
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;

  const pts = series.map((s, i) => {
    const x = series.length === 1 ? padL + innerW / 2 : padL + (i / (series.length - 1)) * innerW;
    const y = padT + innerH - (s.count / maxVal) * innerH;
    return { x, y, label: s[labelKey], count: s.count };
  });

  const polyline = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  const area = `${padL},${padT + innerH} ${polyline} ${pts[pts.length - 1].x.toFixed(1)},${padT + innerH}`;

  return `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="165" role="img" aria-label="Conversation activity chart">
      <line x1="${padL}" y1="${padT + innerH}" x2="${w - padR}" y2="${padT + innerH}" stroke="#E4E7EC" />
      <line x1="${padL}" y1="${padT + innerH / 2}" x2="${w - padR}" y2="${padT + innerH / 2}" stroke="#F2F4F7" stroke-dasharray="3 3" />
      <text x="4" y="${padT + 8}" fill="#667085" font-size="10">${maxVal}</text>
      <text x="4" y="${padT + innerH}" fill="#667085" font-size="10">0</text>
      <polygon points="${area}" fill="rgba(79,70,229,0.10)" />
      <polyline fill="none" stroke="#4F46E5" stroke-width="2" points="${polyline}" />
      ${pts
        .map(
          (p) =>
            `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3" fill="#4F46E5"><title>${esc(p.label)}: ${p.count}</title></circle>`
        )
        .join("")}
      <text x="${padL}" y="${h - 6}" fill="#667085" font-size="10">${esc(String(series[0][labelKey]).slice(-5))}</text>
      <text x="${w - padR - 42}" y="${h - 6}" fill="#667085" font-size="10">${esc(String(series[series.length - 1][labelKey]).slice(-5))}</text>
    </svg>
  `;
}

function renderPeakHoursChart(hours) {
  const maxVal = Math.max(1, ...hours.map((h) => h.count));
  const w = 520;
  const h = 150;
  const padB = 22;
  const barW = (w - 20) / 24;
  return `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="150" role="img" aria-label="Peak hours chart">
      ${hours
        .map((item, i) => {
          const bh = (item.count / maxVal) * (h - padB - 14);
          const x = 10 + i * barW;
          const y = h - padB - bh;
          return `
            <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(4, barW - 4).toFixed(1)}" height="${Math.max(2, bh).toFixed(1)}" rx="2" fill="${item.count > 0 ? "#4F46E5" : "#E4E7EC"}">
              <title>${String(item.hour).padStart(2, "0")}:00 — ${item.count} messages</title>
            </rect>
            ${i % 4 === 0 ? `<text x="${x.toFixed(1)}" y="${h - 6}" fill="#667085" font-size="10">${String(item.hour).padStart(2, "0")}h</text>` : ""}
          `;
        })
        .join("")}
    </svg>
  `;
}

/* ---------- Navigation ---------- */
function setView(viewName) {
  const allowed = allowedViewsForCurrentRole();
  if (!allowed.includes(viewName)) {
    viewName = defaultViewForCurrentRole();
  }
  state.view = viewName;
  applyRoleVisibility();
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  const [title, sub] = VIEW_META[viewName] || ["Rudra", ""];
  document.getElementById("page-title").textContent = title;
  document.getElementById("page-subtitle").textContent = sub;

  const body = document.getElementById("workspace-body");
  body.classList.toggle("full-bleed", viewName === "live" || viewName === "chat");

  // Close mobile sidebar if open
  document.getElementById("sidebar").classList.remove("open");

  if (viewName === "chat") loadAskChat();
  else if (viewName === "overview") loadOverview();
  else if (viewName === "live") loadLiveConversations();
  else if (viewName === "history") loadHistory();
  else if (viewName === "kb") loadKB();
  else if (viewName === "analytics") loadAnalytics();
  else if (viewName === "config") loadConfig();
  else if (viewName === "settings") loadSettings();
}

function renderSkeleton(rows = 4) {
  return `
    <div class="card"><div class="card-body form-stack">
      ${Array.from({ length: rows }, () => `<div class="skeleton" style="width:${60 + Math.random() * 35}%"></div>`).join("")}
    </div></div>
  `;
}

/* ---------- 0. ASK RUDRA (CHATGPT / GEMINI STYLE) ---------- */
const STARTER_PROMPTS = [
  {
    title: "Bootcamp & Internship FAQ",
    prompt: "Do you provide any virtual internship?",
  },
  {
    title: "Power BI on Mac Setup",
    prompt: "How can I use PowerBI on my Mac system?",
  },
  {
    title: "Ask in Another Language",
    prompt: "Hola, necesito ayuda con un reembolso para mi pedido ORD-100",
  },
  {
    title: "Escalate a Billing Issue",
    prompt: "I think my card was charged twice for order ORD-200.",
  },
];

function renderRecentChatsSidebar() {
  const host = document.getElementById("sidebar-recent-chats");
  if (!host) return;
  const recent = state.conversations.slice(0, 8);
  if (!recent.length) {
    host.innerHTML = `<div class="muted-xs" style="padding:4px 10px">No chats yet</div>`;
    return;
  }
  host.innerHTML = recent
    .map((c) => {
      const firstCustomerMsg = (c.turns || []).find((t) => t.sender === "customer")?.text;
      const label = firstCustomerMsg || c.last_message_preview || c.conversation_id;
      const active = state.view === "chat" && state.askConvId === c.conversation_id;
      return `<button type="button" class="recent-chat-item ${active ? "active" : ""}" data-recent-cid="${esc(c.conversation_id)}" title="${esc(label)}">${esc(label)}</button>`;
    })
    .join("");
  host.querySelectorAll("[data-recent-cid]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.askConvId = btn.dataset.recentCid;
      state.view = "chat";
      setView("chat");
    });
  });
}

async function loadAskChat() {
  try {
    const res = await api("/api/conversations?page_size=25");
    state.conversations = res.items || [];
    updateLiveBadge();
    renderRecentChatsSidebar();
  } catch {
    // ignore if initial empty
  }
  if (state.view === "chat") {
    renderAskChat();
  }
}

function getActiveAskConv() {
  if (!state.askConvId) return null;
  return state.conversations.find((c) => c.conversation_id === state.askConvId) || null;
}

function renderAskThreadHtml(conv) {
  const turns = conv?.turns || [];
  let html = turns
    .map((t, idx) => {
      const sender = t.sender || "customer";
      if (sender === "customer") {
        return `
          <div class="ask-turn customer">
            <div class="ask-content">
              <div class="ask-bubble-user">${esc(t.text)}</div>
            </div>
          </div>
        `;
      }
      const isLastBot = idx === turns.length - 1;
      const showInsights = isLastBot && conv;
      const isCustomerRole = state.auth?.role === "chatbot_user";
      return `
        <div class="ask-turn ${esc(sender)}">
          <div class="ask-avatar ${esc(sender)}">${sender === "agent" ? "AG" : "R"}</div>
          <div class="ask-content">
            <div class="ask-bubble-ai">${formatPrettyReplyHtml(t.text)}</div>
            ${
              showInsights
                ? `
              <div class="ask-meta-bar">
                ${conv.escalated ? `<span class="pill pill-danger">Escalated to specialist</span>` : ""}
                ${
                  !isCustomerRole
                    ? `
                  <details class="sources-details">
                    <summary>Sources &amp; details</summary>
                    <div style="margin-top:6px;display:flex;gap:6px;flex-wrap:wrap;align-items:center">
                      <span>Language: <strong>${esc((conv.language || "en").toUpperCase())}</strong></span>
                      <span>· Intent: <strong>${esc(conv.intent || "general")}</strong></span>
                      <span>· Sentiment: ${sentimentPill(conv.sentiment)}</span>
                      ${
                        (conv.cited_doc_ids || []).length
                          ? `<span>· Sources: <span class="mono">${esc(conv.cited_doc_ids.join(", "))}</span></span>`
                          : ""
                      }
                    </div>
                  </details>`
                    : (conv.cited_doc_ids || []).length
                      ? `<span class="muted-xs">Policy: ${esc(conv.cited_doc_ids.map(prettyDocLabel).join(", "))}</span>`
                      : ""
                }
                <span class="muted-xs" style="margin-left:auto">Helpful?</span>
                ${[1, 2, 3, 4, 5]
                  .map(
                    (n) =>
                      `<button type="button" class="chip-btn" data-ask-csat="${n}" style="${conv.csat_score === n ? "border-color:var(--accent);color:var(--accent);font-weight:600" : ""}">${n}★</button>`
                  )
                  .join("")}
              </div>
            `
                : ""
            }
          </div>
        </div>
      `;
    })
    .join("");

  if (state.askConvId && state.streamingByConv[state.askConvId]?.text) {
    html += `
      <div class="ask-turn bot">
        <div class="ask-avatar bot">R</div>
        <div class="ask-content">
          <div class="ask-bubble-ai">${formatPrettyReplyHtml(state.streamingByConv[state.askConvId].text)}</div>
        </div>
      </div>
    `;
  } else if (state.askConvId && (state.typingByConv[state.askConvId] || state.askSending)) {
    html += `
      <div class="ask-turn bot">
        <div class="ask-avatar bot">R</div>
        <div class="ask-content">
          <div class="typing-indicator" style="align-self:flex-start">
            <span>Rudra is thinking</span>
            <span class="dots"><span></span><span></span><span></span></span>
          </div>
        </div>
      </div>
    `;
  }
  return html;
}

function renderAskThreadOnly() {
  const host = document.getElementById("ask-thread-host");
  if (!host) return;
  host.innerHTML = renderAskThreadHtml(getActiveAskConv());
  const sc = document.getElementById("ask-scroll");
  if (sc) sc.scrollTop = sc.scrollHeight;
}

function renderAskChat() {
  const body = document.getElementById("workspace-body");
  const conv = getActiveAskConv();
  const hasTurns = conv && (conv.turns || []).length > 0;

  body.innerHTML = `
    <div class="ask-shell">
      <div class="ask-scroll" id="ask-scroll">
        <div class="ask-container" id="ask-thread-host">
          ${
            hasTurns
              ? renderAskThreadHtml(conv)
              : `
            <div class="ask-welcome">
              <div class="ask-logo">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                  <path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>
                </svg>
              </div>
              <h2>Hi, I'm Rudra</h2>
              <p>Ask me anything about Nullclass courses, virtual internships, Power BI / SQL / Excel labs, or course refunds — or attach a receipt, PDF, or screenshot.</p>
              <div class="starter-grid">
                ${STARTER_PROMPTS.map(
                  (s, i) => `
                  <button type="button" class="starter-card" data-starter-idx="${i}">
                    <span class="starter-title">${esc(s.title)}</span>
                    <span class="starter-prompt">${esc(s.prompt)}</span>
                  </button>`
                ).join("")}
              </div>
            </div>
          `
          }
        </div>
      </div>

      <div class="ask-composer-dock">
        <form class="ask-composer-box" id="ask-form">
          ${
            state.askPendingFile
              ? `<div><span class="attach-chip">${esc(state.askPendingFile.filename)} <button type="button" id="ask-remove-file" style="border:none;background:none;cursor:pointer;font-weight:700">×</button></span></div>`
              : ""
          }
          <textarea id="ask-input" rows="1" placeholder="Message Rudra... (Enter to send, Shift+Enter for new line)"></textarea>
          <div class="ask-composer-toolbar">
            <div style="display:flex;align-items:center;gap:6px">
              <label class="btn btn-secondary btn-sm" style="cursor:pointer" title="Attach invoice, PDF, screenshot, or product image">
                <input id="ask-file-input" type="file" class="hidden" accept=".png,.jpg,.jpeg,.webp,.bmp,.pdf" />
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg>
                <span>Attach File</span>
              </label>
              ${hasPerm("ingest") ? `<button type="button" id="ask-upload-kb-link" class="btn btn-secondary btn-sm">Add KB Docs</button>` : ""}
            </div>
            <button type="submit" class="btn btn-primary btn-sm" ${state.askSending ? "disabled" : ""}>
              <span>${state.askSending ? "Sending..." : "Send"}</span>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>
            </button>
          </div>
        </form>
        <div class="ask-hint">Rudra answers strictly from verified knowledge base documents and automatically masks personal &amp; payment data.</div>
      </div>
    </div>
  `;

  bindAskEvents();
  const sc = document.getElementById("ask-scroll");
  if (sc) sc.scrollTop = sc.scrollHeight;
}

function bindAskEvents() {
  const input = document.getElementById("ask-input");
  const form = document.getElementById("ask-form");

  input?.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      form?.requestSubmit();
    }
  });

  document.querySelectorAll("[data-starter-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.starterIdx);
      const item = STARTER_PROMPTS[idx];
      if (!item || !input) return;
      input.value = item.prompt;
      form?.requestSubmit();
    });
  });

  document.getElementById("ask-file-input")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const buf = await file.arrayBuffer();
    e.target.value = "";
    const lowerName = file.name.toLowerCase();
    let inferredKind = "invoice";
    if (lowerName.endsWith(".pdf")) inferredKind = "pdf";
    else if (lowerName.includes("product")) inferredKind = "product_image";
    else if (lowerName.includes("screen") || lowerName.includes("err")) inferredKind = "screenshot";
    state.askPendingFile = {
      filename: file.name,
      kind: inferredKind,
      content_base64: arrayBufferToBase64(buf),
    };
    renderAskChat();
  });

  document.getElementById("ask-remove-file")?.addEventListener("click", () => {
    state.askPendingFile = null;
    renderAskChat();
  });

  document.getElementById("ask-upload-kb-link")?.addEventListener("click", () => setView("kb"));

  document.querySelectorAll("[data-ask-csat]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!state.askConvId) return;
      const score = Number(btn.dataset.askCsat);
      try {
        await api(`/api/conversations/${encodeURIComponent(state.askConvId)}/csat`, {
          method: "POST",
          body: JSON.stringify({ score }),
        });
        toast(`Thanks! Rated ${score}/5`, "success");
        await loadAskChat();
      } catch (err) {
        toast(err.message, "error");
      }
    });
  });

  form?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = input?.value.trim() || "";
    const fileObj = state.askPendingFile;
    if (!text && !fileObj) return;

    const cid = state.askConvId || `chat-${Date.now().toString(36)}`;
    state.askConvId = cid;
    state.askSending = true;
    state.askPendingFile = null;
    if (input) input.value = "";

    // Optimistic customer message render
    let curConv = getActiveAskConv();
    if (!curConv) {
      curConv = {
        conversation_id: cid,
        customer_id: state.auth?.user_id || "guest",
        status: "active",
        updated_at: new Date().toISOString(),
        turns: [],
      };
      state.conversations.unshift(curConv);
    }
    curConv.turns = [
      ...(curConv.turns || []),
      {
        sender: "customer",
        text: fileObj ? `[Attached ${fileObj.filename}] ${text}`.trim() : text,
        timestamp: new Date().toISOString(),
      },
    ];
    renderAskChat();

    try {
      if (fileObj) {
        const res = await api(`/api/conversations/${encodeURIComponent(cid)}/attachment`, {
          method: "POST",
          body: JSON.stringify({
            filename: fileObj.filename,
            kind: fileObj.kind,
            content_base64: fileObj.content_base64,
            customer_id: curConv.customer_id,
            message: text || `Please check ${fileObj.filename}`,
          }),
        });
        upsertConversationInList(res.conversation);
        if (res.multimodal?.status === "rejected") {
          toast("Attachment blocked or rejected", "error");
        } else if (res.multimodal?.queued) {
          toast("Attachment queued for background analysis", "info");
        }
      } else {
        const res = await api("/api/conversations", {
          method: "POST",
          body: JSON.stringify({
            conversation_id: cid,
            customer_id: curConv.customer_id,
            message: text,
          }),
        });
        upsertConversationInList(res.conversation);
      }
      renderRecentChatsSidebar();
    } catch (err) {
      toast(err.message, "error");
    } finally {
      state.askSending = false;
      renderAskChat();
    }
  });
}

/* ---------- 1. OVERVIEW ---------- */
async function loadOverview(silent = false) {
  const body = document.getElementById("workspace-body");
  if (!silent) body.innerHTML = renderSkeleton(6);
  try {
    const data = await api("/api/overview");
    state.overview = data;
    if (state.view !== "overview") return;
    renderOverview(data);
  } catch (err) {
    body.innerHTML = `<div class="inline-error">${esc(err.message)}</div>`;
  }
}

function renderOverview(d) {
  const k = d.kpis;
  const distTotal = Math.max(1, d.status_distribution.active + d.status_distribution.resolved + d.status_distribution.escalated);
  const body = document.getElementById("workspace-body");
  body.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Total Conversations</div><div class="kpi-value">${k.total_conversations}</div><div class="kpi-meta">All persisted threads</div></div>
      <div class="kpi-card"><div class="kpi-label">Active Conversations</div><div class="kpi-value">${k.active_conversations}</div><div class="kpi-meta">Live non-escalated</div></div>
      <div class="kpi-card"><div class="kpi-label">Resolved Conversations</div><div class="kpi-value">${k.resolved_conversations}</div><div class="kpi-meta">Closed threads</div></div>
      <div class="kpi-card"><div class="kpi-label">Escalated Conversations</div><div class="kpi-value">${k.escalated_conversations}</div><div class="kpi-meta">Requires or routed to specialist</div></div>
      <div class="kpi-card"><div class="kpi-label">Avg Response Time</div><div class="kpi-value">${fmtMs(k.avg_response_time_ms)}</div><div class="kpi-meta">P95: ${fmtMs(k.p95_response_time_ms)}</div></div>
      <div class="kpi-card"><div class="kpi-label">AI Resolution Rate</div><div class="kpi-value">${fmtPct(k.ai_resolution_rate)}</div><div class="kpi-meta">Resolved without escalation</div></div>
      <div class="kpi-card"><div class="kpi-label">Customer Satisfaction</div><div class="kpi-value">${k.csat_score !== null ? `${k.csat_score} / 5` : "N/A"}</div><div class="kpi-meta">${k.csat_count} recorded ratings</div></div>
    </div>

    <div class="panel-grid-2">
      <div class="card">
        <div class="card-header"><h2 class="card-title">Real-Time Conversation Activity</h2><span class="muted-xs">Customer turns by hour</span></div>
        <div class="card-body">${renderActivityChart(d.activity_series, "bucket")}</div>
      </div>

      <div class="card">
        <div class="card-header"><h2 class="card-title">Status Distribution & AI Performance</h2></div>
        <div class="card-body form-stack">
          ${["active", "resolved", "escalated"]
            .map((key) => {
              const count = d.status_distribution[key];
              const pct = Math.round((count / distTotal) * 100);
              return `
                <div>
                  <div class="kv-row" style="margin-bottom:4px"><span class="kv-key" style="text-transform:capitalize">${key}</span><span class="tabular">${count} (${pct}%)</span></div>
                  <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${key === "escalated" ? "#F04438" : key === "resolved" ? "#12B76A" : "#4F46E5"}"></div></div>
                </div>
              `;
            })
            .join("")}
          <div style="border-top:1px solid var(--border-hairline);padding-top:10px" class="kv-list">
            <div class="kv-row"><span class="kv-key">Avg Confidence</span><span class="kv-val tabular">${d.ai_performance.avg_confidence}</span></div>
            <div class="kv-row"><span class="kv-key">Total Queries</span><span class="kv-val tabular">${d.ai_performance.queries_total}</span></div>
            <div class="kv-row"><span class="kv-key">Injections Blocked</span><span class="kv-val tabular">${d.ai_performance.prompt_injection_blocked}</span></div>
            <div class="kv-row"><span class="kv-key">PII Redactions</span><span class="kv-val tabular">${d.ai_performance.pii_redactions}</span></div>
            <div class="kv-row"><span class="kv-key">Active KB Version</span><span class="kv-val mono">${esc(d.ai_performance.active_kb_version || "none")}</span></div>
          </div>
        </div>
      </div>
    </div>

    <div class="panel-grid-equal">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">Recent Conversations</h2>
          <button class="btn btn-secondary btn-sm" id="ov-open-live" type="button">Open Live Queue</button>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Customer</th><th>Preview</th><th>Status</th><th>Updated</th></tr></thead>
            <tbody>
              ${
                d.recent_conversations.length
                  ? d.recent_conversations
                      .map(
                        (c) => `
                  <tr data-jump-conv="${esc(c.conversation_id)}" style="cursor:pointer">
                    <td><strong>${esc(c.customer_id)}</strong><div class="muted-xs mono">${esc(c.conversation_id)}</div></td>
                    <td>${esc(c.last_message_preview || "--")}</td>
                    <td>${statusPill(c.status)}</td>
                    <td class="muted-xs">${fmtDateTime(c.updated_at)}</td>
                  </tr>`
                      )
                      .join("")
                  : `<tr><td colspan="4" class="muted" style="text-align:center;padding:24px">No conversations yet.</td></tr>`
              }
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-header"><h2 class="card-title">Recent System Activity</h2><span class="muted-xs">Masked audit trail</span></div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Event</th><th>Actor</th><th>Outcome</th><th>Time</th></tr></thead>
            <tbody>
              ${
                d.recent_activity.length
                  ? d.recent_activity
                      .map(
                        (ev) => `
                  <tr>
                    <td class="mono">${esc(ev.event_type)}</td>
                    <td>${esc(ev.actor)}</td>
                    <td>${statusPill(ev.outcome)}</td>
                    <td class="muted-xs">${fmtTime(ev.timestamp)}</td>
                  </tr>`
                      )
                      .join("")
                  : `<tr><td colspan="4" class="muted" style="text-align:center;padding:24px">No audit events yet.</td></tr>`
              }
            </tbody>
          </table>
        </div>
      </div>
    </div>
  `;

  document.getElementById("ov-open-live")?.addEventListener("click", () => setView("live"));
  body.querySelectorAll("[data-jump-conv]").forEach((row) => {
    row.addEventListener("click", () => {
      state.selectedConvId = row.dataset.jumpConv;
      setView("live");
    });
  });
}

/* ---------- 2. LIVE CONVERSATIONS (3-PANEL FLAGSHIP) ---------- */
async function loadLiveConversations() {
  const body = document.getElementById("workspace-body");
  if (!state.conversations.length) {
    body.innerHTML = `<div style="padding:24px">${renderSkeleton(6)}</div>`;
  }
  try {
    const res = await api("/api/conversations?page_size=100");
    state.conversations = res.items || [];
    updateLiveBadge();
    if (!state.selectedConvId && state.conversations.length) {
      state.selectedConvId = state.conversations[0].conversation_id;
    }
    if (state.selectedConvId) {
      await fetchSelectedConversation(state.selectedConvId);
    }
    if (state.view === "live") {
      renderLiveConversations();
    }
  } catch (err) {
    body.innerHTML = `<div style="padding:24px"><div class="inline-error">${esc(err.message)}</div></div>`;
  }
}

async function fetchSelectedConversation(cid) {
  try {
    const detail = await api(`/api/conversations/${encodeURIComponent(cid)}`);
    state.selectedConvDetail = detail;
    if (detail.unread_count > 0) {
      api(`/api/conversations/${encodeURIComponent(cid)}/read`, { method: "POST" }).catch(() => {});
      detail.unread_count = 0;
    }
  } catch {
    state.selectedConvDetail = null;
  }
}

function getFilteredLiveConvs() {
  return state.conversations.filter((c) => {
    if (state.liveFilter !== "all" && c.status !== state.liveFilter) return false;
    if (state.liveSearch) {
      const q = state.liveSearch.toLowerCase();
      const hay = `${c.customer_id} ${c.conversation_id} ${c.last_message_preview} ${c.intent || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function renderLiveConversations() {
  const body = document.getElementById("workspace-body");
  const list = getFilteredLiveConvs();
  const detail = state.selectedConvDetail;

  body.innerHTML = `
    <div class="live-layout">
      <!-- LEFT PANEL: Active Queue -->
      <section class="live-left" aria-label="Active conversations list">
        <div class="live-left-top">
          <div style="display:flex;gap:6px">
            <input id="live-search" type="text" placeholder="Search customer, ID, intent..." value="${esc(state.liveSearch)}" style="flex:1" />
            <button id="live-new-btn" class="btn btn-primary btn-sm" type="button" title="Start new conversation">+ New</button>
          </div>
          <div class="filter-tabs">
            ${["all", "active", "escalated", "resolved"]
              .map(
                (f) =>
                  `<button type="button" class="filter-tab ${state.liveFilter === f ? "active" : ""}" data-live-filter="${f}">${f[0].toUpperCase() + f.slice(1)}</button>`
              )
              .join("")}
          </div>
        </div>
        <div class="conv-list" id="live-conv-list">
          ${
            list.length
              ? list
                  .map(
                    (c) => `
              <div class="conv-row ${c.conversation_id === state.selectedConvId ? "selected" : ""}" data-conv-id="${esc(c.conversation_id)}">
                <div class="conv-row-top">
                  <div class="conv-customer">
                    <span class="priority-dot ${esc(c.priority || "normal")}" title="Priority: ${esc(c.priority)}"></span>
                    <span>${esc(c.customer_id)}</span>
                  </div>
                  <span class="muted-xs">${fmtTime(c.updated_at)}</span>
                </div>
                <div class="conv-preview">${esc(c.last_message_preview || "No messages yet")}</div>
                <div class="conv-row-meta">
                  <span>${statusPill(c.status)}</span>
                  <span>${c.unread_count > 0 ? `<span class="unread-badge">${c.unread_count}</span>` : `<span class="mono">${esc(c.language || "en")}</span>`}</span>
                </div>
              </div>`
                  )
                  .join("")
              : `<div class="empty-state"><h3>No matching conversations</h3><p>Click + New to test Rudra live.</p></div>`
          }
        </div>
      </section>

      <!-- CENTER PANEL: Real-Time Timeline & Composer -->
      <section class="live-center" aria-label="Conversation timeline">
        ${
          detail
            ? `
          <div class="chat-header">
            <div class="chat-header-info">
              <div>
                <strong>${esc(detail.customer_id)}</strong>
                <span class="muted-xs mono" style="margin-left:6px">${esc(detail.conversation_id)}</span>
              </div>
              ${statusPill(detail.status)}
              ${sentimentPill(detail.sentiment)}
              <span class="pill pill-neutral">${esc((detail.language || "en").toUpperCase())}</span>
            </div>
            <div class="chat-actions">
              <select id="csat-select" class="btn-sm" title="Record customer satisfaction">
                <option value="">CSAT...</option>
                ${[5, 4, 3, 2, 1].map((n) => `<option value="${n}" ${detail.csat_score === n ? "selected" : ""}>${n} ★</option>`).join("")}
              </select>
              <button id="btn-export-conv" class="btn btn-secondary btn-sm" type="button">Export MD</button>
              ${hasPerm("activate") && !detail.escalated ? `<button id="btn-escalate-conv" class="btn btn-secondary btn-sm" type="button">Escalate</button>` : ""}
              ${hasPerm("activate") && !detail.resolved ? `<button id="btn-resolve-conv" class="btn btn-primary btn-sm" type="button">Resolve</button>` : ""}
            </div>
          </div>

          <div class="chat-timeline" id="chat-timeline">
            ${renderTimelineHtml(detail)}
          </div>

          ${
            hasPerm("activate")
              ? `
          <form class="chat-composer" id="live-composer-form">
            <div class="composer-modes">
              <div class="filter-tabs" style="width:300px">
                <button type="button" class="filter-tab ${state.composerMode === "agent" ? "active" : ""}" data-comp-mode="agent">Human Agent Reply</button>
                <button type="button" class="filter-tab ${state.composerMode === "customer" ? "active" : ""}" data-comp-mode="customer">Customer Message (AI)</button>
              </div>
              <label class="btn btn-secondary btn-sm" style="cursor:pointer">
                <input id="live-attach-input" type="file" class="hidden" accept=".png,.jpg,.jpeg,.webp,.bmp,.pdf" />
                Attach Image/PDF
              </label>
            </div>
            <div class="composer-input-row">
              <textarea id="live-msg-input" rows="2" placeholder="${
                state.composerMode === "agent"
                  ? "Write a live human-agent reply to the customer..."
                  : "Send a customer message to watch Rudra stream a live grounded AI response..."
              }"></textarea>
              <button type="submit" class="btn btn-primary">Send</button>
            </div>
          </form>`
              : `<div class="chat-composer"><span class="muted-xs">Read-only mode (${esc(state.auth?.role)}): live supervisor view.</span></div>`
          }
        `
            : `
          <div class="empty-state" style="margin:auto">
            <h3>Select or start a conversation</h3>
            <p>Choose a thread from the left panel or start a new customer conversation to watch real-time streaming.</p>
            <button id="center-new-btn" class="btn btn-primary btn-sm" type="button">+ Start Live Conversation</button>
          </div>
        `
        }
      </section>

      <!-- RIGHT PANEL: Real-Time Context Inspector -->
      <aside class="live-right" aria-label="Conversation details and AI context">
        ${detail ? renderInspectorHtml(detail) : `<div class="empty-state"><p>Context inspector will appear when a conversation is selected.</p></div>`}
      </aside>
    </div>
  `;

  bindLiveEvents();
  scrollTimelineToBottom();
}

function renderTimelineHtml(detail) {
  const turns = detail.turns || [];
  let html = turns
    .map((t) => {
      const sender = t.sender || "customer";
      const label =
        sender === "customer"
          ? `Customer (${esc(detail.customer_id)})`
          : sender === "agent"
            ? `Human Agent (${esc(t.agent_id || "operator")})`
            : "Rudra AI";
      const badge =
        sender === "customer" && t.sentiment
          ? `${sentimentPill(t.sentiment)} <span class="muted-xs tabular">${Math.round((t.confidence || 0) * 100)}%</span>`
          : sender === "bot"
            ? `<span class="pill pill-accent">AI</span>`
            : `<span class="pill pill-neutral">Agent</span>`;
      return `
        <div class="msg-wrap ${esc(sender)}">
          <div class="msg-header">
            <strong>${label}</strong>
            ${badge}
            <span>${fmtTime(t.timestamp)}</span>
          </div>
          <div class="msg-bubble">${esc(t.text)}</div>
        </div>
      `;
    })
    .join("");

  const stream = state.streamingByConv[detail.conversation_id];
  if (stream?.text) {
    html += `
      <div class="msg-wrap bot">
        <div class="msg-header"><strong>Rudra AI</strong><span class="pill pill-accent">Streaming</span></div>
        <div class="msg-bubble">${esc(stream.text)}</div>
      </div>
    `;
  } else if (state.typingByConv[detail.conversation_id]) {
    html += `
      <div class="typing-indicator">
        <span>Rudra is thinking</span>
        <span class="dots"><span></span><span></span><span></span></span>
      </div>
    `;
  }
  return html || `<div class="empty-state"><p>No messages in this conversation yet.</p></div>`;
}

function renderTimelineOnly() {
  const el = document.getElementById("chat-timeline");
  if (el && state.selectedConvDetail) {
    el.innerHTML = renderTimelineHtml(state.selectedConvDetail);
    scrollTimelineToBottom();
  }
}

function scrollTimelineToBottom() {
  const el = document.getElementById("chat-timeline");
  if (el) el.scrollTop = el.scrollHeight;
}

function renderInspectorHtml(d) {
  const ent = d.preserved_entities || {};
  const escs = d.escalations || [];
  const sources = d.kb_sources || [];
  return `
    <div class="inspector-section">
      <h3 class="inspector-title">Customer & Context</h3>
      <div class="kv-list">
        <div class="kv-row"><span class="kv-key">Customer ID</span><span class="kv-val mono">${esc(d.customer_id)}</span></div>
        <div class="kv-row"><span class="kv-key">Name</span><span class="kv-val">${esc(ent.customer_name || "Not provided")}</span></div>
        <div class="kv-row"><span class="kv-key">Detected Intent</span><span class="kv-val">${esc(d.intent || "unknown")}</span></div>
        <div class="kv-row"><span class="kv-key">Language</span><span class="kv-val">${esc((d.language || "en").toUpperCase())}</span></div>
        <div class="kv-row"><span class="kv-key">Sentiment</span><span class="kv-val">${sentimentPill(d.sentiment)} <span class="tabular muted-xs">(${Math.round((d.sentiment_confidence || 0) * 100)}%)</span></span></div>
        <div class="kv-row"><span class="kv-key">Order IDs</span><span class="kv-val mono">${esc((ent.order_ids || []).join(", ") || "--")}</span></div>
        <div class="kv-row"><span class="kv-key">Products</span><span class="kv-val mono">${esc((ent.product_codes || []).join(", ") || "--")}</span></div>
        <div class="kv-row"><span class="kv-key">Dates</span><span class="kv-val mono">${esc((ent.dates || []).join(", ") || "--")}</span></div>
      </div>
    </div>

    <div class="inspector-section">
      <h3 class="inspector-title">Conversation Summary</h3>
      <p class="muted-xs" style="margin:0;white-space:pre-wrap;line-height:1.5">${esc(d.summary || "Summary will update as turns arrive.")}</p>
    </div>

    <div class="inspector-section">
      <h3 class="inspector-title">Knowledge Base Sources (${sources.length})</h3>
      ${
        sources.length
          ? sources
              .map(
                (s) => `
          <div class="source-item">
            <div class="mono" style="font-weight:600;color:var(--text-primary)">${esc(s.doc_id)}</div>
            ${s.excerpt ? `<div class="muted-xs" style="margin-top:3px">${esc(s.excerpt)}</div>` : ""}
          </div>`
              )
              .join("")
          : `<p class="muted-xs" style="margin:0">No KB citations attached yet.</p>`
      }
    </div>

    <div class="inspector-section">
      <h3 class="inspector-title">Escalation & Ticket</h3>
      ${
        d.escalated || escs.length
          ? escs
              .map(
                (e) => `
          <div class="source-item" style="border-color:var(--danger-border);background:var(--danger-bg)">
            <div style="font-weight:600;color:var(--danger);font-size:12px">${esc(e.activated_condition)}</div>
            <div class="muted-xs" style="margin-top:2px;color:var(--text-primary)">${esc(e.reason)}</div>
            <div class="muted-xs mono" style="margin-top:4px">Queue: ${esc(e.queue_type)}</div>
          </div>`
              )
              .join("")
          : `<p class="muted-xs" style="margin:0">No escalations triggered.</p>`
      }
      ${
        d.linked_ticket
          ? `<div class="source-item" style="margin-top:8px">
               <div class="kv-row"><span class="kv-key">Ticket</span><span class="kv-val mono">${esc(d.linked_ticket.ticket_id)}</span></div>
               <div class="kv-row"><span class="kv-key">Priority / Status</span><span class="kv-val">${esc(d.linked_ticket.priority)} · ${esc(d.linked_ticket.status)}</span></div>
               <div class="kv-row"><span class="kv-key">Assigned</span><span class="kv-val">${esc(d.linked_ticket.assigned_agent_id || "Queued")}</span></div>
             </div>`
          : ""
      }
    </div>
  `;
}

function bindLiveEvents() {
  document.getElementById("live-search")?.addEventListener("input", (e) => {
    state.liveSearch = e.target.value;
    renderLiveConversations();
    const inp = document.getElementById("live-search");
    if (inp) {
      inp.focus();
      inp.setSelectionRange(inp.value.length, inp.value.length);
    }
  });

  document.querySelectorAll("[data-live-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.liveFilter = btn.dataset.liveFilter;
      renderLiveConversations();
    });
  });

  document.querySelectorAll("[data-conv-id]").forEach((row) => {
    row.addEventListener("click", async () => {
      state.selectedConvId = row.dataset.convId;
      await fetchSelectedConversation(state.selectedConvId);
      renderLiveConversations();
    });
  });

  document.getElementById("live-new-btn")?.addEventListener("click", openNewConversationModal);
  document.getElementById("center-new-btn")?.addEventListener("click", openNewConversationModal);

  document.querySelectorAll("[data-comp-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.composerMode = btn.dataset.compMode;
      renderLiveConversations();
    });
  });

  document.getElementById("live-composer-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = document.getElementById("live-msg-input");
    const msg = input.value.trim();
    if (!msg || !state.selectedConvId) return;
    input.value = "";
    try {
      if (state.composerMode === "agent") {
        await api(`/api/conversations/${encodeURIComponent(state.selectedConvId)}/agent-reply`, {
          method: "POST",
          body: JSON.stringify({ message: msg }),
        });
      } else {
        await api("/api/conversations", {
          method: "POST",
          body: JSON.stringify({
            conversation_id: state.selectedConvId,
            customer_id: state.selectedConvDetail?.customer_id || "cust-live",
            message: msg,
          }),
        });
      }
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("live-attach-input")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file || !state.selectedConvId) return;
    try {
      const buf = await file.arrayBuffer();
      const b64 = arrayBufferToBase64(buf);
      const kind = file.name.toLowerCase().endsWith(".pdf") ? "pdf" : "invoice";
      const res = await api(`/api/conversations/${encodeURIComponent(state.selectedConvId)}/attachment`, {
        method: "POST",
        body: JSON.stringify({
          filename: file.name,
          kind,
          content_base64: b64,
          customer_id: state.selectedConvDetail?.customer_id || "cust-live",
          message: `Uploaded ${file.name} for verification.`,
        }),
      });
      toast(`Attachment analyzed: ${res.multimodal.status}`, res.multimodal.status === "rejected" ? "error" : "info");
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("btn-export-conv")?.addEventListener("click", () => {
    if (!state.selectedConvId || !state.auth?.token) return;
    window.open(`/api/conversations/${encodeURIComponent(state.selectedConvId)}/export?format=md&token=${encodeURIComponent(state.auth.token)}`, "_blank");
  });

  document.getElementById("btn-resolve-conv")?.addEventListener("click", async () => {
    if (!await confirmDialog("Resolve conversation", "Mark this conversation as resolved?")) return;
    try {
      await api(`/api/conversations/${encodeURIComponent(state.selectedConvId)}/resolve`, { method: "POST" });
      toast("Conversation resolved", "success");
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("btn-escalate-conv")?.addEventListener("click", async () => {
    if (!await confirmDialog("Escalate conversation", "Escalate this conversation and create a support ticket?")) return;
    try {
      await api(`/api/conversations/${encodeURIComponent(state.selectedConvId)}/escalate`, {
        method: "POST",
        body: JSON.stringify({ reason: "Manual operator escalation from Live Conversations", create_ticket: true }),
      });
      toast("Conversation escalated and ticket created", "warning");
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("csat-select")?.addEventListener("change", async (e) => {
    const score = Number(e.target.value);
    if (!score || !state.selectedConvId) return;
    try {
      await api(`/api/conversations/${encodeURIComponent(state.selectedConvId)}/csat`, {
        method: "POST",
        body: JSON.stringify({ score }),
      });
      toast(`CSAT ${score}/5 recorded`, "success");
    } catch (err) {
      toast(err.message, "error");
    }
  });
}

function openNewConversationModal() {
  openDetailModal(
    "Start Live Customer Conversation",
    "Send an initial customer message to Rudra and observe real-time streaming and analysis.",
    `
      <form id="new-conv-form" class="form-stack">
        <div class="field"><label for="nc-cust">Customer ID</label><input id="nc-cust" type="text" value="cust-${Math.floor(100 + Math.random() * 900)}" required /></div>
        <div class="field"><label for="nc-msg">Customer Message</label><textarea id="nc-msg" rows="3" required placeholder="e.g., Do you provide any virtual internship and refund policy?"></textarea></div>
        <div class="modal-actions">
          <button type="submit" class="btn btn-primary">Send to Rudra</button>
        </div>
      </form>
    `
  );
  document.getElementById("new-conv-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const customer_id = document.getElementById("nc-cust").value.trim();
    const message = document.getElementById("nc-msg").value.trim();
    document.getElementById("detail-modal").classList.add("hidden");
    try {
      const res = await api("/api/conversations", {
        method: "POST",
        body: JSON.stringify({ customer_id, message }),
      });
      state.selectedConvId = res.conversation.conversation_id;
      state.selectedConvDetail = res.conversation;
      setView("live");
    } catch (err) {
      toast(err.message, "error");
    }
  });
}

/* ---------- 3. CONVERSATION HISTORY ---------- */
async function loadHistory() {
  const body = document.getElementById("workspace-body");
  body.innerHTML = renderSkeleton(6);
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
    const data = await api(`/api/conversations?${qs.toString()}`);
    state.historyData = data;
    if (state.view !== "history") return;
    renderHistory(data);
  } catch (err) {
    body.innerHTML = `<div class="inline-error">${esc(err.message)}</div>`;
  }
}

function renderHistory(data) {
  const f = state.historyFilters;
  const body = document.getElementById("workspace-body");
  body.innerHTML = `
    <div class="card" style="margin-bottom:16px">
      <div class="card-body">
        <div class="form-grid">
          <div class="field"><label>Search</label><input id="hist-q" type="text" placeholder="Text, order ID, intent..." value="${esc(f.q)}" /></div>
          <div class="field"><label>Customer</label><input id="hist-cust" type="text" placeholder="Customer ID" value="${esc(f.customer)}" /></div>
          <div class="field"><label>Status</label>
            <select id="hist-status">
              ${["all", "active", "escalated", "resolved"].map((s) => `<option value="${s}" ${f.status === s ? "selected" : ""}>${s}</option>`).join("")}
            </select>
          </div>
          <div class="field"><label>Resolution</label>
            <select id="hist-res">
              <option value="all" ${f.resolution === "all" ? "selected" : ""}>All</option>
              <option value="ai" ${f.resolution === "ai" ? "selected" : ""}>AI Resolved</option>
              <option value="escalated" ${f.resolution === "escalated" ? "selected" : ""}>Escalated</option>
              <option value="unresolved" ${f.resolution === "unresolved" ? "selected" : ""}>Unresolved</option>
            </select>
          </div>
          <div class="field"><label>From Date</label><input id="hist-from" type="date" value="${esc(f.date_from)}" /></div>
          <div class="field"><label>To Date</label><input id="hist-to" type="date" value="${esc(f.date_to)}" /></div>
        </div>
        <div style="margin-top:12px;display:flex;justify-content:flex-end;gap:8px">
          <button id="hist-reset" class="btn btn-secondary btn-sm" type="button">Reset</button>
          <button id="hist-apply" class="btn btn-primary btn-sm" type="button">Apply Filters</button>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <h2 class="card-title">Conversations (${data.total})</h2>
        <span class="muted-xs">Page ${data.page} of ${data.total_pages}</span>
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>ID</th><th>Customer</th><th>Intent & Sentiment</th><th>Status</th><th>Turns</th><th>Updated</th><th>Action</th></tr></thead>
          <tbody>
            ${
              data.items.length
                ? data.items
                    .map(
                      (c) => `
                <tr>
                  <td class="mono">${esc(c.conversation_id)}</td>
                  <td><strong>${esc(c.customer_id)}</strong></td>
                  <td><span>${esc(c.intent || "unknown")}</span> · ${sentimentPill(c.sentiment)}</td>
                  <td>${statusPill(c.status)}</td>
                  <td class="tabular">${(c.turns || []).length}</td>
                  <td class="muted-xs">${fmtDateTime(c.updated_at)}</td>
                  <td><button class="btn btn-secondary btn-sm" data-view-transcript="${esc(c.conversation_id)}" type="button">Transcript</button></td>
                </tr>`
                    )
                    .join("")
                : `<tr><td colspan="7" class="muted" style="text-align:center;padding:24px">No matching conversations.</td></tr>`
            }
          </tbody>
        </table>
      </div>
      <div class="card-header" style="border-top:1px solid var(--border-hairline);border-bottom:none">
        <button id="hist-prev" class="btn btn-secondary btn-sm" type="button" ${data.page <= 1 ? "disabled" : ""}>Previous</button>
        <button id="hist-next" class="btn btn-secondary btn-sm" type="button" ${data.page >= data.total_pages ? "disabled" : ""}>Next</button>
      </div>
    </div>
  `;

  document.getElementById("hist-apply").addEventListener("click", () => {
    state.historyFilters = {
      q: document.getElementById("hist-q").value,
      customer: document.getElementById("hist-cust").value,
      status: document.getElementById("hist-status").value,
      resolution: document.getElementById("hist-res").value,
      date_from: document.getElementById("hist-from").value,
      date_to: document.getElementById("hist-to").value,
      page: 1,
    };
    loadHistory();
  });
  document.getElementById("hist-reset").addEventListener("click", () => {
    state.historyFilters = { q: "", status: "all", resolution: "all", customer: "", date_from: "", date_to: "", page: 1 };
    loadHistory();
  });
  document.getElementById("hist-prev").addEventListener("click", () => {
    state.historyFilters.page = Math.max(1, state.historyFilters.page - 1);
    loadHistory();
  });
  document.getElementById("hist-next").addEventListener("click", () => {
    state.historyFilters.page += 1;
    loadHistory();
  });
  body.querySelectorAll("[data-view-transcript]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const d = await api(`/api/conversations/${encodeURIComponent(btn.dataset.viewTranscript)}`);
        openDetailModal(
          `Transcript · ${d.conversation_id}`,
          `Customer: ${d.customer_id} · Status: ${d.status}`,
          `
            <div class="form-stack">
              <div><strong>Summary:</strong><p class="muted-xs" style="white-space:pre-wrap">${esc(d.summary || "No summary")}</p></div>
              <div><strong>Escalation History (${(d.escalations || []).length}):</strong>
                ${(d.escalations || []).map((e) => `<div class="source-item"><strong>${esc(e.activated_condition)}</strong> — ${esc(e.reason)} (${esc(e.queue_type)})</div>`).join("") || `<p class="muted-xs">None</p>`}
              </div>
              <div><strong>Transcript:</strong>
                <div style="display:flex;flex-direction:column;gap:8px;margin-top:8px">${renderTimelineHtml(d)}</div>
              </div>
            </div>
          `
        );
      } catch (err) {
        toast(err.message, "error");
      }
    });
  });
}

/* ---------- 4. KNOWLEDGE BASE ---------- */
let _kbSearchTimer = null;

async function loadKB(silent = false) {
  const body = document.getElementById("workspace-body");
  if (!silent) body.innerHTML = renderSkeleton(6);
  try {
    const data = await api(`/api/kb/documents?q=${encodeURIComponent(state.kbSearch)}`);
    state.kb = data;
    if (state.view !== "kb") return;
    renderKB(data);
  } catch (err) {
    body.innerHTML = `<div class="inline-error">${esc(err.message)}</div>`;
  }
}

function renderKB(kb) {
  const body = document.getElementById("workspace-body");
  body.innerHTML = `
    <div class="panel-grid-2">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">Upload Knowledge Document</h2>
          <span class="muted-xs">Supported: ${esc(kb.supported_extensions.join(", "))} · Max ${(kb.max_file_bytes / (1024 * 1024)).toFixed(1)} MB</span>
        </div>
        <div class="card-body">
          <div id="kb-dropzone" class="dropzone">
            <strong>Click to choose a file or drag &amp; drop here</strong>
            <p class="muted-xs" style="margin:6px 0 0">Files are scanned for prompt-injection, masked for PII, deduplicated, and quality-tested.</p>
            <input id="kb-file-input" type="file" class="hidden" accept="${esc(kb.supported_extensions.join(","))}" />
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-header"><h2 class="card-title">Pipeline &amp; Version Controls</h2></div>
        <div class="card-body form-stack">
          <div class="kv-list">
            <div class="kv-row"><span class="kv-key">Active Version</span><span class="kv-val mono">${esc(kb.active_version_id || "none")}</span></div>
            <div class="kv-row"><span class="kv-key">Pending Activation</span><span class="kv-val mono">${esc(kb.pending_version_id || "none")}</span></div>
            <div class="kv-row"><span class="kv-key">Maintenance Window</span><span class="kv-val">${kb.in_maintenance_window ? statusPill("active") : statusPill("Pending")}</span></div>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            ${hasPerm("stage") ? `<button id="kb-run-update" class="btn btn-primary btn-sm" type="button">Run Update &amp; Quality Tests</button>` : ""}
            ${hasPerm("activate") && kb.pending_version_id ? `<button id="kb-activate" class="btn btn-secondary btn-sm" type="button">Activate ${esc(kb.pending_version_id)}</button>` : ""}
            ${hasPerm("rollback") && kb.active_version_id ? `<button id="kb-rollback" class="btn btn-danger btn-sm" type="button">Rollback Active</button>` : ""}
          </div>
        </div>
      </div>
    </div>

    <div class="card" style="margin-bottom:16px">
      <div class="card-header">
        <h2 class="card-title">Knowledge Documents (${kb.documents.length})</h2>
        <input id="kb-search-input" type="text" placeholder="Search documents..." value="${esc(state.kbSearch)}" style="width:240px" />
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>Document</th><th>Status</th><th>Size</th><th>Last Updated</th><th>PII Masked / Failure</th><th>Action</th></tr></thead>
          <tbody>
            ${
              kb.documents.length
                ? kb.documents
                    .map(
                      (doc) => `
                <tr>
                  <td class="mono">${esc(doc.doc_id)}</td>
                  <td>${statusPill(doc.status)}</td>
                  <td class="tabular">${doc.size_bytes} B</td>
                  <td class="muted-xs">${fmtDateTime(doc.modified_at)}</td>
                  <td class="muted-xs">${doc.failure_reason ? esc(doc.failure_reason) : esc(JSON.stringify(doc.pii_redactions || {}))}</td>
                  <td>${doc.status !== "Failed" && hasPerm("activate") ? `<button class="btn btn-secondary btn-sm" data-del-doc="${esc(doc.doc_id)}" type="button">Delete</button>` : "--"}</td>
                </tr>`
                    )
                    .join("")
                : `<tr><td colspan="6" class="muted" style="text-align:center;padding:24px">No documents found.</td></tr>`
            }
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-header"><h2 class="card-title">Version Snapshots (${kb.versions.length})</h2></div>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>Version</th><th>Status</th><th>Docs / Chunks</th><th>Quality (Acc / Ground)</th><th>Created</th><th>Action</th></tr></thead>
          <tbody>
            ${
              kb.versions.length
                ? kb.versions
                    .map((v) => {
                      const q = v.quality_report;
                      return `
                <tr>
                  <td class="mono">${esc(v.version_id)}</td>
                  <td>${statusPill(v.status)}</td>
                  <td class="tabular">${v.doc_count} / ${v.chunk_count}</td>
                  <td class="tabular">${q ? `${fmtPct(q.accuracy)} / ${fmtPct(q.grounding)}` : "--"}</td>
                  <td class="muted-xs">${fmtDateTime(v.created_at)}</td>
                  <td>${v.status === "superseded" && hasPerm("rollback") ? `<button class="btn btn-secondary btn-sm" data-rb-ver="${esc(v.version_id)}" type="button">Restore</button>` : "--"}</td>
                </tr>`;
                    })
                    .join("")
                : `<tr><td colspan="6" class="muted" style="text-align:center;padding:20px">No versions yet.</td></tr>`
            }
          </tbody>
        </table>
      </div>
    </div>
  `;

  const dz = document.getElementById("kb-dropzone");
  const fi = document.getElementById("kb-file-input");
  dz.addEventListener("click", () => fi.click());
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", async (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files?.[0]) await uploadKbFile(e.dataTransfer.files[0]);
  });
  fi.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    e.target.value = "";
    await uploadKbFile(file);
  });

  document.getElementById("kb-search-input").addEventListener("input", (e) => {
    state.kbSearch = e.target.value;
    clearTimeout(_kbSearchTimer);
    _kbSearchTimer = setTimeout(async () => {
      await loadKB(true);
      const inp = document.getElementById("kb-search-input");
      if (inp) {
        inp.focus();
        inp.setSelectionRange(inp.value.length, inp.value.length);
      }
    }, 180);
  });

  document.getElementById("kb-run-update")?.addEventListener("click", async () => {
    try {
      const res = await api("/api/kb/update", { method: "POST", body: "{}" });
      toast(`Update finished: ${res.status}`, res.status === "rejected" ? "error" : "success");
      loadKB();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("kb-activate")?.addEventListener("click", async () => {
    try {
      const res = await api("/api/kb/activate", { method: "POST", body: "{}" });
      toast(`Activated ${res.version_id}`, "success");
      loadKB();
    } catch (err) {
      toast(err.message, "warning");
    }
  });

  document.getElementById("kb-rollback")?.addEventListener("click", async () => {
    if (!await confirmDialog("Rollback Knowledge Base", "Roll back to the previous known-good version?")) return;
    try {
      const res = await api("/api/kb/rollback", { method: "POST", body: "{}" });
      toast(`Rolled back to ${res.version_id}`, "warning");
      loadKB();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  body.querySelectorAll("[data-del-doc]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const docId = btn.dataset.delDoc;
      if (!await confirmDialog("Delete Document", `Remove ${docId} from Knowledge Base?`)) return;
      try {
        await api(`/api/kb/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
        toast(`Deleted ${docId}`, "info");
        loadKB();
      } catch (err) {
        toast(err.message, "error");
      }
    });
  });

  body.querySelectorAll("[data-rb-ver]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const vid = btn.dataset.rbVer;
      if (!await confirmDialog("Restore Version", `Roll back active KB to ${vid}?`)) return;
      try {
        await api("/api/kb/rollback", { method: "POST", body: JSON.stringify({ target_version_id: vid }) });
        toast(`Restored ${vid}`, "success");
        loadKB();
      } catch (err) {
        toast(err.message, "error");
      }
    });
  });
}

async function uploadKbFile(file) {
  try {
    const buf = await file.arrayBuffer();
    const b64 = arrayBufferToBase64(buf);
    const res = await api("/api/kb/upload", {
      method: "POST",
      body: JSON.stringify({ filename: file.name, content: b64, is_base64: true, auto_update: true }),
    });
    const st = res.update_outcome?.status || "uploaded";
    toast(`${file.name}: ${st}`, st === "rejected" || st === "failed_retry_scheduled" ? "warning" : "success");
    loadKB();
  } catch (err) {
    toast(err.message, "error");
  }
}

/* ---------- 5. AI ANALYTICS ---------- */
async function loadAnalytics() {
  const body = document.getElementById("workspace-body");
  body.innerHTML = renderSkeleton(6);
  try {
    const data = await api("/api/analytics");
    state.analytics = data;
    if (state.view !== "analytics") return;
    renderAnalytics(data);
  } catch (err) {
    body.innerHTML = `<div class="inline-error">${esc(err.message)}</div>`;
  }
}

function renderAnalytics(a) {
  const body = document.getElementById("workspace-body");
  const totalSent = Math.max(1, Object.values(a.sentiment_breakdown || {}).reduce((acc, v) => acc + v, 0));
  body.innerHTML = `
    <div style="display:flex;justify-content:flex-end;gap:8px;margin-bottom:12px">
      <button id="an-export-csv" class="btn btn-secondary btn-sm" type="button">Export CSV</button>
      <button id="an-export-json" class="btn btn-secondary btn-sm" type="button">Export JSON</button>
    </div>
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Total Conversations</div><div class="kpi-value">${a.total_conversations}</div></div>
      <div class="kpi-card"><div class="kpi-label">AI Resolution Rate</div><div class="kpi-value">${fmtPct(a.ai_resolution_rate)}</div></div>
      <div class="kpi-card"><div class="kpi-label">Escalation Rate</div><div class="kpi-value">${fmtPct(a.escalation_rate)}</div></div>
      <div class="kpi-card"><div class="kpi-label">Avg / P95 Latency</div><div class="kpi-value">${fmtMs(a.avg_response_time_ms)}</div><div class="kpi-meta">P95: ${fmtMs(a.p95_response_time_ms)}</div></div>
      <div class="kpi-card"><div class="kpi-label">CSAT Score</div><div class="kpi-value">${a.csat_score !== null ? `${a.csat_score} / 5` : "N/A"}</div><div class="kpi-meta">${a.csat_count} ratings</div></div>
    </div>

    <div class="panel-grid-equal">
      <div class="card">
        <div class="card-header"><h2 class="card-title">Conversations Over Time</h2></div>
        <div class="card-body">${renderActivityChart(a.conversations_over_time, "date")}</div>
      </div>
      <div class="card">
        <div class="card-header"><h2 class="card-title">Peak Conversation Hours (24h)</h2></div>
        <div class="card-body">${renderPeakHoursChart(a.peak_hours)}</div>
      </div>
    </div>

    <div class="panel-grid-equal">
      <div class="card">
        <div class="card-header"><h2 class="card-title">Common Customer Intents &amp; Sentiment</h2></div>
        <div class="card-body form-stack">
          ${
            a.top_intents.length
              ? a.top_intents.map((it) => `<div class="kv-row"><span class="kv-key">${esc(it.intent)}</span><span class="kv-val tabular">${it.count}</span></div>`).join("")
              : `<p class="muted-xs">No classified intents recorded yet.</p>`
          }
          <div style="border-top:1px solid var(--border-hairline);padding-top:10px" class="form-stack">
            ${Object.entries(a.sentiment_breakdown || {})
              .map(([k, v]) => {
                const pct = Math.round((v / totalSent) * 100);
                return `<div><div class="kv-row" style="margin-bottom:4px"><span>${sentimentPill(k)}</span><span class="tabular muted-xs">${v} (${pct}%)</span></div><div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div></div>`;
              })
              .join("")}
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-header"><h2 class="card-title">Frequently Asked Questions</h2></div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Customer Question</th><th>Count</th></tr></thead>
            <tbody>
              ${
                a.frequently_asked_questions.length
                  ? a.frequently_asked_questions.map((f) => `<tr><td>${esc(f.question)}</td><td class="tabular">${f.count}</td></tr>`).join("")
                  : `<tr><td colspan="2" class="muted" style="text-align:center;padding:24px">No questions recorded yet.</td></tr>`
              }
            </tbody>
          </table>
        </div>
      </div>
    </div>
  `;

  document.getElementById("an-export-csv")?.addEventListener("click", () => {
    if (state.auth?.token) {
      window.open(`/api/analytics/export?format=csv&token=${encodeURIComponent(state.auth.token)}`, "_blank");
    }
  });
  document.getElementById("an-export-json")?.addEventListener("click", () => {
    if (state.auth?.token) {
      window.open(`/api/analytics/export?format=json&token=${encodeURIComponent(state.auth.token)}`, "_blank");
    }
  });
}

/* ---------- 6. BOT CONFIGURATION ---------- */
async function loadConfig() {
  const body = document.getElementById("workspace-body");
  body.innerHTML = renderSkeleton(6);
  try {
    const data = await api("/api/config");
    state.configData = data;
    if (state.view !== "config") return;
    renderConfig(data);
  } catch (err) {
    body.innerHTML = `<div class="inline-error">${esc(err.message)}</div>`;
  }
}

function renderConfig(cfg) {
  const bp = cfg.bot_profile;
  const pc = cfg.pipeline_config;
  const sla = cfg.sla_policy;
  const bh = cfg.business_hours;
  const gem = cfg.gemini || { enabled: false, provider: "gemini", model: "gemini-2.0-flash", key_hint: "" };
  const body = document.getElementById("workspace-body");
  body.innerHTML = `
    <form id="bot-config-form" class="form-stack">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">Google Gemini AI Integration</h2>
          ${gem.enabled ? `<span class="pill pill-success">Active · ${esc(gem.model)} (${esc(gem.key_hint)})</span>` : `<span class="pill pill-neutral">Offline Grounded Mode</span>`}
        </div>
        <div class="card-body form-grid">
          <div class="field">
            <label>Gemini Model</label>
            <select id="cfg-gem-model">
              ${["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro", "gemini-pro"]
                .map((m) => `<option value="${m}" ${gem.model === m ? "selected" : ""}>${m}</option>`)
                .join("")}
            </select>
          </div>
          <div class="field">
            <label>Gemini API Key (GEMINI_API_KEY / GOOGLE_API_KEY)</label>
            <input id="cfg-gem-key" type="password" autocomplete="off" placeholder="${gem.enabled ? `Configured (${esc(gem.key_hint)}) — leave blank to keep` : "Paste AIza... key or set GEMINI_API_KEY env var"}" />
          </div>
          <div class="muted-xs" style="grid-column:1/-1">When enabled, Gemini enhances query comprehension, natural grounded answers, and Vision OCR for uploaded images while all outputs stay claim-verified and PII-masked.</div>
        </div>
      </div>

      <div class="card">
        <div class="card-header"><h2 class="card-title">Bot Identity &amp; Fallback Behavior</h2></div>
        <div class="card-body form-grid">
          <div class="field"><label>Bot Name</label><input id="cfg-bot-name" type="text" value="${esc(bp.bot_name)}" /></div>
          <div class="field"><label>Subtitle</label><input id="cfg-bot-sub" type="text" value="${esc(bp.bot_subtitle)}" /></div>
          <div class="field"><label>Prefer RAG When Docs Loaded</label><select id="cfg-prefer-rag"><option value="true" ${bp.prefer_rag_when_available ? "selected" : ""}>Enabled</option><option value="false" ${!bp.prefer_rag_when_available ? "selected" : ""}>Disabled</option></select></div>
          <div class="field" style="grid-column:1/-1"><label>Welcome Message</label><input id="cfg-welcome" type="text" value="${esc(bp.welcome_message)}" /></div>
          <div class="field" style="grid-column:1/-1"><label>Escalation Fallback Message</label><input id="cfg-fallback" type="text" value="${esc(bp.escalation_fallback_message)}" /></div>
        </div>
      </div>

      <div class="card">
        <div class="card-header"><h2 class="card-title">Knowledge Base, Thresholds &amp; Multilingual Sessions</h2></div>
        <div class="card-body form-grid">
          <div class="field"><label>Confidence Escalation Threshold</label><input id="cfg-conf" type="number" step="0.05" min="0" max="1" value="${pc.confidence_escalation_threshold}" /></div>
          <div class="field"><label>Min Quality Accuracy</label><input id="cfg-acc" type="number" step="0.05" min="0" max="1" value="${pc.min_accuracy}" /></div>
          <div class="field"><label>Min Quality Grounding</label><input id="cfg-grd" type="number" step="0.05" min="0" max="1" value="${pc.min_grounding}" /></div>
          <div class="field"><label>Supported Languages (comma-separated)</label><input id="cfg-langs" type="text" value="${esc(pc.supported_languages.join(", "))}" /></div>
          <div class="field"><label>Session Inactivity Timeout (min)</label><input id="cfg-inact" type="number" min="1" value="${pc.session_inactivity_timeout_minutes}" /></div>
          <div class="field"><label>Summary Retention (hours)</label><input id="cfg-sum-ret" type="number" min="1" value="${pc.session_summary_retention_hours}" /></div>
          <div class="field"><label>Schedule Time (UTC HH:MM)</label><input id="cfg-sched" type="text" value="${esc(pc.schedule_time_utc)}" /></div>
          <div class="field"><label>Maintenance Start (UTC)</label><input id="cfg-mw-start" type="text" value="${esc(pc.maintenance_window_start_utc)}" /></div>
          <div class="field"><label>Maintenance End (UTC)</label><input id="cfg-mw-end" type="text" value="${esc(pc.maintenance_window_end_utc)}" /></div>
        </div>
      </div>

      <div class="card">
        <div class="card-header"><h2 class="card-title">SLA &amp; Business Hours Rules</h2></div>
        <div class="card-body form-grid">
          <div class="field"><label>Business Start (UTC)</label><input id="cfg-bh-start" type="text" value="${esc(bh.start_hhmm)}" /></div>
          <div class="field"><label>Business End (UTC)</label><input id="cfg-bh-end" type="text" value="${esc(bh.end_hhmm)}" /></div>
          <div class="field"><label>Holidays (YYYY-MM-DD, comma-sep)</label><input id="cfg-holidays" type="text" value="${esc((bh.holidays || []).join(", "))}" /></div>
          <div class="field"><label>P1 SLA (min)</label><input id="cfg-sla-p1" type="number" min="1" value="${sla.allowed_minutes_by_priority.P1}" /></div>
          <div class="field"><label>P2 SLA (min)</label><input id="cfg-sla-p2" type="number" min="1" value="${sla.allowed_minutes_by_priority.P2}" /></div>
          <div class="field"><label>P3 SLA (min)</label><input id="cfg-sla-p3" type="number" min="1" value="${sla.allowed_minutes_by_priority.P3}" /></div>
        </div>
      </div>

      <div style="display:flex;justify-content:flex-end">
        <button type="submit" class="btn btn-primary">Save Configuration</button>
      </div>
    </form>
  `;

  document.getElementById("bot-config-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const langs = document.getElementById("cfg-langs").value.split(",").map((s) => s.trim()).filter(Boolean);
      const holidays = document.getElementById("cfg-holidays").value.split(",").map((s) => s.trim()).filter(Boolean);
      await api("/api/config", {
        method: "PATCH",
        body: JSON.stringify({
          bot_profile: {
            bot_name: document.getElementById("cfg-bot-name").value.trim(),
            bot_subtitle: document.getElementById("cfg-bot-sub").value.trim(),
            prefer_rag_when_available: document.getElementById("cfg-prefer-rag").value === "true",
            welcome_message: document.getElementById("cfg-welcome").value.trim(),
            escalation_fallback_message: document.getElementById("cfg-fallback").value.trim(),
          },
          gemini: {
            provider: "gemini",
            model: document.getElementById("cfg-gem-model").value,
            api_key: document.getElementById("cfg-gem-key").value.trim(),
          },
          pipeline_config: {
            confidence_escalation_threshold: Number(document.getElementById("cfg-conf").value),
            min_accuracy: Number(document.getElementById("cfg-acc").value),
            min_grounding: Number(document.getElementById("cfg-grd").value),
            supported_languages: langs,
            session_inactivity_timeout_minutes: Number(document.getElementById("cfg-inact").value),
            session_summary_retention_hours: Number(document.getElementById("cfg-sum-ret").value),
            schedule_time_utc: document.getElementById("cfg-sched").value.trim(),
            maintenance_window_start_utc: document.getElementById("cfg-mw-start").value.trim(),
            maintenance_window_end_utc: document.getElementById("cfg-mw-end").value.trim(),
          },
          business_hours: {
            start_hhmm: document.getElementById("cfg-bh-start").value.trim(),
            end_hhmm: document.getElementById("cfg-bh-end").value.trim(),
            holidays,
          },
          sla_policy: {
            ...sla,
            allowed_minutes_by_priority: {
              ...sla.allowed_minutes_by_priority,
              P1: Number(document.getElementById("cfg-sla-p1").value),
              P2: Number(document.getElementById("cfg-sla-p2").value),
              P3: Number(document.getElementById("cfg-sla-p3").value),
            },
          },
        }),
      });
      toast("Configuration saved and active SLAs re-evaluated", "success");
      loadConfig();
    } catch (err) {
      toast(err.message, "error");
    }
  });
}

/* ---------- 7. SETTINGS ---------- */
async function loadSettings() {
  const body = document.getElementById("workspace-body");
  body.innerHTML = renderSkeleton(6);
  try {
    const [health, agents, audit, users] = await Promise.all([
      api("/api/health").catch(() => null),
      api("/api/agents").catch(() => []),
      api("/api/audit?limit=30").catch(() => []),
      api("/api/users").catch(() => []),
    ]);
    state.settingsData = { health, agents, audit, users };
    if (state.view !== "settings") return;
    renderSettings();
  } catch (err) {
    body.innerHTML = `<div class="inline-error">${esc(err.message)}</div>`;
  }
}

function renderSettings() {
  const { health, agents, audit, users } = state.settingsData;
  const body = document.getElementById("workspace-body");
  body.innerHTML = `
    <div class="panel-grid-equal">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">System Health &amp; Operations</h2>
          <div style="display:flex;gap:6px">
            ${hasPerm("run_health_check") ? `<button id="set-run-health" class="btn btn-secondary btn-sm" type="button">Health Check</button>` : ""}
            ${hasPerm("activate") ? `<button id="set-run-tick" class="btn btn-primary btn-sm" type="button">Run Scheduler Tick</button>` : ""}
          </div>
        </div>
        <div class="card-body kv-list">
          <div class="kv-row"><span class="kv-key">Health Status</span><span class="kv-val">${health ? (health.healthy ? statusPill("resolved") : statusPill("escalated")) : "--"}</span></div>
          <div class="kv-row"><span class="kv-key">Active Version</span><span class="kv-val mono">${esc(health?.active_version_id || "none")}</span></div>
          <div class="kv-row"><span class="kv-key">Checked At</span><span class="kv-val">${fmtDateTime(health?.checked_at)}</span></div>
          <div class="kv-row"><span class="kv-key">Recent Error Rate</span><span class="kv-val tabular">${health?.details?.recent_error_rate ?? 0}</span></div>
        </div>
      </div>

      <div class="card">
        <div class="card-header"><h2 class="card-title">${hasPerm("configure") ? "RBAC Principals &amp; Support Agents" : "Support Agents"}</h2></div>
        <div class="card-body form-stack">
          ${
            hasPerm("configure")
              ? `<div>
            <strong style="font-size:12px">Registered Users (${users.length})</strong>
            <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px">
              ${users.map((u) => `<span class="pill pill-neutral">${esc(u.user_id)} (${esc(u.role)})</span>`).join("")}
            </div>
          </div>`
              : ""
          }
          <div style="${hasPerm("configure") ? "border-top:1px solid var(--border-hairline);padding-top:10px" : ""}">
            <strong style="font-size:12px">Support Agents (${agents.length})</strong>
            <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px">
              ${agents.map((a) => `<span class="pill ${a.available ? "pill-success" : "pill-warning"}">${esc(a.name)} [${esc((a.skills || []).join(","))}]</span>`).join("") || `<span class="muted-xs">No support agents registered yet.</span>`}
            </div>
          </div>
        </div>
      </div>
    </div>

    ${
      hasPerm("view_audit")
        ? `
    <div class="card">
      <div class="card-header"><h2 class="card-title">Audit Log (Masked)</h2><span class="muted-xs">Latest 30 events</span></div>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>Timestamp</th><th>Event</th><th>Actor</th><th>Outcome</th><th>Details</th></tr></thead>
          <tbody>
            ${
              audit.length
                ? [...audit]
                    .reverse()
                    .map(
                      (ev) => `
                <tr>
                  <td class="muted-xs">${fmtDateTime(ev.timestamp)}</td>
                  <td class="mono">${esc(ev.event_type)}</td>
                  <td>${esc(ev.actor)}</td>
                  <td>${statusPill(ev.outcome)}</td>
                  <td class="mono muted-xs">${esc(JSON.stringify(ev.details || {}))}</td>
                </tr>`
                    )
                    .join("")
                : `<tr><td colspan="5" class="muted" style="text-align:center;padding:20px">No audit events recorded.</td></tr>`
            }
          </tbody>
        </table>
      </div>
    </div>`
        : ""
    }
  `;

  document.getElementById("set-run-health")?.addEventListener("click", async () => {
    try {
      const h = await api("/api/health");
      toast(`Health check: ${h.healthy ? "Healthy" : "Unhealthy"}`, h.healthy ? "success" : "error");
      loadSettings();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("set-run-tick")?.addEventListener("click", async () => {
    try {
      await api("/api/tick", { method: "POST", body: "{}" });
      toast("Scheduler tick executed", "success");
      loadSettings();
    } catch (err) {
      toast(err.message, "error");
    }
  });
}

/* ---------- Bootstrap & Global Event Wiring ---------- */
async function init() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => setView(btn.dataset.view));
  });

  document.getElementById("mobile-menu-btn").addEventListener("click", () => {
    document.getElementById("sidebar").classList.add("open");
  });
  document.getElementById("mobile-close-btn").addEventListener("click", () => {
    document.getElementById("sidebar").classList.remove("open");
  });

  applyTheme(getActiveTheme());
  document.getElementById("theme-toggle-btn")?.addEventListener("click", toggleTheme);
  document.getElementById("refresh-btn").addEventListener("click", () => setView(state.view));
  document.getElementById("sidebar-new-chat-btn").addEventListener("click", () => {
    state.askConvId = null;
    state.askPendingFile = null;
    setView("chat");
  });
  document.getElementById("new-chat-shortcut-btn").addEventListener("click", () => {
    state.askConvId = null;
    state.askPendingFile = null;
    setView("chat");
  });
  document.getElementById("switch-user-btn").addEventListener("click", () => showAuthModal(true));
  document.getElementById("auth-cancel-btn").addEventListener("click", () => {
    document.getElementById("auth-modal").classList.add("hidden");
  });
  document.getElementById("detail-modal-close").addEventListener("click", () => {
    document.getElementById("detail-modal").classList.add("hidden");
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      document.getElementById("detail-modal").classList.add("hidden");
      if (!document.getElementById("auth-cancel-btn").classList.contains("hidden")) {
        document.getElementById("auth-modal").classList.add("hidden");
      }
    }
  });

  document.querySelectorAll("[data-demo-user]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("auth-user-id").value = btn.dataset.demoUser;
      document.getElementById("auth-token").value = btn.dataset.demoToken;
    });
  });

  document.getElementById("auth-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const user_id = document.getElementById("auth-user-id").value.trim();
    const token = document.getElementById("auth-token").value;
    const errEl = document.getElementById("auth-error");
    errEl.classList.add("hidden");
    try {
      const res = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id, token }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Sign in failed");
      saveAuth(data);
      state.askConvId = null;
      state.selectedConvId = null;
      state.selectedConvDetail = null;
      state.conversations = [];
      document.getElementById("auth-modal").classList.add("hidden");
      toast(`Signed in as ${data.user_id} (${data.role})`, "success");
      connectSSE();
      refreshKbPill();
      setView(defaultViewForCurrentRole());
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    }
  });

  const saved = sessionStorage.getItem("rudra_auth");
  if (saved) {
    try {
      saveAuth(JSON.parse(saved));
      await api("/api/auth/me");
      connectSSE();
      refreshKbPill();
      setView(defaultViewForCurrentRole());
      return;
    } catch {
      state.auth = null;
      sessionStorage.removeItem("rudra_auth");
    }
  }

  // Zero-friction automatic sign-in in local demo mode (defaults to clean Customer Portal)
  try {
    const modeRes = await fetch("/api/auth/mode");
    const modeData = await modeRes.json();
    if (modeData.demo_available) {
      const demoRes = await fetch("/api/auth/demo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: "customer" }),
      });
      if (demoRes.ok) {
        const demoAuth = await demoRes.json();
        saveAuth(demoAuth);
        connectSSE();
        refreshKbPill();
        setView(defaultViewForCurrentRole());
        return;
      }
    }
  } catch {
    // fallback to Sign-In modal
  }

  updateUserCard();
  showAuthModal(false);
}

init();
