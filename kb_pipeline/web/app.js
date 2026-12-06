/* Rudra — Enterprise AI Customer Service Platform | Modular Entry Point */

import {
  DEFAULT_VIEW_BY_ROLE,
  ROLE_PORTAL_LABELS,
  ROLE_VIEWS,
  api,
  esc,
  hasPerm,
  state,
  toast,
  upsertConversationInList,
} from "./js/api.js";
import { loadCustomerPortal, refreshAskThreadOnly, renderCustomerPortal } from "./js/customer_portal.js";
import {
  fetchSelectedConversation,
  loadAnalytics,
  loadCustomers,
  loadHistory,
  loadLiveConversations,
  loadOverview,
  loadTickets,
  renderTimelineOnly,
} from "./js/org_dashboard.js";
import { loadAIAdmin, loadConfig, loadKB, loadSettings } from "./js/ai_admin.js";

const VIEW_META = {
  chat: ["Ask Rudra", "Real-time AI support, product search, order tracking, returns & human handoff"],
  overview: ["Overview", "Organization conversation KPIs, resolution rate, and guardrail health"],
  live: ["Live Conversations", "Real-time support queue, AI-to-human takeover, assignment & internal notes"],
  customers: ["Customers & Orders", "Customer 360 profiles, purchase history, tracking & returns"],
  tickets: ["Tickets & SLAs", "Structured support ticket queue, priority routing & SLA timers"],
  history: ["Conversation History", "Searchable transcripts, status filters, and resolution logs"],
  analytics: ["Analytics & Reports", "Trends, top intents, peak hours, and CSV/JSON exports"],
  kb: ["Knowledge Base", "Upload policies & product docs, run quality gates, and manage versions"],
  ai_admin: ["AI & Prompts", "System prompt versioning, retrieval config, token telemetry & model keys"],
  config: ["Orgs & Policy Config", "Tenant onboarding, return windows, refund limits & SLA rules"],
  settings: ["Security & Access", "RBAC principals, support agents, health checks & audit trail"],
};

function getActiveTheme() {
  return (
    document.documentElement.dataset.theme ||
    localStorage.getItem("rudra_theme") ||
    (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")
  );
}

function applyTheme(theme) {
  const clean = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = clean;
  try {
    localStorage.setItem("rudra_theme", clean);
  } catch {}
  const moon = document.getElementById("theme-icon-moon");
  const sun = document.getElementById("theme-icon-sun");
  const lbl = document.getElementById("theme-label");
  if (moon && sun && lbl) {
    moon.classList.toggle("hidden", clean === "dark");
    sun.classList.toggle("hidden", clean === "light");
    lbl.textContent = clean === "dark" ? "Light" : "Dark";
  }
}

function toggleTheme() {
  applyTheme(getActiveTheme() === "dark" ? "light" : "dark");
}

function allowedViewsForCurrentRole() {
  return ROLE_VIEWS[state.auth?.role || "chatbot_user"] || ["chat"];
}

function applyRoleVisibility() {
  const allowed = allowedViewsForCurrentRole();
  const role = state.auth?.role || "chatbot_user";
  const isCustomer = role === "chatbot_user";

  document.querySelectorAll(".nav-item[data-view]").forEach((btn) => {
    btn.classList.toggle("hidden", !allowed.includes(btn.dataset.view));
  });

  document.getElementById("ops-section-label")?.classList.toggle("hidden", isCustomer);
  const showPlatform = allowed.some((v) => ["kb", "ai_admin", "config", "settings"].includes(v));
  document.getElementById("platform-section-label")?.classList.toggle("hidden", !showPlatform);
  document.getElementById("kb-version-pill")?.classList.toggle("hidden", !hasPerm("view_metrics"));
  document.getElementById("refresh-btn")?.classList.toggle("hidden", isCustomer);

  const rolePill = document.getElementById("role-view-pill");
  if (rolePill) rolePill.textContent = ROLE_PORTAL_LABELS[role] || role;

  const orgPill = document.getElementById("org-scope-pill");
  if (orgPill) orgPill.textContent = state.auth?.org_id || "org-store";

  const orgSub = document.getElementById("brand-org-label");
  if (orgSub) orgSub.textContent = state.auth?.organization?.name || state.auth?.org_id || "ApexShop Commerce";
}

function saveAuth(auth) {
  state.auth = auth;
  localStorage.setItem("rudra_auth", JSON.stringify(auth));
  updateUserCard();
  applyRoleVisibility();
}

function updateUserCard() {
  const a = state.auth;
  const avatar = document.getElementById("user-avatar");
  const name = document.getElementById("user-name");
  const role = document.getElementById("user-role");
  if (!a) {
    avatar.textContent = "CU";
    name.textContent = "Not signed in";
    role.textContent = "Authentication required";
    return;
  }
  avatar.textContent = a.user_id.slice(0, 2).toUpperCase();
  name.textContent = a.user_id;
  role.textContent = `${ROLE_PORTAL_LABELS[a.role] || a.role} · ${a.org_id || "org-store"}`;
}

function showAuthModal(canCancel = true) {
  document.getElementById("auth-error").classList.add("hidden");
  document.getElementById("auth-cancel-btn").classList.toggle("hidden", !canCancel);
  document.getElementById("auth-modal").classList.remove("hidden");
}

function setSseStatus(status, label) {
  state.sseState = status;
  const dot = document.getElementById("sse-dot");
  const lbl = document.getElementById("sse-label");
  if (dot) dot.className = `status-dot ${status}`;
  if (lbl) lbl.textContent = label;
}

async function connectSSE() {
  if (!state.auth?.token) return;
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
  setSseStatus("connecting", "Connecting SSE...");

  let ticketUrl = `/api/events?token=${encodeURIComponent(state.auth.token)}`;
  try {
    const t = await api("/api/v1/auth/sse-ticket", { method: "POST", body: {}, skipAuthPrompt: true });
    if (t?.ticket) ticketUrl = `/api/events?ticket=${encodeURIComponent(t.ticket)}`;
  } catch {}

  const es = new EventSource(ticketUrl);
  state.eventSource = es;

  es.addEventListener("connected", () => setSseStatus("connected", "Live Stream Connected"));
  es.addEventListener("ai_typing", (e) => {
    const d = JSON.parse(e.data);
    state.typingByConv[d.conversation_id] = d.typing;
    if (state.view === "chat" && state.askConvId === d.conversation_id) refreshAskThreadOnly();
  });
  es.addEventListener("ai_stream_chunk", (e) => {
    const d = JSON.parse(e.data);
    const cur = state.streamingByConv[d.conversation_id];
    state.streamingByConv[d.conversation_id] =
      cur && cur.id === d.message_id ? { id: d.message_id, text: cur.text + d.chunk } : { id: d.message_id, text: d.chunk };
    if (state.view === "chat" && state.askConvId === d.conversation_id) refreshAskThreadOnly();
    if (state.view === "live" && state.selectedConvId === d.conversation_id) renderTimelineOnly();
  });
  es.addEventListener("conversation_updated", (e) => {
    const conv = JSON.parse(e.data);
    delete state.streamingByConv[conv.conversation_id];
    upsertConversationInList(conv);
    updateChromeBadges();
    if (state.view === "chat" && state.askConvId === conv.conversation_id) refreshAskThreadOnly();
    if (state.view === "live" && state.selectedConvId === conv.conversation_id) fetchSelectedConversation(conv.conversation_id);
    if (state.view === "overview") loadOverview(true);
  });
  es.addEventListener("agent_message", (e) => {
    const d = JSON.parse(e.data);
    if (d.conversation) upsertConversationInList(d.conversation);
    if (state.view === "chat" && state.askConvId === d.conversation_id) refreshAskThreadOnly();
    if (state.view === "live" && state.selectedConvId === d.conversation_id) fetchSelectedConversation(d.conversation_id);
  });
  es.addEventListener("escalation_triggered", (e) => {
    const d = JSON.parse(e.data);
    toast(`Escalated: ${d.reason || d.activated_condition}`, "warning");
    updateChromeBadges();
  });
  es.addEventListener("ticket_updated", () => {
    if (state.view === "tickets") loadTickets();
  });
  es.addEventListener("kb_status_changed", () => {
    refreshKbPill();
    if (state.view === "kb") loadKB(true);
  });
  es.onerror = () => {
    setSseStatus("disconnected", "Reconnecting SSE...");
    try {
      es.close();
    } catch {}
    if (state.eventSource === es) {
      state.eventSource = null;
      setTimeout(() => {
        if (state.auth?.token && !state.eventSource) connectSSE();
      }, 3000);
    }
  };
}

function updateLiveBadge() {
  const badge = document.getElementById("nav-live-badge");
  if (!badge) return;
  if (!allowedViewsForCurrentRole().includes("live")) {
    badge.classList.add("hidden");
    return;
  }
  const activeCount = state.conversations.filter((c) => c.status !== "resolved").length;
  badge.textContent = String(activeCount);
  badge.classList.toggle("hidden", activeCount === 0);
}

function renderRecentChatsSidebar() {
  const container = document.getElementById("sidebar-recent-chats");
  if (!container) return;
  const recent = state.conversations.slice(0, 8);
  if (!recent.length) {
    container.innerHTML = `<div class="muted-xs" style="padding:4px 10px">No chats yet</div>`;
    return;
  }
  const isOpsUser = (state.auth?.role || "chatbot_user") !== "chatbot_user";
  container.innerHTML = recent
    .map((c) => {
      const title = c.last_message_preview || c.conversation_id;
      const dotCls = c.status === "resolved" ? "resolved" : c.status === "escalated" ? "escalated" : "";
      const active =
        (state.view === "chat" && state.askConvId === c.conversation_id) ||
        (state.view === "live" && state.selectedConvId === c.conversation_id)
          ? "active"
          : "";
      const whoTag = isOpsUser && c.customer_id ? `<span class="recent-chat-who">${esc(c.customer_id.slice(0, 10))}</span>` : "";
      return `<button class="recent-chat-btn ${active}" data-recent-cid="${esc(c.conversation_id)}" type="button" title="${esc(title)}"><span class="recent-chat-dot ${dotCls}"></span><span class="recent-chat-title">${esc(title)}</span>${whoTag}</button>`;
    })
    .join("");
  container.querySelectorAll("[data-recent-cid]").forEach((btn) => {
    btn.onclick = () => {
      const cid = btn.dataset.recentCid;
      if (isOpsUser && state.view !== "chat") {
        state.selectedConvId = cid;
        setView("live");
      } else {
        state.askConvId = cid;
        state.customerTab = "assistant";
        setView("chat");
      }
    };
  });
}

function updateChromeBadges() {
  updateLiveBadge();
  renderRecentChatsSidebar();
}
window.__rudraUpdateChrome = updateChromeBadges;

async function syncSidebarConversations() {
  if (!state.auth?.token) return;
  try {
    const res = await api("/api/v1/conversations?page=1&page_size=10", { skipAuthPrompt: true });
    if (Array.isArray(res?.items)) {
      state.conversations = res.items;
      updateChromeBadges();
    }
  } catch {}
}

async function refreshKbPill() {
  const pill = document.getElementById("kb-version-pill");
  if (!pill || !hasPerm("view_metrics")) {
    pill?.classList.add("hidden");
    return;
  }
  pill.classList.remove("hidden");
  try {
    const st = await api("/api/v1/status", { skipAuthPrompt: true });
    pill.textContent = `KB: ${st.active_version_id || "none"}`;
  } catch {
    pill.textContent = "KB: --";
  }
}

export function setView(viewName) {
  const allowed = allowedViewsForCurrentRole();
  if (!allowed.includes(viewName)) {
    viewName = DEFAULT_VIEW_BY_ROLE[state.auth?.role || "chatbot_user"] || "chat";
  }
  state.view = viewName;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  const [title, sub] = VIEW_META[viewName] || ["Rudra", ""];
  document.getElementById("page-title").textContent = title;
  document.getElementById("page-subtitle").textContent = sub;
  document.getElementById("sidebar").classList.remove("open");

  const wsBody = document.getElementById("workspace-body");
  if (wsBody) {
    const isFullBleed = viewName === "live" || (viewName === "chat" && state.customerTab === "assistant");
    wsBody.classList.toggle("full-bleed", isFullBleed);
  }

  if (viewName === "chat") loadCustomerPortal(updateChromeBadges);
  else if (viewName === "overview") loadOverview();
  else if (viewName === "live") loadLiveConversations();
  else if (viewName === "customers") loadCustomers();
  else if (viewName === "tickets") loadTickets();
  else if (viewName === "history") loadHistory();
  else if (viewName === "analytics") loadAnalytics();
  else if (viewName === "kb") loadKB();
  else if (viewName === "ai_admin") loadAIAdmin();
  else if (viewName === "config") loadConfig();
  else if (viewName === "settings") loadSettings();
}
window.__rudraSetView = setView;

async function init() {
  applyTheme(getActiveTheme());
  document.getElementById("theme-toggle-btn")?.addEventListener("click", toggleTheme);

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => setView(btn.dataset.view));
  });
  document.getElementById("refresh-btn")?.addEventListener("click", () => setView(state.view));
  const startNewChat = () => {
    state.askConvId = null;
    state.askPendingFile = null;
    state.customerTab = "assistant";
    setView("chat");
  };
  document.getElementById("sidebar-new-chat-btn")?.addEventListener("click", startNewChat);
  document.getElementById("new-chat-shortcut-btn")?.addEventListener("click", startNewChat);
  document.getElementById("switch-user-btn")?.addEventListener("click", () => showAuthModal(true));
  document.getElementById("mobile-menu-btn")?.addEventListener("click", () => document.getElementById("sidebar").classList.add("open"));
  document.getElementById("mobile-close-btn")?.addEventListener("click", () => document.getElementById("sidebar").classList.remove("open"));
  document.getElementById("detail-modal-close")?.addEventListener("click", () => document.getElementById("detail-modal").classList.add("hidden"));
  document.getElementById("auth-cancel-btn")?.addEventListener("click", () => document.getElementById("auth-modal").classList.add("hidden"));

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
    const org_id = document.getElementById("auth-org-id")?.value || "org-store";
    const errBox = document.getElementById("auth-error");
    errBox.classList.add("hidden");
    try {
      const auth = await api("/api/v1/auth/login", {
        method: "POST",
        body: { user_id, token, org_id },
        skipAuthPrompt: true,
      });
      state.conversations = [];
      state.askConvId = null;
      state.selectedConvId = null;
      state.selectedConvDetail = null;
      saveAuth(auth);
      document.getElementById("auth-modal").classList.add("hidden");
      toast(`Signed in as ${auth.user_id} (${auth.org_id})`, "success");
      await connectSSE();
      await refreshKbPill();
      await syncSidebarConversations();
      setView(DEFAULT_VIEW_BY_ROLE[auth.role] || "chat");
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    }
  });

  const saved = localStorage.getItem("rudra_auth");
  if (saved) {
    try {
      const parsed = JSON.parse(saved);
      const me = await api("/api/v1/auth/me", {
        headers: { Authorization: `Bearer ${parsed.token}` },
        skipAuthPrompt: true,
      });
      saveAuth({ ...parsed, ...me });
      await connectSSE();
      await refreshKbPill();
      await syncSidebarConversations();
      setView(DEFAULT_VIEW_BY_ROLE[me.role] || "chat");
      return;
    } catch {
      localStorage.removeItem("rudra_auth");
    }
  }

  try {
    const mode = await api("/api/auth/mode", { skipAuthPrompt: true });
    if (mode.demo_available) {
      const demo = await api("/api/v1/auth/demo", {
        method: "POST",
        body: { user_id: "customer", org_id: "org-store" },
        skipAuthPrompt: true,
      });
      saveAuth(demo);
      await connectSSE();
      await refreshKbPill();
      await syncSidebarConversations();
      setView("chat");
      return;
    }
  } catch {}

  showAuthModal(false);
}

init();
