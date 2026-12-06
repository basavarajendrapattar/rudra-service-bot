/* Shared application state, REST client, single-use SSE ticket client, UI utilities & chart helpers */

export const state = {
  view: "chat",
  customerTab: "assistant", // "assistant" | "orders" | "catalog" | "tickets"
  auth: null, // { token, user_id, org_id, organization, role, permissions }
  eventSource: null,
  sseState: "connecting",

  // Customer Portal state
  askConvId: null,
  askPendingFile: null,
  askSending: false,
  customerOrders: [],
  ordersFilter: "all",
  ordersQuery: "",
  showQuickQuestionsDrawer: false,
  prefillTicketOrderId: "",
  catalogProducts: [],
  catalogQuery: "",
  customerTickets: [],
  lastToolCardsByConv: {},

  // Operations & Admin state
  conversations: [],
  selectedConvId: null,
  selectedConvDetail: null,
  liveFilter: "all",
  liveSearch: "",
  composerMode: "agent",
  typingByConv: {},
  streamingByConv: {},

  customersList: [],
  customerSearch: "",
  ticketsList: [],
  ticketFilter: "all",
  agentsList: [],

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

  overview: null,
  analytics: null,
  kb: null,
  kbSearch: "",
  configData: null,
  orgsList: [],
  aiPromptsData: null,
  aiTelemetry: null,
  settingsData: { users: [], agents: [], audit: [], health: null },
};

export const ROLE_VIEWS = {
  chatbot_user: ["chat"],
  viewer: ["chat", "overview", "live", "customers", "tickets", "history", "analytics"],
  editor: ["chat", "overview", "kb", "analytics"],
  operator: ["chat", "overview", "live", "customers", "tickets", "history", "kb", "analytics", "settings"],
  admin: ["chat", "overview", "live", "customers", "tickets", "history", "analytics", "kb", "ai_admin", "config", "settings"],
};

export const DEFAULT_VIEW_BY_ROLE = {
  chatbot_user: "chat",
  viewer: "overview",
  editor: "kb",
  operator: "live",
  admin: "overview",
};

export const ROLE_PORTAL_LABELS = {
  chatbot_user: "Customer Portal",
  viewer: "Read-Only Analyst",
  editor: "KB Editor",
  operator: "Support Operator",
  admin: "Platform Admin",
};

export function hasPerm(perm) {
  return Boolean(state.auth?.permissions?.includes(perm));
}

export function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function arrayBufferToBase64(buf) {
  const bytes = new Uint8Array(buf);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 8192) {
    bin += String.fromCharCode(...bytes.subarray(i, i + 8192));
  }
  return btoa(bin);
}

export function fmtTime(iso) {
  if (!iso) return "";
  try {
    return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch {
    return iso;
  }
}

export function fmtDateTime(iso) {
  if (!iso) return "--";
  try {
    return new Date(iso).toLocaleString([], {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

export function fmtPct(ratio) {
  if (ratio === null || ratio === undefined) return "--";
  return `${(ratio * 100).toFixed(1)}%`;
}

export function fmtMs(ms) {
  if (ms === null || ms === undefined || ms === 0) return "--";
  return `${Number(ms).toFixed(1)} ms`;
}

export function toast(message, type = "info") {
  const container = document.getElementById("toast-container");
  if (!container) return;
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.innerHTML = `<span>${esc(message)}</span>`;
  container.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

export function confirmDialog(title, message) {
  return new Promise((resolve) => {
    const modal = document.getElementById("confirm-modal");
    document.getElementById("confirm-title").textContent = title;
    document.getElementById("confirm-message").textContent = message;
    modal.classList.remove("hidden");

    const cancelBtn = document.getElementById("confirm-cancel");
    const okBtn = document.getElementById("confirm-ok");
    const cleanup = (res) => {
      modal.classList.add("hidden");
      cancelBtn.onclick = null;
      okBtn.onclick = null;
      resolve(res);
    };
    cancelBtn.onclick = () => cleanup(false);
    okBtn.onclick = () => cleanup(true);
  });
}

export function openDetailModal(title, subtitle, bodyHtml) {
  document.getElementById("detail-modal-title").textContent = title;
  document.getElementById("detail-modal-sub").textContent = subtitle || "";
  document.getElementById("detail-modal-body").innerHTML = bodyHtml;
  document.getElementById("detail-modal").classList.remove("hidden");
}

export function statusPill(status) {
  const s = (status || "active").toLowerCase();
  const map = {
    active: "pill-success",
    open: "pill-accent",
    processing: "pill-accent",
    shipped: "pill-accent",
    in_transit: "pill-accent",
    assigned: "pill-accent",
    resolved: "pill-neutral",
    delivered: "pill-success",
    approved: "pill-success",
    refunded: "pill-neutral",
    cancelled: "pill-neutral",
    escalated: "pill-warning",
    pending_agent_review: "pill-warning",
    pending_exception_review: "pill-warning",
    rejected_policy: "pill-danger",
    breached: "pill-danger",
    queued_after_hours: "pill-warning",
  };
  return `<span class="pill ${map[s] || "pill-neutral"}">${esc(s.replace(/_/g, " "))}</span>`;
}

export function sentimentPill(sentiment) {
  const s = (sentiment || "neutral").toLowerCase();
  const map = {
    positive: "pill-success",
    neutral: "pill-neutral",
    negative: "pill-warning",
    frustrated: "pill-danger",
    urgent: "pill-danger",
    sarcastic: "pill-warning",
  };
  return `<span class="pill ${map[s] || "pill-neutral"}">${esc(s)}</span>`;
}

export function prettyDocLabel(rawDoc) {
  if (!rawDoc) return "Support Policy";
  const base = rawDoc.split("#")[0].replace(/\.[^.]+$/, "");
  if (base === "training_faq_dataset") return "Course FAQ";
  return base.replace(/[_-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function formatPrettyReplyHtml(rawText) {
  if (!rawText) return "";
  let text = String(rawText).trim();
  const sources = [];
  text = text.replace(/\[Source:\s*([^\]]+)\]/gi, (_, src) => {
    const clean = src.split("(")[0].trim();
    const label = prettyDocLabel(clean);
    if (!sources.includes(label)) sources.push(label);
    return "";
  });
  text = text.replace(/\s*\n?---+\s*\n?/g, "\n").trim();

  const lines = text.split("\n");
  const blocks = [];
  let listItems = [];
  const flushList = () => {
    if (listItems.length) {
      blocks.push(`<ul class="msg-list">${listItems.join("")}</ul>`);
      listItems = [];
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      flushList();
      continue;
    }
    const bulletMatch = line.match(/^[-•*]\s+(.+)$/);
    if (bulletMatch) {
      listItems.push(`<li>${inlineRichFormat(bulletMatch[1])}</li>`);
    } else {
      flushList();
      blocks.push(`<p class="msg-para">${inlineRichFormat(line)}</p>`);
    }
  }
  flushList();

  let html = blocks.join("");
  if (sources.length) {
    html += `<div class="msg-sources"><span class="msg-sources-lbl">Verified Source:</span> ${sources
      .map((s) => `<span class="pill pill-neutral">${esc(s)}</span>`)
      .join(" ")}</div>`;
  }
  return html;
}

function inlineRichFormat(txt) {
  let safe = esc(txt);
  safe = safe.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");
  safe = safe.replace(
    /(https?:\/\/[^\s<]+[^<.,:;"')\]\s])/g,
    '<a href="$1" target="_blank" rel="noopener noreferrer">$1</a>'
  );
  return safe;
}

export function renderToolCardsHtml(cards) {
  if (!cards || !cards.length) return "";
  const rendered = cards.map((card) => {
    const d = card.data || {};
    if (card.type === "product") {
      return `<div class="tool-card">
        <div class="tool-card-head">
          <span>${esc(d.name)}</span>
          <span class="pill ${d.stock_qty > 0 ? "pill-success" : "pill-warning"}">${d.stock_qty > 0 ? "In stock" : "Out of stock"}</span>
        </div>
        <div class="muted-xs">SKU: <code>${esc(d.sku)}</code> · Category: ${esc(d.category)}</div>
        <div style="margin-top:4px;font-weight:600">$${Number(d.price || 0).toFixed(2)} ${esc(d.currency || "USD")}</div>
      </div>`;
    }
    if (card.type === "order") {
      const itemsHtml = (d.items || [])
        .map(
          (it) =>
            `<div class="order-card-mini-item"><span>${Number(it.qty || 1)}x ${esc(it.name || it.sku)} <code>${esc(it.sku || "")}</code></span><span>$${(Number(it.unit_price || 0) * Number(it.qty || 1)).toFixed(2)}</span></div>`
        )
        .join("");
      const discHtml = Number(d.discount || 0) > 0 ? ` · Discount: -$${Number(d.discount).toFixed(2)}` : "";
      const shipFeeTxt = Number(d.shipping_fee || 0) > 0 ? `$${Number(d.shipping_fee).toFixed(2)}` : "Free";
      return `<div class="tool-card">
        <div class="tool-card-head">
          <span>Order ${esc(d.order_id)}</span>
          ${statusPill(d.status)}
        </div>
        ${itemsHtml ? `<div class="order-card-mini-list">${itemsHtml}</div>` : ""}
        <div class="muted-xs" style="margin-top:4px">Total: <strong>${esc(d.currency || "USD")} ${Number(d.total_amount || 0).toFixed(2)}</strong>${discHtml} · Shipping: ${shipFeeTxt}</div>
        <div class="muted-xs">Payment: ${esc(d.payment_method_masked || "Card")} (${esc(d.payment_status || "paid")})${d.shipping_address_masked ? ` · Ship to: ${esc(d.shipping_address_masked)}` : ""}</div>
      </div>`;
    }
    if (card.type === "shipment") {
      const evHtml = (d.events || [])
        .slice(-3)
        .map((e) => `<div><strong>${esc(e.time)}</strong> · ${esc(e.location)} — ${esc(e.description)}</div>`)
        .join("");
      return `<div class="tool-card">
        <div class="tool-card-head">
          <span>${esc(d.carrier)} · ${esc(d.tracking_number)}</span>
          ${statusPill(d.status)}
        </div>
        <div class="muted-xs">${d.estimated_delivery ? `Est. Delivery: ${esc(d.estimated_delivery)}` : ""}</div>
        ${evHtml ? `<div class="shipment-timeline">${evHtml}</div>` : ""}
      </div>`;
    }
    if (card.type === "return_request") {
      return `<div class="tool-card">
        <div class="tool-card-head">
          <span>Refund/Return ${esc(d.return_id)}</span>
          ${statusPill(d.status)}
        </div>
        <div class="muted-xs">Order ${esc(d.order_id)} · ${esc(d.currency)} ${Number(d.refund_amount || 0).toFixed(2)}</div>
        <div class="muted-xs" style="margin-top:3px">${esc(d.policy_notes)}</div>
      </div>`;
    }
    if (card.type === "ticket") {
      return `<div class="tool-card">
        <div class="tool-card-head">
          <span>Ticket ${esc(d.ticket_id)}</span>
          ${statusPill(d.status)}
        </div>
        <div class="muted-xs">Priority: ${esc(d.priority)} · ${esc(d.issue_summary)}</div>
      </div>`;
    }
    return "";
  });
  return `<div class="tool-cards-wrap">${rendered.join("")}</div>`;
}

export async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (!(options.body instanceof FormData) && options.body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  if (!headers["Authorization"] && !headers["authorization"] && state.auth?.token) {
    headers["Authorization"] = `Bearer ${state.auth.token}`;
  }
  const resp = await fetch(path, {
    ...options,
    headers,
    body: options.body !== undefined && typeof options.body !== "string" ? JSON.stringify(options.body) : options.body,
  });
  if (resp.status === 401 && !options.skipAuthPrompt) {
    const modal = document.getElementById("auth-modal");
    const cancelBtn = document.getElementById("auth-cancel-btn");
    if (modal) {
      if (cancelBtn) cancelBtn.classList.add("hidden");
      modal.classList.remove("hidden");
    }
    throw new Error("Authentication required");
  }
  const text = await resp.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = text;
  }
  if (!resp.ok) {
    throw new Error((data && data.error) || `Request failed (${resp.status})`);
  }
  return data;
}

export function upsertConversationInList(conv) {
  const idx = state.conversations.findIndex((c) => c.conversation_id === conv.conversation_id);
  if (idx >= 0) state.conversations[idx] = { ...state.conversations[idx], ...conv };
  else state.conversations.unshift(conv);
  state.conversations.sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at)));
}

export function renderActivityChart(series, labelKey = "bucket") {
  if (!series || !series.length) return `<div class="empty-state">No activity recorded yet.</div>`;
  const maxVal = Math.max(1, ...series.map((s) => s.count));
  const bars = series
    .map((s, idx) => {
      const h = Math.max(6, Math.round((s.count / maxVal) * 116));
      const lbl = String(s[labelKey] || "").slice(-5);
      const showLbl = series.length <= 10 || idx % Math.ceil(series.length / 8) === 0;
      return `<div class="bar-col" title="${esc(s[labelKey])}: ${s.count}">
        <span class="bar-val">${s.count || ""}</span>
        <div class="bar-fill" style="height:${h}px"></div>
        <span class="bar-lbl">${showLbl ? esc(lbl) : ""}</span>
      </div>`;
    })
    .join("");
  return `<div class="chart-bars">${bars}</div>`;
}

export function renderPeakHoursChart(hours) {
  if (!hours || !hours.length) return `<div class="empty-state">No hourly data yet.</div>`;
  const maxVal = Math.max(1, ...hours.map((h) => h.count));
  return `<div class="chart-bars" style="height:140px">${hours
    .map((h) => {
      const ht = Math.max(4, Math.round((h.count / maxVal) * 100));
      const lbl = h.hour % 4 === 0 ? `${String(h.hour).padStart(2, "0")}` : "";
      return `<div class="bar-col" title="${h.hour}:00 — ${h.count} messages">
        <span class="bar-val">${h.count || ""}</span>
        <div class="bar-fill" style="height:${ht}px"></div>
        <span class="bar-lbl">${lbl}</span>
      </div>`;
    })
    .join("")}</div>`;
}
