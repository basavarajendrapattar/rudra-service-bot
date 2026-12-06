/* Customer Portal: Streaming AI Support Chat, Product/Order/Tracking Cards, Self-Service Returns, & Tickets */

import {
  api,
  arrayBufferToBase64,
  esc,
  fmtDateTime,
  fmtTime,
  formatPrettyReplyHtml,
  openDetailModal,
  prettyDocLabel,
  renderToolCardsHtml,
  sentimentPill,
  state,
  statusPill,
  toast,
  upsertConversationInList,
} from "./api.js";

export async function loadCustomerPortal(onRefreshChrome) {
  try {
    const [res, ordersRes, prodRes, ticketsRes] = await Promise.all([
      api("/api/v1/conversations?page=1&page_size=50"),
      api("/api/v1/orders").catch(() => ({ items: [] })),
      api("/api/v1/products").catch(() => ({ items: [] })),
      api("/api/v1/tickets").catch(() => []),
    ]);
    state.conversations = res.items || [];
    state.customerOrders = ordersRes.items || [];
    state.catalogProducts = prodRes.items || [];
    state.customerTickets = Array.isArray(ticketsRes) ? ticketsRes : [];
    if (state.askConvId && !state.conversations.some((c) => c.conversation_id === state.askConvId)) {
      state.askConvId = null;
    }
  } catch (err) {
    toast(err.message, "error");
  }
  onRefreshChrome();
  renderCustomerPortal(onRefreshChrome);
}

function getActiveAskConv() {
  if (!state.askConvId) return null;
  return state.conversations.find((c) => c.conversation_id === state.askConvId) || null;
}

function getStartersForOrg() {
  const industry = state.auth?.organization?.industry || "ecommerce";
  if (industry === "edtech") {
    return [
      { label: "Virtual internships?", prompt: "Do you provide any virtual internship?" },
      { label: "Power BI on Mac", prompt: "How can I use PowerBI on my Mac system?" },
      { label: "SQL practice guide", prompt: "How to learn SQL?" },
      { label: "Course refund policy", prompt: "What is your course refund policy?" },
    ];
  }
  return [
    { label: "Track ORD-5001", prompt: "Where is my order ORD-5001?" },
    { label: "Wireless headphones < $150", prompt: "Can you recommend wireless headphones under $150?" },
    { label: "Refund ORD-5002", prompt: "I want a refund for order ORD-5002 because it doesn't fit" },
    { label: "Cancel processing ORD-5003", prompt: "Cancel my order ORD-5003" },
  ];
}

function renderAskThreadHtml(conv) {
  const body = document.getElementById("ask-thread");
  if (!body) return;

  if (!conv) {
    const orgName = state.auth?.organization?.name || "ApexShop Commerce";
    const welcome =
      state.auth?.organization?.branding?.welcome_message ||
      `Hello! I'm Rudra, your ${orgName} AI support representative. Ask about products, track orders, request returns, or talk to a human specialist.`;
    const starters = getStartersForOrg();
    body.innerHTML = `<div class="ask-welcome">
      <div class="ask-welcome-badge">Rudra AI · ${esc(orgName)}</div>
      <h2>How can we help you today?</h2>
      <p>${esc(welcome)}</p>
      <div class="ask-starters">
        ${starters
          .map(
            (s) =>
              `<button class="starter-card" type="button" data-prompt="${esc(s.prompt)}"><strong>${esc(
                s.label
              )}</strong><span>${esc(s.prompt)}</span></button>`
          )
          .join("")}
      </div>
    </div>`;
    return;
  }

  const turns = (conv.turns || []).map((t, idx) => {
    const sender = t.sender === "customer" ? "customer" : t.sender === "agent" ? "agent" : "ai";
    const who =
      sender === "customer" ? "You" : sender === "agent" ? "Support Specialist" : "Rudra AI";
    const rawText = t.text || "";
    const contentHtml = sender === "customer" ? esc(rawText) : formatPrettyReplyHtml(rawText);
    const isLastAi = sender === "ai" && idx === (conv.turns || []).length - 1;
    const cards = isLastAi ? state.lastToolCardsByConv[conv.conversation_id] || conv.tool_cards || [] : [];
    const cardsHtml = renderToolCardsHtml(cards);
    const csatHtml = isLastAi
      ? `<div class="msg-actions-row">
          <span class="muted-xs">Helpful?</span>
          <button type="button" class="chip-btn csat-btn" data-rating="5">Yes</button>
          <button type="button" class="chip-btn csat-btn" data-rating="2">Needs Human</button>
        </div>`
      : "";
    return `<div class="ask-msg ask-msg-${sender}">
      <div class="ask-msg-meta">
        <span>${who}</span>
        ${t.sentiment ? sentimentPill(t.sentiment) : ""}
        <span class="muted-xs">${fmtTime(t.timestamp)}</span>
      </div>
      <div class="ask-msg-bubble">${contentHtml}${cardsHtml}</div>
      ${csatHtml}
    </div>`;
  });

  const stream = state.streamingByConv[conv.conversation_id];
  if (stream && stream.text) {
    turns.push(`<div class="ask-msg ask-msg-ai">
      <div class="ask-msg-meta"><span>Rudra AI</span> <span class="pill pill-accent">Streaming</span></div>
      <div class="ask-msg-bubble">${esc(stream.text)}<span class="stream-caret"></span></div>
    </div>`);
  } else if (state.askSending || state.typingByConv[conv.conversation_id]) {
    turns.push(`<div class="ask-msg ask-msg-ai">
      <div class="ask-msg-meta"><span>Rudra AI</span></div>
      <div class="ask-msg-bubble muted-xs">${conv.ai_paused ? "Forwarded to assigned human agent..." : "Checking verified catalog, orders & policies..."}</div>
    </div>`);
  }

  body.innerHTML = turns.join("");
  body.scrollTop = body.scrollHeight;
}

function renderOrdersTabHtml() {
  if (!state.customerOrders.length) {
    return `<div class="card"><div class="card-body"><div class="empty-state">No orders placed under this account yet.</div></div></div>`;
  }
  return `<div class="panel-grid-2">
    ${state.customerOrders
      .map((o) => {
        const ship = o.shipment;
        const canCancel = o.status === "placed" || o.status === "processing";
        const canRefund = o.status === "delivered";
        return `<div class="card">
          <div class="card-header">
            <div><strong>${esc(o.order_id)}</strong> · <span class="muted-xs">${fmtDateTime(o.placed_at)}</span></div>
            ${statusPill(o.status)}
          </div>
          <div class="card-body">
            <div style="margin-bottom:6px">${(o.items || [])
              .map((it) => `<div>${it.qty}x ${esc(it.name)} — $${Number(it.unit_price).toFixed(2)}</div>`)
              .join("")}</div>
            <div class="muted-xs">Total: <strong>${esc(o.currency)} ${Number(o.total_amount).toFixed(2)}</strong> · Payment: ${esc(o.payment_method_masked)} (${esc(o.payment_status)})</div>
            ${
              ship
                ? `<div class="shipment-timeline">
                    <div><strong>Tracking ${esc(ship.tracking_number)}</strong> (${esc(ship.carrier)}) · ${statusPill(ship.status)}</div>
                    ${ship.last_location ? `<div>Last scan: ${esc(ship.last_location)}</div>` : ""}
                    ${ship.estimated_delivery && !ship.delivered_at ? `<div>Est. delivery: ${esc(ship.estimated_delivery)}</div>` : ""}
                  </div>`
                : ""
            }
            <div class="btn-row" style="margin-top:10px">
              <button class="btn btn-secondary btn-sm cust-ask-order-btn" data-oid="${esc(o.order_id)}">Ask Rudra About Order</button>
              ${canCancel ? `<button class="btn btn-danger btn-sm cust-cancel-order-btn" data-oid="${esc(o.order_id)}">Cancel Order</button>` : ""}
              ${canRefund ? `<button class="btn btn-primary btn-sm cust-refund-order-btn" data-oid="${esc(o.order_id)}">Request Return / Refund</button>` : ""}
            </div>
          </div>
        </div>`;
      })
      .join("")}
  </div>`;
}

function renderCatalogTabHtml() {
  const ql = (state.catalogQuery || "").toLowerCase();
  const filtered = state.catalogProducts.filter(
    (p) =>
      !ql ||
      `${p.name} ${p.sku} ${p.category} ${p.tags} ${p.description}`.toLowerCase().includes(ql)
  );
  return `<div class="card">
    <div class="card-header">
      <div><strong>Product Catalog</strong> <span class="muted-xs">Verified inventory &amp; pricing</span></div>
      <div class="filter-bar">
        <input id="cust-catalog-search" class="input-sm" type="search" placeholder="Search headphones, USB-C, SKU..." value="${esc(state.catalogQuery)}" />
      </div>
    </div>
    <div class="card-body">
      <div class="catalog-grid">
        ${filtered
          .map(
            (p) => `<div class="product-card">
              <div>
                <div class="tool-card-head">
                  <span>${esc(p.name)}</span>
                  <span class="pill ${p.stock_qty > 0 ? "pill-success" : "pill-warning"}">${p.stock_qty > 0 ? `${p.stock_qty} in stock` : "Restocking"}</span>
                </div>
                <div class="muted-xs"><code>${esc(p.sku)}</code> · ${esc(p.category)} · ${p.returnable ? `${p.return_window_days}d returns` : "Non-returnable"}</div>
                <p style="font-size:12.5px;margin:6px 0">${esc(p.description)}</p>
              </div>
              <div style="display:flex;align-items:center;justify-content:space-between;gap:8px">
                <strong>$${Number(p.price).toFixed(2)} ${esc(p.currency)}</strong>
                <button class="btn btn-secondary btn-sm cust-ask-sku-btn" data-sku="${esc(p.sku)}" data-name="${esc(p.name)}">Ask AI</button>
              </div>
            </div>`
          )
          .join("") || `<div class="empty-state">No products match your search.</div>`}
      </div>
    </div>
  </div>`;
}

function renderCustomerTicketsTabHtml() {
  return `<div class="panel-grid-2">
    <div class="card">
      <div class="card-header"><strong>Create Support Ticket</strong></div>
      <div class="card-body">
        <form id="cust-new-ticket-form" class="form-stack">
          <div class="field"><label>Order ID (optional)</label><input id="ctk-order" type="text" placeholder="e.g. ORD-5001" /></div>
          <div class="field"><label>Contact Email</label><input id="ctk-email" type="email" value="maya.lin@example.com" required /></div>
          <div class="field"><label>Describe your issue</label><textarea id="ctk-issue" rows="3" placeholder="Damaged item, late delivery, billing inquiry..." required></textarea></div>
          <button type="submit" class="btn btn-primary btn-sm">Submit Ticket</button>
        </form>
      </div>
    </div>
    <div class="card">
      <div class="card-header"><strong>My Support Tickets</strong><span class="pill pill-neutral">${state.customerTickets.length}</span></div>
      <div class="card-body">
        ${
          state.customerTickets.length
            ? state.customerTickets
                .map(
                  (t) => `<div class="tool-card" style="margin-bottom:8px">
                    <div class="tool-card-head"><span>${esc(t.ticket_id)}</span><span>${statusPill(t.priority)} ${statusPill(t.status)}</span></div>
                    <div class="muted-xs">${esc(t.issue_summary)}</div>
                    <div class="muted-xs" style="margin-top:4px">Category: ${esc(t.issue_category || "general")} · Updated: ${fmtDateTime(t.updated_at)}</div>
                  </div>`
                )
                .join("")
            : `<div class="empty-state">No tickets opened under your account.</div>`
        }
      </div>
    </div>
  </div>`;
}

export function renderCustomerPortal(onRefreshChrome) {
  const ws = document.getElementById("workspace-body");
  if (!ws) return;
  ws.classList.toggle("full-bleed", state.customerTab === "assistant");
  const conv = getActiveAskConv();
  const isEdtech = state.auth?.organization?.industry === "edtech";

  const tabsHtml = `<div class="customer-portal-tabs">
    <div class="tab-pills">
      <button type="button" class="tab-pill ${state.customerTab === "assistant" ? "active" : ""}" data-ctab="assistant">AI Assistant</button>
      ${
        !isEdtech
          ? `<button type="button" class="tab-pill ${state.customerTab === "orders" ? "active" : ""}" data-ctab="orders">My Orders (${state.customerOrders.length})</button>
             <button type="button" class="tab-pill ${state.customerTab === "catalog" ? "active" : ""}" data-ctab="catalog">Product Catalog</button>`
          : ""
      }
      <button type="button" class="tab-pill ${state.customerTab === "tickets" ? "active" : ""}" data-ctab="tickets">My Tickets (${state.customerTickets.length})</button>
    </div>
    <div class="btn-row">
      <button id="ask-human-btn" class="btn btn-secondary btn-sm" type="button">Connect to Human Agent</button>
    </div>
  </div>`;

  if (state.customerTab === "orders" && !isEdtech) {
    ws.innerHTML = `<div class="view-section">${tabsHtml}${renderOrdersTabHtml()}</div>`;
    bindCustomerPortalEvents(onRefreshChrome);
    return;
  }
  if (state.customerTab === "catalog" && !isEdtech) {
    ws.innerHTML = `<div class="view-section">${tabsHtml}${renderCatalogTabHtml()}</div>`;
    bindCustomerPortalEvents(onRefreshChrome);
    return;
  }
  if (state.customerTab === "tickets") {
    ws.innerHTML = `<div class="view-section">${tabsHtml}${renderCustomerTicketsTabHtml()}</div>`;
    bindCustomerPortalEvents(onRefreshChrome);
    return;
  }

  const pending = state.askPendingFile;
  const handoffNotice = conv?.ai_paused
    ? `<div class="human-handoff-banner"><span><strong>Human Specialist Connected:</strong> Agent ${esc(conv.assigned_agent_id || "Support")} has joined this conversation. Automated AI replies are paused.</span></div>`
    : "";

  ws.innerHTML = `<div class="ask-shell">
    ${tabsHtml}
    ${handoffNotice}
    <div class="ask-thread" id="ask-thread"></div>
    <div class="ask-composer-wrap">
      <div id="ask-attach-chip" class="${pending ? "ask-attach-chip" : "hidden"}">
        <span>Attached: <strong id="ask-attach-name">${pending ? esc(pending.filename) : ""}</strong></span>
        <button id="ask-clear-attach" class="icon-btn" type="button" aria-label="Remove attachment">&times;</button>
      </div>
      <form id="ask-form" class="ask-composer">
        <label class="icon-btn" title="Attach invoice, receipt or screenshot" style="cursor:pointer">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg>
          <input id="ask-file-input" type="file" accept=".png,.jpg,.jpeg,.webp,.pdf" hidden />
        </label>
        <input id="ask-input" type="text" placeholder="${isEdtech ? "Ask about courses, internships, or upload a receipt..." : "Ask about products, track ORD-5001, request returns, or attach an invoice..."}" autocomplete="off" />
        <button class="btn btn-primary" type="submit" ${state.askSending ? "disabled" : ""}>Send</button>
      </form>
      <div class="muted-xs" style="text-align:center;margin-top:6px">
        Verified business data &amp; policy guardrails · Multilingual &amp; seamless human escalation
      </div>
    </div>
  </div>`;

  renderAskThreadHtml(conv);
  bindCustomerPortalEvents(onRefreshChrome);
}

export function refreshAskThreadOnly() {
  renderAskThreadHtml(getActiveAskConv());
}

function bindCustomerPortalEvents(onRefreshChrome) {
  document.querySelectorAll("[data-ctab]").forEach((btn) => {
    btn.onclick = () => {
      state.customerTab = btn.dataset.ctab;
      renderCustomerPortal(onRefreshChrome);
    };
  });

  document.getElementById("ask-human-btn")?.addEventListener("click", () => {
    state.customerTab = "assistant";
    renderCustomerPortal(onRefreshChrome);
    const inp = document.getElementById("ask-input");
    if (inp) {
      inp.value = "I would like to speak with a human agent";
      document.getElementById("ask-form")?.dispatchEvent(new Event("submit"));
    }
  });

  document.querySelectorAll(".starter-card").forEach((card) => {
    card.onclick = () => {
      const inp = document.getElementById("ask-input");
      if (inp) {
        inp.value = card.dataset.prompt;
        document.getElementById("ask-form")?.dispatchEvent(new Event("submit"));
      }
    };
  });

  document.querySelectorAll(".csat-btn").forEach((btn) => {
    btn.onclick = async () => {
      const conv = getActiveAskConv();
      if (!conv) return;
      try {
        await api("/api/v1/ai/feedback", {
          method: "POST",
          body: { conversation_id: conv.conversation_id, rating: Number(btn.dataset.rating) },
        });
        toast("Thank you for your feedback!", "success");
      } catch (err) {
        toast(err.message, "error");
      }
    };
  });

  document.getElementById("ask-file-input")?.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const buf = await file.arrayBuffer();
    const ext = file.name.toLowerCase().endsWith(".pdf") ? "invoice" : "screenshot";
    state.askPendingFile = { filename: file.name, kind: ext, content_base64: arrayBufferToBase64(buf) };
    renderCustomerPortal(onRefreshChrome);
  });

  document.getElementById("ask-clear-attach")?.addEventListener("click", () => {
    state.askPendingFile = null;
    renderCustomerPortal(onRefreshChrome);
  });

  document.getElementById("ask-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const inp = document.getElementById("ask-input");
    const message = (inp?.value || "").trim();
    const att = state.askPendingFile;
    if (!message && !att) return;

    state.askSending = true;
    if (inp) inp.value = "";
    state.askPendingFile = null;
    if (!state.askConvId) state.askConvId = `conv-${Math.random().toString(16).slice(2, 10)}`;
    const cid = state.askConvId;

    let conv = getActiveAskConv();
    const optimisticTurn = {
      sender: "customer",
      text: message || `[Uploaded ${att.filename}]`,
      timestamp: new Date().toISOString(),
    };
    if (!conv) {
      conv = { conversation_id: cid, customer_id: state.auth.user_id, status: "active", turns: [optimisticTurn] };
      state.conversations.unshift(conv);
    } else {
      conv.turns = [...(conv.turns || []), optimisticTurn];
    }
    onRefreshChrome();
    renderAskThreadHtml(conv);

    try {
      let res;
      if (att) {
        res = await api(`/api/v1/conversations/${encodeURIComponent(cid)}/attachment`, {
          method: "POST",
          body: { message: message || `Please inspect ${att.filename}`, ...att },
        });
      } else {
        res = await api("/api/v1/conversations", {
          method: "POST",
          body: { conversation_id: cid, message },
        });
      }
      if (res.tool_cards?.length) {
        state.lastToolCardsByConv[cid] = res.tool_cards;
      }
      delete state.streamingByConv[cid];
      upsertConversationInList(res.conversation);
      state.askSending = false;
      onRefreshChrome();
      renderCustomerPortal(onRefreshChrome);
    } catch (err) {
      state.askSending = false;
      toast(err.message, "error");
    } finally {
      state.askSending = false;
      const sendBtn = document.querySelector('#ask-form button[type="submit"]');
      if (sendBtn) sendBtn.disabled = false;
      renderAskThreadHtml(getActiveAskConv());
      document.getElementById("ask-input")?.focus();
    }
  });

  // Self-Service Orders, Catalog & Ticket Tabs
  document.querySelectorAll(".cust-ask-order-btn").forEach((b) => {
    b.onclick = () => {
      state.customerTab = "assistant";
      renderCustomerPortal(onRefreshChrome);
      const inp = document.getElementById("ask-input");
      if (inp) {
        inp.value = `What is the status and tracking for ${b.dataset.oid}?`;
        document.getElementById("ask-form")?.dispatchEvent(new Event("submit"));
      }
    };
  });

  document.querySelectorAll(".cust-cancel-order-btn").forEach((b) => {
    b.onclick = async () => {
      try {
        const res = await api(`/api/v1/orders/${encodeURIComponent(b.dataset.oid)}/cancel`, {
          method: "POST",
          body: { reason: "Customer self-service cancellation" },
        });
        toast(res.cancelled ? `Order ${b.dataset.oid} cancelled & refunded.` : res.reason, res.cancelled ? "success" : "warning");
        await loadCustomerPortal(onRefreshChrome);
      } catch (err) {
        toast(err.message, "error");
      }
    };
  });

  document.querySelectorAll(".cust-refund-order-btn").forEach((b) => {
    b.onclick = async () => {
      try {
        const res = await api("/api/v1/returns", {
          method: "POST",
          body: { order_id: b.dataset.oid, reason: "Customer self-service return request", request_type: "refund" },
        });
        toast(`Return ${res.return_id}: ${res.status.replace(/_/g, " ")}`, res.status === "approved" ? "success" : "info");
        await loadCustomerPortal(onRefreshChrome);
      } catch (err) {
        toast(err.message, "error");
      }
    };
  });

  document.getElementById("cust-catalog-search")?.addEventListener("input", (e) => {
    state.catalogQuery = e.target.value;
    renderCustomerPortal(onRefreshChrome);
  });

  document.querySelectorAll(".cust-ask-sku-btn").forEach((b) => {
    b.onclick = () => {
      state.customerTab = "assistant";
      renderCustomerPortal(onRefreshChrome);
      const inp = document.getElementById("ask-input");
      if (inp) {
        inp.value = `Tell me specs, price and stock for ${b.dataset.sku} (${b.dataset.name})`;
        document.getElementById("ask-form")?.dispatchEvent(new Event("submit"));
      }
    };
  });

  document.getElementById("cust-new-ticket-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await api("/api/v1/tickets", {
        method: "POST",
        body: {
          order_id: document.getElementById("ctk-order").value.trim(),
          contact_email: document.getElementById("ctk-email").value.trim(),
          issue: document.getElementById("ctk-issue").value.trim(),
        },
      });
      toast(`Ticket ${res.tickets?.[0]?.ticket_id || "created"} submitted!`, "success");
      await loadCustomerPortal(onRefreshChrome);
    } catch (err) {
      toast(err.message, "error");
    }
  });
}
