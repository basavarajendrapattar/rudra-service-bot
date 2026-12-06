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
      { category: "Internships", label: "Virtual Internships", prompt: "Do you provide any virtual internship?" },
      { category: "Tech Setup", label: "Power BI on Mac", prompt: "How can I use PowerBI on my Mac system?" },
      { category: "Learning", label: "SQL Practice Guide", prompt: "How to learn SQL?" },
      { category: "Billing", label: "Course Refund Policy", prompt: "What is your course refund policy?" },
      { category: "Certificates", label: "Completion Certificate", prompt: "How do I download my verified certificate?" },
      { category: "EMI & Fees", label: "Payment & EMI Plans", prompt: "What payment and EMI options are supported?" },
      { category: "Mentor Help", label: "Live Doubt Resolution", prompt: "When are live mentor office hours scheduled?" },
      { category: "Tickets", label: "Check Support Tickets", prompt: "Check my open support tickets" },
      { category: "Access", label: "Lifetime Course Access", prompt: "How long do I retain access to bootcamp recordings?" },
      { category: "Support", label: "Connect to Advisor", prompt: "I would like to speak with a human agent" },
    ];
  }
  return [
    { category: "Tracking", label: "Track Shipped Order ORD-5001", prompt: "Where is my order ORD-5001?" },
    { category: "Live Courier", label: "Out-for-Delivery Check TRK-999120", prompt: "Track my shipment TRK-999120 for ORD-5006" },
    { category: "Multi-Task", label: "Track ORD-5001 + SKU Warranty", prompt: "Track ORD-5001 and check the warranty for SKU-ANC-700" },
    { category: "Multi-Order", label: "Inspect 3 Orders at Once", prompt: "Check status of ORD-5005, ORD-5006, and ORD-5007" },
    { category: "Order Details", label: "Bundle Items & Discount Breakdown", prompt: "Show items, discount, and delivery status for ORD-5007" },
    { category: "Catalog", label: "Wireless Headphones Under $150", prompt: "Can you recommend wireless headphones under $150?" },
    { category: "Returns", label: "Instant Refund Request ORD-5002", prompt: "I want a refund for order ORD-5002 because it doesn't fit" },
    { category: "Cancellation", label: "Cancel Unshipped Order ORD-5003", prompt: "Cancel my order ORD-5003" },
    { category: "Billing", label: "Duplicate Charge Escalation", prompt: "I noticed a duplicate charge on ORD-5003" },
    { category: "Multi-Task", label: "Open Tickets + Shipping Policies", prompt: "Check my open support tickets and explain Express vs Standard shipping" },
  ];
}

function getOrderPolicyHint(o) {
  if (o.status === "placed" || o.status === "processing") {
    return { text: "Eligible for instant self-service cancellation", cls: "pill-accent" };
  }
  if (o.status === "shipped") {
    return { text: "In transit — cancellation locked until delivery", cls: "pill-warning" };
  }
  if (o.status === "cancelled" || o.status === "refunded") {
    return { text: "Closed & refunded", cls: "pill-neutral" };
  }
  if (o.status === "delivered") {
    const refStr = o.shipment?.delivered_at || o.placed_at;
    const days = refStr ? Math.max(0, Math.floor((Date.now() - new Date(refStr).getTime()) / 86400000)) : 0;
    if (days > 30) {
      return { text: `Delivered ${days}d ago — outside 30d window`, cls: "pill-warning" };
    }
    if (Number(o.total_amount) > 150) {
      return { text: "Over $150 — specialist review on return", cls: "pill-accent" };
    }
    return { text: "Eligible for auto-approved 30d refund", cls: "pill-success" };
  }
  return { text: "Verified order", cls: "pill-neutral" };
}

function openOrderInvoiceModal(o) {
  const ship = o.shipment;
  const itemsRows = (o.items || [])
    .map(
      (it) => `<div class="modal-kv-row">
        <span>${Number(it.qty || 1)}x ${esc(it.name || it.sku)} <code>${esc(it.sku || "")}</code></span>
        <strong>$${(Number(it.unit_price || 0) * Number(it.qty || 1)).toFixed(2)}</strong>
      </div>`
    )
    .join("");
  const eventsHtml =
    ship && (ship.events || []).length
      ? `<div class="shipment-timeline">
          ${ship.events
            .map((e) => `<div><strong>${esc(e.time)}</strong> · ${esc(e.location)} — ${esc(e.description)}</div>`)
            .join("")}
        </div>`
      : `<div class="muted-xs">No carrier scan events recorded yet (fulfillment stage).</div>`;

  const html = `<div style="display:flex;flex-direction:column;gap:14px">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
      <div><strong>Order ${esc(o.order_id)}</strong> · Placed ${fmtDateTime(o.placed_at)}</div>
      ${statusPill(o.status)}
    </div>
    <div class="tool-card">
      <div class="tool-card-head"><span>Items Purchased</span><span class="muted-xs">${(o.items || []).length} line item(s)</span></div>
      ${itemsRows}
      <hr style="border:none;border-top:1px solid var(--border-hairline);margin:8px 0" />
      <div class="modal-kv-row muted-xs"><span>Subtotal</span><span>$${Number(o.subtotal || 0).toFixed(2)}</span></div>
      ${Number(o.discount || 0) > 0 ? `<div class="modal-kv-row muted-xs"><span>Promo Discount</span><span>-$${Number(o.discount).toFixed(2)}</span></div>` : ""}
      <div class="modal-kv-row muted-xs"><span>Shipping Fee</span><span>${Number(o.shipping_fee || 0) > 0 ? `$${Number(o.shipping_fee).toFixed(2)}` : "Free"}</span></div>
      <div class="modal-kv-row"><strong>Total Paid (${esc(o.currency || "USD")})</strong><strong>$${Number(o.total_amount || 0).toFixed(2)}</strong></div>
    </div>
    <div class="tool-card">
      <div class="tool-card-head"><span>Billing &amp; Delivery Destination</span><span class="pill pill-neutral">${esc(o.payment_status)}</span></div>
      <div class="muted-xs">Payment Method: <strong>${esc(o.payment_method_masked || "Card")}</strong></div>
      <div class="muted-xs" style="margin-top:3px">Shipping To: <strong>${esc(o.shipping_address_masked || "Verified account address")}</strong></div>
      ${ship ? `<div class="muted-xs" style="margin-top:3px">Carrier &amp; Tracking: <strong>${esc(ship.carrier)}</strong> · <code>${esc(ship.tracking_number)}</code> (${esc(ship.status.replace(/_/g, " "))})</div>` : ""}
    </div>
    <div>
      <div style="font-size:12.5px;font-weight:600;margin-bottom:4px">Carrier Tracking History</div>
      ${eventsHtml}
    </div>
  </div>`;
  openDetailModal(`Invoice & Timeline — ${o.order_id}`, html);
}

function renderAskThreadHtml(conv) {
  const body = document.getElementById("ask-thread");
  if (!body) return;

  if (!conv) {
    const orgName = state.auth?.organization?.name || "ApexShop Commerce";
    const welcome =
      state.auth?.organization?.branding?.welcome_message ||
      `Hello! I'm Rudra, your ${orgName} AI support representative. Ask single or multi-task questions across orders, tracking, returns, billing, catalog & policies.`;
    const starters = getStartersForOrg();
    body.innerHTML = `<div class="ask-welcome">
      <div class="ask-welcome-badge">Rudra AI · ${esc(orgName)}</div>
      <h2>How can we help you today?</h2>
      <p>${esc(welcome)}</p>
      <div class="ask-starters-header">
        <strong>10 Askable Questions</strong>
        <span class="muted-xs">Click any single or multi-task query to test Rudra live</span>
      </div>
      <div class="ask-starters">
        ${starters
          .map(
            (s, i) =>
              `<button class="starter-card" type="button" data-prompt="${esc(s.prompt)}">
                <div class="starter-top">
                  <span class="starter-num">${i + 1}</span>
                  <span class="pill pill-neutral">${esc(s.category)}</span>
                </div>
                <strong>${esc(s.label)}</strong>
                <span>${esc(s.prompt)}</span>
              </button>`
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
  const fStatus = state.ordersFilter || "all";
  const q = (state.ordersQuery || "").trim().toLowerCase();
  const filtered = state.customerOrders.filter((o) => {
    if (fStatus === "shipped" && o.status !== "shipped") return false;
    if (fStatus === "pending" && o.status !== "placed" && o.status !== "processing") return false;
    if (fStatus === "delivered" && o.status !== "delivered") return false;
    if (fStatus === "closed" && o.status !== "cancelled" && o.status !== "refunded") return false;
    if (!q) return true;
    const itemBlob = (o.items || []).map((i) => `${i.name} ${i.sku}`).join(" ");
    const hay = `${o.order_id} ${o.status} ${o.payment_method_masked} ${o.shipment?.tracking_number || ""} ${o.shipment?.carrier || ""} ${itemBlob}`.toLowerCase();
    return hay.includes(q);
  });

  const filterBar = `<div class="card" style="margin-bottom:14px">
    <div class="card-header" style="flex-wrap:wrap;gap:10px">
      <div class="tab-pills">
        ${[
          ["all", `All (${state.customerOrders.length})`],
          ["shipped", "In Transit"],
          ["pending", "Placed / Processing"],
          ["delivered", "Delivered"],
          ["closed", "Cancelled / Refunded"],
        ]
          .map(
            ([k, lbl]) =>
              `<button type="button" class="tab-pill cust-ord-filter ${fStatus === k ? "active" : ""}" data-ofilter="${k}">${lbl}</button>`
          )
          .join("")}
      </div>
      <div class="filter-bar">
        <input id="cust-orders-search" class="input-sm" type="search" placeholder="Search ORD-, TRK-, SKU, item..." value="${esc(state.ordersQuery || "")}" />
      </div>
    </div>
  </div>`;

  if (!filtered.length) {
    return `${filterBar}<div class="card"><div class="card-body"><div class="empty-state">No orders match the current filter.</div></div></div>`;
  }

  return `${filterBar}<div class="panel-grid-2">
    ${filtered
      .map((o) => {
        const ship = o.shipment;
        const canCancel = o.status === "placed" || o.status === "processing";
        const canRefund = o.status === "delivered";
        const hint = getOrderPolicyHint(o);
        const events = ship?.events || [];
        return `<div class="card order-detail-card">
          <div class="card-header">
            <div>
              <strong>${esc(o.order_id)}</strong> · <span class="muted-xs">Placed ${fmtDateTime(o.placed_at)}</span>
              <div class="muted-xs" style="margin-top:2px">Ship to: ${esc(o.shipping_address_masked || "Account default")}</div>
            </div>
            <div style="display:flex;flex-direction:column;align-items:flex-end;gap:4px">
              ${statusPill(o.status)}
              <span class="pill ${hint.cls}">${esc(hint.text)}</span>
            </div>
          </div>
          <div class="card-body">
            <div class="order-items-box">
              ${(o.items || [])
                .map(
                  (it) => `<div class="order-item-row">
                    <div>
                      <strong>${Number(it.qty || 1)}x ${esc(it.name)}</strong>
                      <div class="muted-xs">SKU: <code>${esc(it.sku || "N/A")}</code> · $${Number(it.unit_price).toFixed(2)} each</div>
                    </div>
                    <strong>$${(Number(it.unit_price) * Number(it.qty || 1)).toFixed(2)}</strong>
                  </div>`
                )
                .join("")}
            </div>
            <div class="order-financial-grid">
              <div><span class="muted-xs">Subtotal</span><strong>$${Number(o.subtotal || o.total_amount).toFixed(2)}</strong></div>
              <div><span class="muted-xs">Discount</span><strong>${Number(o.discount || 0) > 0 ? `-$${Number(o.discount).toFixed(2)}` : "$0.00"}</strong></div>
              <div><span class="muted-xs">Shipping</span><strong>${Number(o.shipping_fee || 0) > 0 ? `$${Number(o.shipping_fee).toFixed(2)}` : "Free"}</strong></div>
              <div><span class="muted-xs">Total (${esc(o.currency)})</span><strong>$${Number(o.total_amount).toFixed(2)}</strong></div>
            </div>
            <div class="muted-xs" style="margin-top:6px">
              Payment: <strong>${esc(o.payment_method_masked)}</strong> · Status: <strong>${esc(o.payment_status)}</strong> · Updated: ${fmtDateTime(o.updated_at)}
            </div>
            ${
              ship
                ? `<div class="shipment-timeline">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap">
                      <span><strong>${esc(ship.carrier)}</strong> · <code>${esc(ship.tracking_number)}</code></span>
                      ${statusPill(ship.status)}
                    </div>
                    ${ship.last_location ? `<div>Latest location: <strong>${esc(ship.last_location)}</strong></div>` : ""}
                    ${ship.delivered_at ? `<div>Delivered on: <strong>${fmtDateTime(ship.delivered_at)}</strong></div>` : ship.estimated_delivery ? `<div>Estimated delivery: <strong>${esc(ship.estimated_delivery)}</strong></div>` : ""}
                    ${events
                      .slice(-4)
                      .map((ev) => `<div class="muted-xs">• <strong>${esc(ev.time)}</strong> — ${esc(ev.location)}: ${esc(ev.description)}</div>`)
                      .join("")}
                  </div>`
                : `<div class="shipment-timeline"><div class="muted-xs">Fulfillment status: queued for warehouse dispatch (no carrier label yet).</div></div>`
            }
            <div class="btn-row" style="margin-top:10px;flex-wrap:wrap">
              <button class="btn btn-secondary btn-sm cust-ask-order-btn" data-oid="${esc(o.order_id)}">Ask Rudra About Order</button>
              <button class="btn btn-secondary btn-sm cust-invoice-btn" data-oid="${esc(o.order_id)}">Invoice &amp; Timeline</button>
              <button class="btn btn-secondary btn-sm cust-ticket-order-btn" data-oid="${esc(o.order_id)}">Report Issue</button>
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
          <div class="field"><label>Order ID (optional)</label><input id="ctk-order" type="text" value="${esc(state.prefillTicketOrderId || "")}" placeholder="e.g. ORD-5001" /></div>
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
      <button id="ask-new-chat-btn" class="btn btn-secondary btn-sm" type="button">New Chat (10 Questions)</button>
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

  const starters = getStartersForOrg();
  const quickDrawerHtml = conv
    ? `<div class="quick-prompts-bar">
        <button id="ask-quick-toggle" type="button" class="chip-btn">
          ${state.showQuickQuestionsDrawer ? "Hide 10 Askable Questions" : "Show 10 Askable Questions"}
        </button>
        <div class="quick-pills-scroll">
          ${starters
            .slice(0, 4)
            .map(
              (s) =>
                `<button type="button" class="chip-btn starter-pill" data-prompt="${esc(s.prompt)}">${esc(s.label)}</button>`
            )
            .join("")}
        </div>
      </div>
      ${
        state.showQuickQuestionsDrawer
          ? `<div class="quick-questions-drawer">
              ${starters
                .map(
                  (s, i) =>
                    `<button type="button" class="starter-card starter-card-compact starter-pill" data-prompt="${esc(s.prompt)}">
                      <strong>${i + 1}. [${esc(s.category)}] ${esc(s.label)}</strong>
                      <span>${esc(s.prompt)}</span>
                    </button>`
                )
                .join("")}
            </div>`
          : ""
      }`
    : "";

  ws.innerHTML = `<div class="ask-shell">
    ${tabsHtml}
    ${handoffNotice}
    <div class="ask-thread" id="ask-thread"></div>
    <div class="ask-composer-wrap">
      ${quickDrawerHtml}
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

  document.getElementById("ask-new-chat-btn")?.addEventListener("click", () => {
    state.askConvId = null;
    state.showQuickQuestionsDrawer = false;
    state.customerTab = "assistant";
    renderCustomerPortal(onRefreshChrome);
  });

  document.getElementById("ask-quick-toggle")?.addEventListener("click", () => {
    state.showQuickQuestionsDrawer = !state.showQuickQuestionsDrawer;
    renderCustomerPortal(onRefreshChrome);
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

  document.querySelectorAll(".starter-card, .starter-pill").forEach((card) => {
    card.onclick = () => {
      state.showQuickQuestionsDrawer = false;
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
  document.querySelectorAll(".cust-ord-filter").forEach((b) => {
    b.onclick = () => {
      state.ordersFilter = b.dataset.ofilter;
      renderCustomerPortal(onRefreshChrome);
    };
  });

  document.getElementById("cust-orders-search")?.addEventListener("input", (e) => {
    state.ordersQuery = e.target.value;
    renderCustomerPortal(onRefreshChrome);
  });

  document.querySelectorAll(".cust-invoice-btn").forEach((b) => {
    b.onclick = () => {
      const order = state.customerOrders.find((o) => o.order_id === b.dataset.oid);
      if (order) openOrderInvoiceModal(order);
    };
  });

  document.querySelectorAll(".cust-ticket-order-btn").forEach((b) => {
    b.onclick = () => {
      state.prefillTicketOrderId = b.dataset.oid || "";
      state.customerTab = "tickets";
      renderCustomerPortal(onRefreshChrome);
    };
  });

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
