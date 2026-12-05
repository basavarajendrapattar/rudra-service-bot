"""Structured entity extraction (order IDs, dates, amounts, products, error codes) and evidence comparison."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from .models import EvidenceConflict, ExtractedEntities


_ORDER_ID_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b((?:ORD|INV|PO)-[A-Z0-9-]{3,24})\b", re.IGNORECASE),
    re.compile(
        r"\b(?:order|invoice)(?:\s*(?:id|number|no|#))?\s*(?:[:#]\s*|\s+)([A-Z0-9][A-Z0-9-]{3,24})\b",
        re.IGNORECASE,
    ),
    re.compile(r"(?<!\w)#(\d{4,12})\b"),
]

_ISO_DATE_RE = re.compile(r"\b(20\d{2}|19\d{2})[-/](\d{1,2})[-/](\d{1,2})\b")
_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](20\d{2}|19\d{2})\b")
_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MONTH_NAME_DATE_RE = re.compile(
    r"\b(?:(\d{1,2})\s+([A-Za-z]{3,9}),?\s+(20\d{2}|19\d{2})|"
    r"([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(20\d{2}|19\d{2}))\b"
)

_AMOUNT_RE = re.compile(
    r"(?:(total|grand\s+total|amount\s+due|subtotal|tax|paid|refund|charged|amount|balance)\s*[:=]?\s*)?"
    r"(?:(USD|EUR|GBP|INR|CAD|AUD)|([$€£₹]))\s*"
    r"(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)\b",
    re.IGNORECASE,
)
_SYMBOL_TO_CURR = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR"}

_SKU_RE = re.compile(r"\b((?:SKU|MODEL|ITEM|PART)-[A-Z0-9-]{2,20})\b", re.IGNORECASE)
_LABELED_PRODUCT_RE = re.compile(
    r"\b(?:product|item|plan|model|sku)\s*[:=]\s*([^\n,;]{2,60})",
    re.IGNORECASE,
)

_ERROR_CODE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b((?:ERR|ERROR)[_-]?[A-Z0-9]*\d[A-Z0-9_-]{0,12})\b", re.IGNORECASE),
    re.compile(
        r"\b(?:error\s*code|err\s*code|code)\s*[:=#-]?\s*([A-Z0-9_-]*\d[A-Z0-9_-]{1,18})\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(HTTP\s*[45]\d{2}|0x[0-9A-Fa-f]{4,8}|E\d{3,6}|E_[A-Z0-9_]{2,20})\b"),
]


def _dedupe_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip().upper()
        if key and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def _try_iso(year: int, month: int, day: int) -> str | None:
    try:
        return datetime(year, month, day).strftime("%Y-%m-%d")
    except ValueError:
        return None


def extract_entities(text: str) -> ExtractedEntities:
    """Extract order IDs, dates, amounts, product info, and error codes strictly from text.

    Never fabricates or guesses missing fields.
    """
    if not text or not text.strip():
        return ExtractedEntities()

    # 1. Order IDs
    raw_orders: list[str] = []
    for pat in _ORDER_ID_PATTERNS:
        for m in pat.finditer(text):
            candidate = m.group(1).strip().strip(".,;:")
            # Avoid capturing plain words like "is", "was", "number"
            if any(ch.isdigit() for ch in candidate):
                raw_orders.append(candidate.upper())
    order_ids = _dedupe_preserve(raw_orders)

    # 2. Dates (normalized to YYYY-MM-DD)
    dates_found: list[str] = []
    for m in _ISO_DATE_RE.finditer(text):
        iso = _try_iso(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if iso:
            dates_found.append(iso)
    for m in _SLASH_DATE_RE.finditer(text):
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        # Prefer MM/DD/YYYY unless first > 12 (DD/MM/YYYY)
        if a > 12:
            iso = _try_iso(y, b, a)
        else:
            iso = _try_iso(y, a, b) or _try_iso(y, b, a)
        if iso:
            dates_found.append(iso)
    for m in _MONTH_NAME_DATE_RE.finditer(text):
        if m.group(1):
            d, mon_str, y = int(m.group(1)), m.group(2).lower(), int(m.group(3))
        else:
            mon_str, d, y = m.group(4).lower(), int(m.group(5)), int(m.group(6))
        mon = _MONTH_MAP.get(mon_str)
        if mon:
            iso = _try_iso(y, mon, d)
            if iso:
                dates_found.append(iso)
    dates = _dedupe_preserve(dates_found)

    # 3. Amounts
    amounts: list[dict[str, Any]] = []
    seen_amt_keys: set[tuple[str, float, str | None]] = set()
    for m in _AMOUNT_RE.finditer(text):
        label = m.group(1).lower().strip() if m.group(1) else None
        curr_code = m.group(2).upper() if m.group(2) else _SYMBOL_TO_CURR.get(m.group(3), "USD")
        val = round(float(m.group(4).replace(",", "")), 2)
        key = (curr_code, val, label)
        if key not in seen_amt_keys:
            seen_amt_keys.add(key)
            amounts.append(
                {
                    "currency": curr_code,
                    "value": val,
                    "raw": m.group(0).strip(),
                    "label": label,
                }
            )

    # 4. Product info
    products: list[str] = []
    for m in _SKU_RE.finditer(text):
        products.append(m.group(1).strip())
    for m in _LABELED_PRODUCT_RE.finditer(text):
        val = m.group(1).strip().strip(".,;:")
        if val:
            products.append(val)
    product_info = _dedupe_preserve(products)

    # 5. Error codes
    errors: list[str] = []
    for pat in _ERROR_CODE_PATTERNS:
        for m in pat.finditer(text):
            code = m.group(1).strip().upper()
            # Filter out false positives already captured as order IDs
            if code not in order_ids:
                errors.append(code)
    error_codes = _dedupe_preserve(errors)

    return ExtractedEntities(
        order_ids=order_ids,
        dates=dates,
        amounts=amounts,
        product_info=product_info,
        error_codes=error_codes,
    )


def _normalize_order(val: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", val.upper())


_PRODUCT_NOISE_TOKENS = frozenset({"sku", "model", "item", "part", "plan", "product"})


def _product_tokens(val: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9]+", val.lower())
        if t not in _PRODUCT_NOISE_TOKENS
    }


def compare_evidence(
    message_entities: ExtractedEntities,
    attachment_entities: ExtractedEntities,
) -> list[EvidenceConflict]:
    """Compare entities extracted from the customer message against OCR/document evidence."""
    conflicts: list[EvidenceConflict] = []

    # 1. Order IDs
    if message_entities.order_ids and attachment_entities.order_ids:
        msg_norms = {_normalize_order(x) for x in message_entities.order_ids}
        att_norms = {_normalize_order(x) for x in attachment_entities.order_ids}
        if msg_norms.isdisjoint(att_norms):
            conflicts.append(
                EvidenceConflict(
                    field="order_id",
                    message_values=message_entities.order_ids,
                    attachment_values=attachment_entities.order_ids,
                    description=(
                        f"Order ID mismatch: you mentioned {', '.join(message_entities.order_ids)}, "
                        f"but the uploaded document shows {', '.join(attachment_entities.order_ids)}."
                    ),
                )
            )

    # 2. Dates
    if message_entities.dates and attachment_entities.dates:
        if set(message_entities.dates).isdisjoint(set(attachment_entities.dates)):
            conflicts.append(
                EvidenceConflict(
                    field="date",
                    message_values=message_entities.dates,
                    attachment_values=attachment_entities.dates,
                    description=(
                        f"Date mismatch: you mentioned {', '.join(message_entities.dates)}, "
                        f"but the uploaded document shows {', '.join(attachment_entities.dates)}."
                    ),
                )
            )

    # 3. Amounts
    if message_entities.amounts and attachment_entities.amounts:
        msg_vals = [(a["currency"], a["value"]) for a in message_entities.amounts]
        att_vals = [(a["currency"], a["value"]) for a in attachment_entities.amounts]
        att_totals = [
            (a["currency"], a["value"])
            for a in attachment_entities.amounts
            if a.get("label") in ("total", "grand total", "amount due")
        ]
        msg_totals = [
            (a["currency"], a["value"])
            for a in message_entities.amounts
            if a.get("label") in ("total", "grand total", "amount due", "charged", "paid")
        ]

        if msg_totals and att_totals:
            matched = any(
                mc == ac and abs(mv - av) <= 0.01
                for mc, mv in msg_totals
                for ac, av in att_totals
            )
        else:
            matched = any(
                mc == ac and abs(mv - av) <= 0.01
                for mc, mv in msg_vals
                for ac, av in att_vals
            )

        if not matched:
            msg_amts = ", ".join(a["raw"] for a in message_entities.amounts)
            att_amts = ", ".join(a["raw"] for a in attachment_entities.amounts)
            conflicts.append(
                EvidenceConflict(
                    field="amount",
                    message_values=[f"{a['currency']} {a['value']:.2f}" for a in message_entities.amounts],
                    attachment_values=[f"{a['currency']} {a['value']:.2f}" for a in attachment_entities.amounts],
                    description=(
                        f"Amount mismatch: you mentioned {msg_amts}, "
                        f"but the uploaded document shows {att_amts}."
                    ),
                )
            )

    # 4. Product info
    if message_entities.product_info and attachment_entities.product_info:
        msg_toks = set().union(*(_product_tokens(p) for p in message_entities.product_info))
        att_toks = set().union(*(_product_tokens(p) for p in attachment_entities.product_info))
        if msg_toks and att_toks and msg_toks.isdisjoint(att_toks):
            conflicts.append(
                EvidenceConflict(
                    field="product_info",
                    message_values=message_entities.product_info,
                    attachment_values=attachment_entities.product_info,
                    description=(
                        f"Product mismatch: you mentioned {', '.join(message_entities.product_info)}, "
                        f"but the uploaded document shows {', '.join(attachment_entities.product_info)}."
                    ),
                )
            )

    # 5. Error codes
    if message_entities.error_codes and attachment_entities.error_codes:
        if set(message_entities.error_codes).isdisjoint(set(attachment_entities.error_codes)):
            conflicts.append(
                EvidenceConflict(
                    field="error_code",
                    message_values=message_entities.error_codes,
                    attachment_values=attachment_entities.error_codes,
                    description=(
                        f"Error code mismatch: you mentioned {', '.join(message_entities.error_codes)}, "
                        f"but the screenshot or document shows {', '.join(attachment_entities.error_codes)}."
                    ),
                )
            )

    return conflicts
