"""Modular API router normalizing `/api/v1/*` and `/api/*` endpoints cleanly."""

from __future__ import annotations

from typing import Any

from ..security import AuthContext
from .handlers_commerce import handle_commerce_get, handle_commerce_post
from .handlers_ops import handle_ops_get, handle_ops_patch, handle_ops_post


def normalize_api_path(path: str) -> str:
    """Normalize versioned `/api/v1/<rest>` paths to canonical `/api/<rest>` paths."""
    if path == "/api/v1":
        return "/api"
    if path.startswith("/api/v1/"):
        return "/api/" + path[len("/api/v1/") :]
    return path


def dispatch_modular_get(
    app: Any, auth: AuthContext, path: str, params: dict[str, list[str]]
) -> tuple[int, Any] | None:
    canon = normalize_api_path(path)
    return handle_commerce_get(app, auth, canon, params) or handle_ops_get(app, auth, canon, params)


def dispatch_modular_post(
    app: Any, auth: AuthContext, path: str, body: dict[str, Any]
) -> tuple[int, Any] | None:
    canon = normalize_api_path(path)
    return handle_commerce_post(app, auth, canon, body) or handle_ops_post(app, auth, canon, body)


def dispatch_modular_patch(
    app: Any, auth: AuthContext, path: str, body: dict[str, Any]
) -> tuple[int, Any] | None:
    canon = normalize_api_path(path)
    return handle_ops_patch(app, auth, canon, body)
