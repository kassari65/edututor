"""API key authentication helpers (constant-time verification, no secret leakage)."""

import hashlib
import secrets

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings, get_settings

api_key_header_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)
bearer_scheme = HTTPBearer(auto_error=False)


def extract_raw_api_key(request: Request) -> str | None:
    """Extract client API key from `X-API-Key` or `Authorization: Bearer <token>`."""
    header_key = request.headers.get("X-API-Key")
    if header_key and header_key.strip():
        return header_key.strip()

    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token

    return None


def fingerprint_api_key(raw_key: str) -> str:
    """Return a non-reversible short hash for safe logging & rate-limit bucketing."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]


def _is_valid_key(candidate: str, valid_keys: tuple[str, ...]) -> bool:
    """Constant-time check across all configured keys (no early exit timing leak)."""
    matched = False
    for expected in valid_keys:
        if secrets.compare_digest(candidate, expected):
            matched = True
    return matched


async def verify_api_key(
    request: Request,
    x_api_key: str | None = Security(api_key_header_scheme),
    bearer: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> str:
    """FastAPI dependency enforcing client API key authentication."""
    if not settings.auth_enabled:
        return "auth-disabled"

    valid_keys = settings.valid_api_keys
    if not valid_keys:
        # Fail closed when authentication is enabled but no keys are configured.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is enabled but no API keys are configured on the server.",
        )

    candidate = (x_api_key or "").strip()
    if not candidate and bearer and bearer.credentials:
        candidate = bearer.credentials.strip()

    if not candidate or not _is_valid_key(candidate, valid_keys):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=(
                "Invalid or missing API key. "
                "Provide `X-API-Key` or `Authorization: Bearer <key>`."
            ),
            headers={"WWW-Authenticate": "Bearer"},
        )

    key_id = fingerprint_api_key(candidate)
    request.state.client_id = f"key:{key_id}"
    return key_id
