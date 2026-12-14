"""SlowAPI rate limiting configuration with proxy-aware IP & hashed API key bucketing."""

from fastapi import Request, status
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded

from app.config import get_settings
from app.security import extract_raw_api_key, fingerprint_api_key


def get_rate_limit_key(request: Request) -> str:
    """Bucket limits per hashed API key when present, otherwise by client IP."""
    raw_key = extract_raw_api_key(request)
    if raw_key:
        return f"key:{fingerprint_api_key(raw_key)}"

    settings = get_settings()
    if settings.trust_proxy_headers:
        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            first_ip = forwarded_for.split(",")[0].strip()
            if first_ip:
                return f"ip:{first_ip}"

    client_host = request.client.host if request.client else "unknown"
    return f"ip:{client_host}"


def create_limiter() -> Limiter:
    """Build a SlowAPI Limiter configured from current Settings."""
    settings = get_settings()
    return Limiter(
        key_func=get_rate_limit_key,
        default_limits=[settings.rate_limit_default],
        storage_uri=settings.rate_limit_storage_uri,
        enabled=settings.rate_limit_enabled,
        headers_enabled=True,
    )


limiter = create_limiter()


async def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """Return a clean JSON 429 response with Retry-After headers."""
    response = JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={
            "detail": "Rate limit exceeded. Please wait before sending more requests.",
            "limit": str(exc.detail),
        },
    )
    return request.app.state.limiter._inject_headers(response, request.state.view_rate_limit)
