"""
Bearer-token verification for memory-distiller.

Phase 3: every inbound token is VERIFIED against the realm JWKS (signature, issuer,
audience, algorithm, expiry) before any of its claims are trusted, and ``/v1/distill``
is no longer open. Previously this module decoded without verifying, on the assumption
that the edge (Istio + oauth2-proxy) had already checked the signature. That assumption
does not hold in the mesh: this service is reachable at
``memory-distiller-chart.default.svc.cluster.local`` without passing the proxy at all.

The ``x-auth-request-roles`` fallback is gone with it. It was an ``or`` over two
authorities, which makes the service's strength the weaker of the two: with signature
verification in place it would have become the only remaining way to claim a role
without proving it.

``/health`` and ``/metrics`` stay open (probes and Prometheus).

Required config. The process refuses to start without it (see
``assert_verification_configured``, called from main.py's startup):
    OIDC_ISSUER     - expected ``iss``: the PUBLIC issuer string exactly as it appears
                      in the token, even when the keys are fetched in-cluster
    OIDC_JWKS_URL   - where to fetch the signing keys
    OIDC_AUDIENCES  - comma-separated acceptable ``aud`` values, i.e. ``boucio-api``
    OIDC_ALGORITHMS - optional, comma-separated; defaults to RS256
"""

import logging
import os
import re
import ssl

import jwt
from fastapi import Header, HTTPException
from jwt import PyJWKClient

logger = logging.getLogger(__name__)

# Mirrors BOUC_ROLES in the Node services' src/lib/roles.ts. Kept as a literal list rather
# than imported, because this service shares no code with them by design.
BOUC_ROLES = (
    "bouc_admin",
    "bouc_finance",
    "bouc_ops",
    "bouc_engineer",
    "bouc_sre",
    "bouc_user",
)

OIDC_ISSUER = os.getenv("OIDC_ISSUER", "")
OIDC_JWKS_URL = os.getenv("OIDC_JWKS_URL", "")
OIDC_AUDIENCES = [a.strip() for a in os.getenv("OIDC_AUDIENCES", "").split(",") if a.strip()]

# RFC 8725 section 3.1: verify the algorithm against an expected list rather than
# trusting the token's own header. PyJWT requires `algorithms` anyway, but the list
# matters here for a concrete reason: the realm also carries hmac-generated HS256 and
# HS512 key providers, so the set of algorithms Keycloak can sign with is wider than
# the set this service should accept. Realm defaultSignatureAlgorithm is RS256.
OIDC_ALGORITHMS = [a.strip() for a in os.getenv("OIDC_ALGORITHMS", "RS256").split(",") if a.strip()]

# sso.<domain> serves a self-signed certificate on local and sandbox. Same knob the
# rest of this service uses for outbound TLS. Without it the JWKS fetch fails and,
# now that the result is enforced, every request would 401.
VERIFY_SSL = os.getenv("VERIFY_SSL", "true").lower() == "true"

_UNAUTH_HEADERS = {"WWW-Authenticate": 'Bearer error="invalid_token"'}

_jwk_client: PyJWKClient | None = None


def is_verification_configured() -> bool:
    return bool(OIDC_ISSUER) and bool(OIDC_JWKS_URL) and bool(OIDC_AUDIENCES)


def assert_verification_configured() -> None:
    """
    Fail fast at startup rather than 401 every request, or worse, accept every request.
    Same shape as the Node services' assertVerificationConfigured.
    """
    missing = [
        name
        for name, value in (
            ("OIDC_ISSUER", OIDC_ISSUER),
            ("OIDC_JWKS_URL", OIDC_JWKS_URL),
            ("OIDC_AUDIENCES", OIDC_AUDIENCES),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            f"Token verification is not configured: {', '.join(missing)} must be set. "
            "Every inbound token is verified since Phase 3, so an unconfigured verifier "
            "can only either reject everything or trust everything."
        )


def _get_jwk_client() -> PyJWKClient:
    """Built once: PyJWKClient caches the key set and refetches on an unknown kid."""
    global _jwk_client
    if _jwk_client is None:
        ssl_context = None
        if not VERIFY_SSL and OIDC_JWKS_URL.startswith("https://"):
            ssl_context = ssl.create_default_context()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
        _jwk_client = PyJWKClient(
            OIDC_JWKS_URL,
            cache_keys=True,
            ssl_context=ssl_context,
        )
    return _jwk_client


_BEARER = re.compile(r"Bearer +(\S+)", re.IGNORECASE)


def _extract_bearer(authorization: str | None) -> str | None:
    """Exactly ``Bearer <token>``, scheme case-insensitive (RFC 7235 section 2.1).

    The comma-joined tolerance is gone (Phase 13): it existed only for oauth2-proxy's
    pass_authorization_header, off since 2026-11-07.
    """
    if not authorization:
        return None
    match = _BEARER.fullmatch(authorization.strip())
    return match.group(1) if match else None


def _unauthorized(message: str) -> HTTPException:
    return HTTPException(
        status_code=401,
        detail={"error_code": "UNAUTHORIZED", "message": message},
        headers=_UNAUTH_HEADERS,
    )


def verify_token(token: str) -> dict:
    """
    Verify a token and return its claims. Raises 401 on any failure.

    Deliberately does not distinguish the failure reason in the response body: the
    reason goes to the log, so a caller learns only that the token was not accepted.
    """
    if not is_verification_configured():
        # Fail closed. assert_verification_configured should have stopped the process
        # long before any request arrived; this is the second line of defence.
        logger.error("Rejecting a token: OIDC verification is not configured")
        raise _unauthorized("Token verification is not configured.")

    try:
        signing_key = _get_jwk_client().get_signing_key_from_jwt(token)
        return jwt.decode(
            token,
            signing_key.key,
            algorithms=OIDC_ALGORITHMS,
            audience=OIDC_AUDIENCES,
            issuer=OIDC_ISSUER,
        )
    except Exception as exc:  # noqa: BLE001 - every verification failure is a 401
        logger.warning(f"Rejected an unverifiable token: {type(exc).__name__}: {exc}")
        raise _unauthorized("Missing or invalid bearer token.") from exc


def require_authenticated(authorization: str | None = Header(None)) -> str:
    """
    FastAPI dependency. Any caller holding a valid token for this platform.
    Returns the caller's username.

    This is what closes ``/v1/distill``: agent-api-server relays the user's token on
    every trigger, so the only callers this turns away are those that could not have
    presented one.
    """
    token = _extract_bearer(authorization)
    if not token:
        raise _unauthorized("Missing or invalid bearer token.")

    claims = verify_token(token)
    username = claims.get("preferred_username") or claims.get("sub")
    if not username:
        raise _unauthorized("Token carries no subject.")
    return str(username)


def require_bouc_staff(authorization: str | None = Header(None)) -> str:
    """
    FastAPI dependency for the prompt-inspection endpoints. Returns the caller's
    username, or raises 401/403.

    Gate is any bouc.io staff role, read from the VERIFIED ``realm_access.roles``.
    Deliberately not the wider admin-portal set, which also includes ``org_admin``
    and ``org_admin_enterprise``: those are customer administrators, and prompt text
    carries the worthiness and injection-defense rules.
    """
    token = _extract_bearer(authorization)
    if not token:
        raise _unauthorized("Missing or invalid bearer token.")

    claims = verify_token(token)

    username = claims.get("preferred_username") or claims.get("sub")
    if not username:
        raise _unauthorized("Token carries no subject.")

    roles = (claims.get("realm_access") or {}).get("roles") or []
    if not any(r in BOUC_ROLES for r in roles):
        raise HTTPException(
            status_code=403,
            detail={
                "error_code": "FORBIDDEN",
                "message": "Requires a bouc.io staff role.",
            },
        )

    return str(username)
