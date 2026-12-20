"""
Phase 3 token verification for memory-distiller.

Runs entirely offline: an RSA key pair is generated in-process and the module's
PyJWKClient is replaced with a stub that serves that public key, so nothing reaches
Keycloak or the network. Signature, issuer, audience, algorithm and expiry are still
checked by the real ``jwt.decode``.
"""

import datetime
import importlib
import ssl

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException

ISSUER = "https://sso.example.test/realms/users"
JWKS_URL = "https://sso.example.test/realms/users/protocol/openid-connect/certs"


@pytest.fixture(scope="module")
def keys():
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private, private.public_key()


def load_auth(monkeypatch, keys, *, stub_jwks=True, **overrides):
    """Import auth.py with verification configured, and stub out the JWKS fetch."""
    env = {
        "OIDC_ISSUER": ISSUER,
        "OIDC_JWKS_URL": JWKS_URL,
        "OIDC_AUDIENCES": "boucio-api",
    }
    env.update(overrides)
    for key in ("OIDC_ISSUER", "OIDC_JWKS_URL", "OIDC_AUDIENCES", "OIDC_ALGORITHMS"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    import auth as auth_module

    auth_module = importlib.reload(auth_module)

    if stub_jwks:
        _, public = keys

        class _Key:
            key = public

        class _StubClient:
            def get_signing_key_from_jwt(self, _token):
                return _Key()

        monkeypatch.setattr(auth_module, "_get_jwk_client", lambda: _StubClient())

    return auth_module


def sign(keys, claims=None, *, issuer=ISSUER, audience="boucio-api", ttl_seconds=300, alg="RS256"):
    private, _ = keys
    now = datetime.datetime.now(tz=datetime.UTC)
    payload = {
        "preferred_username": "martin",
        "iss": issuer,
        "aud": audience,
        "iat": now,
        "exp": now + datetime.timedelta(seconds=ttl_seconds),
    }
    payload.update(claims or {})
    key = private if alg.startswith("RS") else b"0" * 32
    return jwt.encode(payload, key, algorithm=alg, headers={"kid": "test-key"})


STAFF = {"realm_access": {"roles": ["bouc_admin"]}}


def test_accepts_a_properly_signed_token(monkeypatch, keys):
    auth = load_auth(monkeypatch, keys)
    claims = auth.verify_token(sign(keys, {"org_id": "org-1"}))
    assert claims["preferred_username"] == "martin"
    assert claims["org_id"] == "org-1"


def test_rejects_an_unsigned_alg_none_token(monkeypatch, keys):
    # What the previous decode-only implementation accepted without complaint.
    auth = load_auth(monkeypatch, keys)
    forged = jwt.encode(
        {"preferred_username": "martin", "realm_access": {"roles": ["bouc_admin"]}},
        key="",
        algorithm="none",
    )
    with pytest.raises(HTTPException) as exc:
        auth.verify_token(forged)
    assert exc.value.status_code == 401


def test_rejects_a_token_signed_by_the_wrong_key(monkeypatch, keys):
    auth = load_auth(monkeypatch, keys)
    attacker = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    token = sign((attacker, attacker.public_key()))
    with pytest.raises(HTTPException) as exc:
        auth.verify_token(token)
    assert exc.value.status_code == 401


def test_rejects_the_wrong_issuer(monkeypatch, keys):
    auth = load_auth(monkeypatch, keys)
    with pytest.raises(HTTPException) as exc:
        auth.verify_token(sign(keys, issuer="https://evil.test/realms/users"))
    assert exc.value.status_code == 401


def test_rejects_an_audience_that_is_not_boucio_api(monkeypatch, keys):
    # What Phase 2 bought: a token minted for another resource is not usable here
    # even though it is correctly signed by the same realm.
    auth = load_auth(monkeypatch, keys)
    with pytest.raises(HTTPException) as exc:
        auth.verify_token(sign(keys, audience="some-other-client"))
    assert exc.value.status_code == 401


def test_accepts_an_aud_array_that_merely_contains_boucio_api(monkeypatch, keys):
    # Real tokens carry several audiences: boucio-api, the SPA client,
    # oauth2-proxy and account.
    auth = load_auth(monkeypatch, keys)
    token = sign(keys, audience=["boucio-api", "agent-ui", "oauth2-proxy", "account"])
    assert auth.verify_token(token)["preferred_username"] == "martin"


def test_rejects_an_expired_token(monkeypatch, keys):
    auth = load_auth(monkeypatch, keys)
    with pytest.raises(HTTPException) as exc:
        auth.verify_token(sign(keys, ttl_seconds=-60))
    assert exc.value.status_code == 401


def test_rejects_an_algorithm_outside_the_allowlist(monkeypatch, keys):
    # The realm also carries hmac-generated HS256/HS512 key providers, so the set of
    # algorithms Keycloak can sign with is wider than the set this service accepts.
    auth = load_auth(monkeypatch, keys)
    with pytest.raises(HTTPException) as exc:
        auth.verify_token(sign(keys, alg="HS256"))
    assert exc.value.status_code == 401


def test_rejects_garbage(monkeypatch, keys):
    auth = load_auth(monkeypatch, keys)
    with pytest.raises(HTTPException) as exc:
        auth.verify_token("not-a-jwt")
    assert exc.value.status_code == 401


def test_require_authenticated_accepts_any_valid_token(monkeypatch, keys):
    # This is what closes /v1/distill: no role is required, only a real token.
    auth = load_auth(monkeypatch, keys)
    token = sign(keys, {"realm_access": {"roles": ["public_user"]}})
    assert auth.require_authenticated(f"Bearer {token}") == "martin"


def test_require_authenticated_401s_without_a_header(monkeypatch, keys):
    auth = load_auth(monkeypatch, keys)
    with pytest.raises(HTTPException) as exc:
        auth.require_authenticated(None)
    assert exc.value.status_code == 401


def test_require_authenticated_refuses_a_comma_joined_header(monkeypatch, keys):
    # Phase 13: the tolerance existed only for oauth2-proxy's
    # pass_authorization_header, off since 2026-11-07.
    auth = load_auth(monkeypatch, keys)
    token = sign(keys)
    with pytest.raises(HTTPException) as exc:
        auth.require_authenticated(f"Basic ignored, Bearer {token}")
    assert exc.value.status_code == 401


def test_require_authenticated_accepts_the_scheme_in_any_case(monkeypatch, keys):
    auth = load_auth(monkeypatch, keys)
    assert auth.require_authenticated(f"bearer {sign(keys)}") == "martin"


def test_require_bouc_staff_accepts_a_staff_role(monkeypatch, keys):
    auth = load_auth(monkeypatch, keys)
    assert auth.require_bouc_staff(f"Bearer {sign(keys, STAFF)}") == "martin"


def test_require_bouc_staff_403s_a_customer_admin(monkeypatch, keys):
    auth = load_auth(monkeypatch, keys)
    token = sign(keys, {"realm_access": {"roles": ["org_admin_enterprise"]}})
    with pytest.raises(HTTPException) as exc:
        auth.require_bouc_staff(f"Bearer {token}")
    assert exc.value.status_code == 403


def test_require_bouc_staff_IGNORES_x_auth_request_roles(monkeypatch, keys):
    # The whole point of the phase. The header is no longer a parameter at all, so
    # the only way to claim a staff role is to hold a token that carries one.
    auth = load_auth(monkeypatch, keys)
    import inspect

    assert "x_auth_request_roles" not in inspect.signature(auth.require_bouc_staff).parameters

    token = sign(keys, {"realm_access": {"roles": ["public_user"]}})
    with pytest.raises(HTTPException) as exc:
        auth.require_bouc_staff(f"Bearer {token}")
    assert exc.value.status_code == 403


def test_fails_closed_when_unconfigured(monkeypatch, keys):
    # The previous implementation had no such state: it always decoded. Under
    # enforcement "unconfigured" must mean reject, not accept.
    auth = load_auth(monkeypatch, keys, OIDC_JWKS_URL="")
    assert auth.is_verification_configured() is False
    with pytest.raises(HTTPException) as exc:
        auth.verify_token(sign(keys))
    assert exc.value.status_code == 401


def test_startup_assertion_names_every_missing_variable(monkeypatch, keys):
    auth = load_auth(monkeypatch, keys, OIDC_ISSUER="", OIDC_JWKS_URL="", OIDC_AUDIENCES="")
    with pytest.raises(RuntimeError) as exc:
        auth.assert_verification_configured()
    message = str(exc.value)
    assert "OIDC_ISSUER" in message
    assert "OIDC_JWKS_URL" in message
    assert "OIDC_AUDIENCES" in message


def test_startup_assertion_passes_once_configured(monkeypatch, keys):
    auth = load_auth(monkeypatch, keys)
    auth.assert_verification_configured()


@pytest.mark.parametrize(
    ("verify_ssl", "expect_relaxed"),
    [("false", True), ("true", False)],
)
def test_jwks_fetch_skips_cert_verification_only_when_asked(
    monkeypatch, keys, verify_ssl, expect_relaxed
):
    # sso.<domain> is self-signed on local and sandbox. Without this the JWKS fetch
    # fails and, now that the result is enforced, every request would 401.
    monkeypatch.setenv("VERIFY_SSL", verify_ssl)
    auth = load_auth(monkeypatch, keys, stub_jwks=False)

    client = auth._get_jwk_client()

    if expect_relaxed:
        assert client.ssl_context is not None
        assert client.ssl_context.verify_mode == ssl.CERT_NONE
        assert client.ssl_context.check_hostname is False
    else:
        assert client.ssl_context is None
