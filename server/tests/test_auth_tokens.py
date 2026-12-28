"""Token checks: a Supabase outage must not look like a bad login."""

import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import HTTPException

from server.api import auth
from server.api.config import Settings

KEY = ec.generate_private_key(ec.SECP256R1())
SETTINGS = Settings(supabase_jwks_url="https://example.invalid/jwks")


def _token(**claims):
    return jwt.encode({"sub": "u1", "aud": SETTINGS.supabase_jwt_audience,
                       "exp": time.time() + 60, **claims}, KEY, algorithm="ES256")


class _Client:
    def __init__(self, error=None):
        self.error = error

    def get_signing_key_from_jwt(self, token):
        if self.error:
            raise self.error
        return type("K", (), {"key": KEY.public_key()})


def _check(monkeypatch, token, error=None):
    monkeypatch.setattr(auth, "_jwks_client", lambda url: _Client(error))
    return auth._verify_supabase_jwt(token, SETTINGS)


def test_good_token(monkeypatch):
    assert _check(monkeypatch, _token()) == "u1"


def test_small_clock_difference_is_fine(monkeypatch):
    assert _check(monkeypatch, _token(exp=time.time() - 5)) == "u1"


@pytest.mark.parametrize("token", [_token(exp=time.time() - 120), _token(aud="other"), "junk"])
def test_bad_tokens_are_401(monkeypatch, token):
    with pytest.raises(HTTPException) as e:
        _check(monkeypatch, token)
    assert e.value.status_code == 401


def test_supabase_outage_is_503_not_401(monkeypatch):
    with pytest.raises(HTTPException) as e:
        _check(monkeypatch, _token(), jwt.PyJWKClientConnectionError("down"))
    assert e.value.status_code == 503
