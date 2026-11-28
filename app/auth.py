"""Password hashing and short-lived HS256 JWT authentication."""
import base64
import hashlib
import hmac
import logging
import secrets
import threading
import time
from collections import defaultdict, deque

import jwt
from fastapi import HTTPException, Request

from .config import settings
from .conversations import conversations

logger = logging.getLogger(__name__)
_PASSWORD_ITERATIONS = 600_000
_DEV_JWT_SECRET = secrets.token_bytes(48)
_warned_dev_key = False
_login_failures = defaultdict(deque)
_login_failures_lock = threading.Lock()
_LOGIN_WINDOW_SECONDS = 900
_LOGIN_FAILURE_LIMIT = 8


def _b64encode(value):
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _b64decode(value):
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def normalize_email(email):
    value = email.strip().casefold()
    if (
        len(value) > 254
        or value.count("@") != 1
        or any(character.isspace() for character in value)
    ):
        raise ValueError("Enter a valid email address")
    local, domain = value.rsplit("@", 1)
    if not local or "." not in domain or domain.startswith(".") or domain.endswith("."):
        raise ValueError("Enter a valid email address")
    return value


def hash_password(password):
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PASSWORD_ITERATIONS
    )
    return "pbkdf2_sha256${}${}${}".format(
        _PASSWORD_ITERATIONS,
        _b64encode(salt),
        _b64encode(digest),
    )


def verify_password(password, encoded):
    try:
        algorithm, rounds, salt, expected = encoded.split("$", 3)
        iterations = int(rounds)
        if algorithm != "pbkdf2_sha256" or not 100_000 <= iterations <= 1_000_000:
            return False
        actual = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            _b64decode(salt),
            iterations,
        )
        return hmac.compare_digest(actual, _b64decode(expected))
    except (AttributeError, TypeError, ValueError):
        hashlib.pbkdf2_hmac(
            "sha256",
            str(password).encode("utf-8"),
            secrets.token_bytes(16),
            _PASSWORD_ITERATIONS,
        )
        return False


def check_login_attempt(email, now=None):
    current_time = time.monotonic() if now is None else now
    with _login_failures_lock:
        for key, attempts in list(_login_failures.items()):
            while attempts and attempts[0] <= current_time - _LOGIN_WINDOW_SECONDS:
                attempts.popleft()
            if not attempts:
                _login_failures.pop(key, None)
        failures = _login_failures.get(email, ())
        if len(failures) >= _LOGIN_FAILURE_LIMIT:
            raise HTTPException(status_code=429, detail="Too many sign-in attempts. Try again later.")


def record_login_failure(email, success=False, now=None):
    current_time = time.monotonic() if now is None else now
    with _login_failures_lock:
        if success:
            _login_failures.pop(email, None)
            return
        failures = _login_failures[email]
        failures.append(current_time)
        if len(_login_failures) > 10_000:
            oldest = next(iter(_login_failures))
            _login_failures.pop(oldest, None)


def _jwt_secret():
    global _warned_dev_key
    configured = settings.jwt_secret_key.strip()
    if len(configured) >= 32:
        return configured.encode("utf-8")
    if settings.environment.casefold() in {"prod", "production"}:
        raise RuntimeError("JWT_SECRET_KEY must contain at least 32 characters in production")
    if not _warned_dev_key:
        logger.warning("Using an ephemeral development JWT key; configure JWT_SECRET_KEY for stable sessions")
        _warned_dev_key = True
    return _DEV_JWT_SECRET


def validate_auth_configuration():
    _jwt_secret()


def create_access_token(user_id, now=None):
    issued_at = int(time.time() if now is None else now)
    payload = {
        "iss": "pccoe-knowledge-assistant",
        "sub": str(user_id),
        "iat": issued_at,
        "exp": issued_at + max(5, settings.jwt_token_ttl_minutes) * 60,
    }
    return jwt.encode(payload, _jwt_secret(), algorithm="HS256")


def decode_access_token(token, now=None):
    try:
        options = {"verify_exp": now is None, "verify_iat": now is None}
        payload = jwt.decode(
            token,
            _jwt_secret(),
            algorithms=["HS256"],
            issuer="pccoe-knowledge-assistant",
            options=options,
        )
        current_time = int(time.time() if now is None else now)
        subject = payload.get("sub")
        if (
            payload.get("iss") != "pccoe-knowledge-assistant"
            or not isinstance(subject, str)
            or not subject.isdigit()
            or not isinstance(payload.get("exp"), int)
            or not isinstance(payload.get("iat"), int)
            or payload["exp"] <= current_time
            or payload["iat"] > current_time + 60
        ):
            raise ValueError("Invalid token claims")
        return int(subject)
    except (jwt.InvalidTokenError, ValueError, TypeError, KeyError):
        raise HTTPException(status_code=401, detail="Authentication required") from None


def current_user(request: Request):
    token = request.cookies.get(settings.jwt_cookie_name, "")
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required")
    user_id = decode_access_token(token)
    user = conversations.user_by_id(user_id)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    return user


def set_auth_cookie(response, token):
    response.set_cookie(
        key=settings.jwt_cookie_name,
        value=token,
        max_age=max(5, settings.jwt_token_ttl_minutes) * 60,
        httponly=True,
        secure=settings.environment.casefold() in {"prod", "production"},
        samesite="lax",
        path="/",
    )


def clear_auth_cookie(response):
    response.delete_cookie(
        key=settings.jwt_cookie_name,
        httponly=True,
        secure=settings.environment.casefold() in {"prod", "production"},
        samesite="lax",
        path="/",
    )
