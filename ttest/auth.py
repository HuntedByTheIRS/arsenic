"""Accounts, password hashing, sessions, and access decorators."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
from functools import wraps
from typing import Any, Callable

from flask import abort, flash, g, redirect, request, session, url_for

PASSWORD_SCHEME = "scrypt"
SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32
USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,31}$")


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    return (
        f"{PASSWORD_SCHEME}${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}$"
        f"{_b64(salt)}${_b64(digest)}"
    )


def verify_password(stored: str, password: str) -> bool:
    try:
        scheme, n, r, p, salt_text, digest_text = stored.split("$")
        if scheme != PASSWORD_SCHEME:
            return False
        salt = _unb64(salt_text)
        expected = _unb64(digest_text)
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def new_secret(prefix: str = "") -> str:
    return prefix + secrets.token_urlsafe(32)


def new_csrf_token() -> str:
    return secrets.token_urlsafe(32)


def safe_next_url(target: str | None) -> str | None:
    if not target:
        return None
    if not target.startswith("/") or target.startswith("//"):
        return None
    if "\r" in target or "\n" in target:
        return None
    return target


def load_user() -> None:
    g.user = None
    user_id = session.get("user_id")
    if user_id is None:
        g.csrf_token = session.get("csrf_token")
        if not g.csrf_token:
            g.csrf_token = new_csrf_token()
            session["csrf_token"] = g.csrf_token
        return
    from flask import current_app

    user = current_app.extensions["ttest"].db.user_by_id(int(user_id))
    if user is None or user["status"] != "active":
        session.clear()
        g.csrf_token = new_csrf_token()
        session["csrf_token"] = g.csrf_token
        return
    g.user = user
    g.csrf_token = session.get("csrf_token")
    if not g.csrf_token:
        g.csrf_token = new_csrf_token()
        session["csrf_token"] = g.csrf_token


def validate_csrf() -> None:
    expected = session.get("csrf_token")
    supplied = request.form.get("csrf_token", "")
    if not expected or not supplied or not hmac.compare_digest(
        str(expected), str(supplied)
    ):
        abort(400, description="Invalid or missing CSRF token")


def login_required(view: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(view)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if g.get("user") is None:
            flash("Sign in to continue.", "warning")
            next_url = request.full_path if request.query_string else request.path
            return redirect(url_for("auth.login", next=safe_next_url(next_url)))
        return view(*args, **kwargs)

    return wrapped


def admin_required(view: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(view)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if g.get("user") is None:
            flash("Sign in as an administrator to continue.", "warning")
            next_url = request.full_path if request.query_string else request.path
            return redirect(url_for("auth.login", next=safe_next_url(next_url)))
        if g.user["role"] != "admin":
            abort(403, description="Administrator access is required")
        return view(*args, **kwargs)

    return wrapped
