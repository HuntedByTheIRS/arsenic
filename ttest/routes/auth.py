"""Registration, login, and logout routes."""

from __future__ import annotations

from flask import Blueprint, current_app, flash, g, redirect, render_template, request, session, url_for

from ..auth import (
    new_csrf_token, safe_next_url, validate_csrf, verify_password,
)
from ..service import ServiceError
from ..utils import now_ts
from ..validation import ValidationError, validate_email, validate_password, validate_username

bp = Blueprint("auth", __name__)


def service():
    return current_app.extensions["ttest"]


def client_ip() -> str:
    svc = service()
    if svc.config.trust_proxy:
        header = request.headers.get("CF-Connecting-IP", "").strip()
        if header and len(header) <= 64:
            return header
        forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        if forwarded and len(forwarded) <= 64:
            return forwarded
    return request.remote_addr or "unknown"


@bp.route("/register", methods=["GET", "POST"])
def register():
    if g.get("user") is not None:
        return redirect(url_for("main.index"))
    svc = service()
    if not svc.config.registration_enabled:
        return render_template("register.html", closed=True, values={}), 403
    values = {"username": "", "email": ""}
    error: str | None = None
    if request.method == "POST":
        ip = client_ip()
        if not current_app.extensions["ttest_rate"].allow(
            f"register:{ip}", svc.config.registration_limit_per_hour, 3600.0
        ):
            error = "Too many registration attempts. Try again later."
            return render_template("register.html", values=values, error=error), 429
        values = {
            "username": request.form.get("username", "").strip(),
            "email": request.form.get("email", "").strip(),
        }
        password = request.form.get("password", "")
        confirm = request.form.get("password_confirm", "")
        try:
            username = validate_username(values["username"])
            email = validate_email(values["email"])
            validate_password(password)
            if password != confirm:
                raise ValidationError("passwords do not match")
            if svc.db.user_by_username(username) is not None:
                raise ValidationError("that username is already registered")
            status = "active" if svc.config.auto_approve_users else "pending"
            from ..auth import hash_password

            user_id = svc.db.create_user(
                username, email, hash_password(password), "user", status, now_ts(),
                "auto" if status == "active" else "",
            )
            svc.audit(
                username, "user.register",
                f"account #{user_id} registered ({status})", ip, user_id,
            )
        except ValidationError as error_value:
            error = str(error_value)
        else:
            if status == "active":
                flash("Account created. You can sign in now.", "success")
            else:
                flash(
                    "Account created. An administrator must approve it before you can sign in.",
                    "success",
                )
            return redirect(url_for("auth.login"))
    return render_template("register.html", values=values, error=error)


@bp.route("/login", methods=["GET", "POST"])
def login():
    if g.get("user") is not None:
        return redirect(url_for("main.index"))
    svc = service()
    error: str | None = None
    username = ""
    next_url = safe_next_url(request.values.get("next"))
    if request.method == "POST":
        ip = client_ip()
        if not current_app.extensions["ttest_rate"].allow(
            f"login:{ip}", svc.config.login_limit_per_minute, 60.0
        ):
            return render_template(
                "login.html", error="Too many sign-in attempts. Try again shortly.",
                username=username, next_url=next_url,
            ), 429
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = svc.db.user_by_username(username) if username else None
        if user is None or not verify_password(user["password_hash"], password):
            error = "Invalid username or password."
        elif user["status"] == "pending":
            error = "Your account is waiting for administrator approval."
        elif user["status"] != "active":
            error = "Your account has been disabled."
        else:
            session.clear()
            session["user_id"] = int(user["id"])
            session["csrf_token"] = new_csrf_token()
            now = now_ts()
            svc.db.set_last_login(int(user["id"]), now)
            svc.audit(user["username"], "user.login", "", ip, int(user["id"]), now)
            flash(f"Welcome back, {user['username']}.", "success")
            return redirect(next_url or url_for("main.index"))
    return render_template(
        "login.html", error=error, username=username, next_url=next_url
    )


@bp.post("/logout")
def logout():
    validate_csrf()
    user = g.get("user")
    session.clear()
    if user is not None:
        flash("You have been signed out.", "success")
    return redirect(url_for("main.index"))
