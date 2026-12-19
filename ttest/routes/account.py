"""Signed-in user account and worker key management."""

from __future__ import annotations

from flask import Blueprint, current_app, flash, g, redirect, render_template, request, session, url_for

from ..auth import (
    hash_password, login_required, new_secret, token_hash, verify_password,
)
from ..utils import now_ts
from ..validation import ValidationError, validate_label, validate_password

bp = Blueprint("account", __name__, url_prefix="/account")


def service():
    return current_app.extensions["ttest"]


@bp.get("")
@login_required
def account():
    svc = service()
    new_token = session.pop("new_worker_token", None)
    new_token_label = session.pop("new_worker_token_label", "")
    tokens = svc.db.list_worker_tokens(int(g.user["id"]))
    workers = svc.db.user_workers(int(g.user["id"]))
    trainers = (
        svc.db.user_nnue_trainers(int(g.user["id"]))
        if svc.config.nnue_distributed_enabled
        else []
    )
    tests = svc.list_tests_view(limit=30, user_id=int(g.user["id"]))
    candidates = svc.list_nnue_candidates(
        limit=50, user_id=int(g.user["id"])
    )
    return render_template(
        "account.html",
        tokens=tokens,
        workers=workers,
        trainers=trainers,
        candidates=candidates,
        tests=tests,
        new_token=new_token,
        new_token_label=new_token_label,
    )


@bp.post("/keys")
@login_required
def create_key():
    svc = service()
    try:
        label = validate_label(request.form.get("label", "")) or "worker key"
    except ValidationError as error:
        flash(str(error), "error")
        return redirect(url_for("account.account"))
    token = new_secret("ttw_")
    token_id = svc.db.create_worker_token(
        int(g.user["id"]), label, token_hash(token), now_ts()
    )
    svc.audit(
        g.user["username"], "worker_key.create",
        f"key #{token_id} {label}",
        request.headers.get("CF-Connecting-IP") or request.remote_addr or "",
        int(g.user["id"]),
    )
    session["new_worker_token"] = token
    session["new_worker_token_label"] = label
    flash("Worker key created. Copy it now; it is only shown once.", "success")
    return redirect(url_for("account.account"))


@bp.post("/password")
@login_required
def change_password():
    svc = service()
    current = request.form.get("current_password", "")
    new = request.form.get("new_password", "")
    confirm = request.form.get("new_password_confirm", "")
    if not verify_password(g.user["password_hash"], current):
        flash("Current password is incorrect.", "error")
        return redirect(url_for("account.account"))
    try:
        validate_password(new)
        if new != confirm:
            raise ValidationError("new passwords do not match")
    except ValidationError as error:
        flash(str(error), "error")
        return redirect(url_for("account.account"))
    svc.db.set_user_password(int(g.user["id"]), hash_password(new))
    svc.audit(
        g.user["username"], "user.password", "",
        request.headers.get("CF-Connecting-IP") or request.remote_addr or "",
        int(g.user["id"]),
    )
    flash("Password changed.", "success")
    return redirect(url_for("account.account"))


@bp.post("/keys/<int:key_id>/revoke")
@login_required
def revoke_key(key_id: int):
    svc = service()
    if svc.db.revoke_worker_token(key_id, int(g.user["id"]), now_ts()):
        svc.audit(
            g.user["username"], "worker_key.revoke", f"key #{key_id}",
            request.headers.get("CF-Connecting-IP") or request.remote_addr or "",
            int(g.user["id"]),
        )
        flash("Worker key revoked.", "success")
    else:
        flash("Worker key was already revoked or does not exist.", "warning")
    return redirect(url_for("account.account"))
