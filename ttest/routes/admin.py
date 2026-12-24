"""Administrator panel routes."""

from __future__ import annotations

from flask import (
    Blueprint, abort, current_app, flash, g, redirect, render_template, request,
    send_file, url_for,
)

from ..auth import admin_required
from ..service import ServiceError
from ..utils import now_ts
from ..validation import ValidationError, validate_commit_sha, validate_filename, validate_target

bp = Blueprint("admin", __name__, url_prefix="/admin")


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
    return request.remote_addr or ""


@bp.get("")
@admin_required
def dashboard():
    svc = service()
    return render_template(
        "admin/dashboard.html",
        counts=svc.db.counts(),
        worker_counts=svc.db.worker_counts(),
        recent_tests=svc.list_tests_view(limit=8),
        pending_users=[u for u in svc.db.list_users() if u["status"] == "pending"][:8],
        pending_workers=[w for w in svc.list_workers_view(include_pending=True) if w["status"] == "pending"][:8],
        audit=svc.db.list_audit(10),
        auto_targets=svc.auto_targets,
    )


@bp.get("/users")
@admin_required
def users():
    svc = service()
    return render_template("admin/users.html", users=svc.db.list_users())


@bp.post("/users/<int:user_id>/<action>")
@admin_required
def user_action(user_id: int, action: str):
    svc = service()
    target = svc.db.user_by_id(user_id)
    if target is None:
        abort(404)
    ip = client_ip()
    try:
        if action == "approve":
            svc.set_user_status(user_id, "active", g.user, ip)
            flash(f"{target['username']} approved.", "success")
        elif action == "disable":
            if user_id == g.user["id"]:
                flash("You cannot disable your own account.", "error")
            else:
                svc.set_user_status(user_id, "disabled", g.user, ip)
                flash(f"{target['username']} disabled.", "success")
        elif action == "enable":
            svc.set_user_status(user_id, "active", g.user, ip)
            flash(f"{target['username']} enabled.", "success")
        elif action == "promote":
            svc.set_user_role(user_id, "admin", g.user, ip)
            flash(f"{target['username']} is now an administrator.", "success")
        elif action == "demote":
            if user_id == g.user["id"]:
                flash("You cannot remove your own administrator role.", "error")
            else:
                svc.set_user_role(user_id, "user", g.user, ip)
                flash(f"{target['username']} is now a regular user.", "success")
        else:
            abort(404)
    except ServiceError as error:
        flash(error.message, "error")
    return redirect(request.form.get("next") or url_for("admin.users"))


@bp.get("/workers")
@admin_required
def workers():
    svc = service()
    return render_template("admin/workers.html", workers=svc.list_workers_view(include_pending=True))


@bp.post("/workers/<int:worker_id>/<action>")
@admin_required
def worker_action(worker_id: int, action: str):
    svc = service()
    worker = svc.db.worker_by_id(worker_id)
    if worker is None:
        abort(404)
    statuses = {"approve": "approved", "disable": "disabled", "enable": "approved"}
    if action not in statuses:
        abort(404)
    svc.db.set_worker_status(worker_id, statuses[action])
    svc.audit(
        g.user["username"], f"worker.{action}",
        f"worker #{worker_id} {worker['name']} ({worker['target']}) -> {statuses[action]}",
        client_ip(), int(g.user["id"]),
    )
    flash(f"Worker {worker['name']} set to {statuses[action]}.", "success")
    return redirect(request.form.get("next") or url_for("admin.workers"))


@bp.get("/tests")
@admin_required
def tests():
    svc = service()
    return render_template("admin/tests.html", tests=svc.list_tests_view(limit=200))


@bp.post("/tests/<int:test_id>/cancel")
@admin_required
def cancel_test(test_id: int):
    svc = service()
    reason = " ".join(request.form.get("reason", "").split())[:200] or "cancelled by admin"
    try:
        svc.cancel_test(
            test_id, reason, actor_user=g.user, actor=g.user["username"],
            ip=client_ip(),
        )
    except ServiceError as error:
        flash(error.message, "error")
    else:
        flash(f"Test #{test_id} cancelled.", "success")
    return redirect(request.form.get("next") or url_for("admin.tests"))


@bp.get("/builds")
@admin_required
def builds():
    svc = service()
    return render_template("admin/builds.html", builds=svc.db.list_builds(200))


@bp.post("/builds/<int:build_id>/retry")
@admin_required
def retry_build(build_id: int):
    svc = service()
    try:
        svc.retry_build(build_id, g.user, client_ip())
    except ServiceError as error:
        flash(error.message, "error")
    else:
        flash(f"Build #{build_id} queued again.", "success")
    return redirect(url_for("admin.builds"))


@bp.post("/builds/upload")
@admin_required
def upload_build():
    svc = service()
    try:
        commit = validate_commit_sha(request.form.get("commit_sha", ""))
        target = validate_target(request.form.get("target", ""))
        artifact = request.files.get("artifact")
        if artifact is None or not artifact.filename:
            raise ValidationError("choose an engine artifact to upload")
        filename = validate_filename(
            request.form.get("filename", "").strip() or artifact.filename
        )
        data = artifact.read(svc.config.build_upload_limit + 1)
        if len(data) > svc.config.build_upload_limit:
            raise ValidationError("artifact exceeds the upload limit")
        if not data:
            raise ValidationError("artifact is empty")
        result = svc.store_uploaded_build(
            commit, target, filename, data, g.user["username"], int(g.user["id"]),
            client_ip(),
        )
    except (ValidationError, ServiceError) as error:
        message = getattr(error, "message", str(error))
        flash(message, "error")
    else:
        flash(
            f"Uploaded build #{result['id']} for {commit[:12]} ({target}), "
            f"{result['size']} bytes.",
            "success",
        )
    return redirect(url_for("admin.builds"))


@bp.get("/audit")
@admin_required
def audit():
    svc = service()
    return render_template("admin/audit.html", entries=svc.db.list_audit(300))


@bp.get("/selfplay")
@admin_required
def selfplay_page():
    svc = service()
    view = svc.selfplay_state_view()
    view["all_batches"] = [
        svc.attach_selfplay_quality(row)
        for row in svc.db.list_selfplay_batches(limit=100)
    ]
    return render_template("admin/selfplay.html", view=view)


@bp.post("/selfplay/<int:batch_id>/requeue")
@admin_required
def selfplay_requeue(batch_id: int):
    svc = service()
    try:
        svc.requeue_selfplay_batch(batch_id, f"admin:{g.user['username']}", client_ip())
        flash(f"Batch #{batch_id} requeued.", "success")
    except ServiceError as error:
        flash(error.message, "error")
    return redirect(url_for("admin.selfplay_page"))


@bp.get("/nnue")
@admin_required
def nnue_page():
    svc = service()
    view = svc.nnue_state_view()
    status = request.args.get("status") or None
    if status not in ("pending", "accepted", "rejected", "promoted"):
        status = None
    candidates = svc.list_nnue_candidates(status=status)
    all_candidates = candidates if status is None else svc.list_nnue_candidates(limit=1000)
    candidate_counts = {
        "total": len(all_candidates),
        "pending": sum(1 for row in all_candidates if row["status"] == "pending"),
        "accepted": sum(1 for row in all_candidates if row["status"] == "accepted"),
    }
    return render_template(
        "admin/nnue.html",
        view=view,
        state=view["state"],
        candidates=candidates,
        candidate_counts=candidate_counts,
        candidate_status=status,
    )


@bp.get("/nnue/candidates/<int:candidate_id>/download")
@admin_required
def nnue_candidate_download(candidate_id: int):
    svc = service()
    path = svc.nnue_candidate_path(candidate_id)
    if path is None:
        abort(404)
    row = svc.db.nnue_candidate_by_id(candidate_id)
    filename = (row or {}).get("filename") or "network.nnue"
    return send_file(
        path,
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name=filename,
        max_age=0,
    )


@bp.post("/nnue/candidates/<int:candidate_id>/<action>")
@admin_required
def nnue_candidate_review(candidate_id: int, action: str):
    svc = service()
    statuses = {"accept": "accepted", "reject": "rejected", "pending": "pending"}
    if action not in statuses:
        abort(404)
    note = request.form.get("note", "")
    try:
        candidate = svc.review_nnue_candidate(
            candidate_id, statuses[action], g.user, note, client_ip()
        )
    except ServiceError as error:
        flash(error.message, "error")
    else:
        flash(
            f"Submission #{candidate['id']} marked {candidate['status']}.", "success"
        )
    return redirect(url_for("admin.nnue_page"))


@bp.post("/nnue/candidates/<int:candidate_id>/promote")
@admin_required
def nnue_candidate_promote(candidate_id: int):
    svc = service()
    note = request.form.get("note", "")
    verified = request.form.get("verified", "").strip().lower() in (
        "1", "on", "true", "yes"
    )
    tactics_verified = request.form.get("tactics_verified", "").strip().lower() in (
        "1", "on", "true", "yes"
    )
    try:
        manifest = svc.promote_nnue_candidate(
            candidate_id, g.user, note, client_ip(), verified=verified,
            tactics_verified=tactics_verified,
        )
    except ServiceError as error:
        flash(error.message, "error")
    else:
        flash(
            f"Submission #{candidate_id} promoted to official version "
            f"{manifest['version']}.",
            "success",
        )
    return redirect(url_for("admin.nnue_page"))
