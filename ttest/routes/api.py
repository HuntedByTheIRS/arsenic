"""JSON API for the admin CLI, workers, and GitHub webhooks."""

from __future__ import annotations

import hmac
import hashlib
import os
from pathlib import Path
from typing import Any

from flask import (
    Blueprint, abort, current_app, jsonify, request, send_file,
)

from ..service import ServiceError
from ..utils import now_ts
from ..validation import (
    ValidationError, validate_commit_sha, validate_filename, validate_target,
)

api_bp = Blueprint("api_admin", __name__, url_prefix="/api/admin")
worker_bp = Blueprint("worker_api", __name__, url_prefix="/api/worker")
github_bp = Blueprint("github", __name__)


def service():
    return current_app.extensions["ttest"]


def client_ip() -> str:
    svc = service()
    if svc.config.trust_proxy and request.remote_addr in ("127.0.0.1", "::1"):
        header = request.headers.get("CF-Connecting-IP", "").strip()
        if header and len(header) <= 64:
            return header
        forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        if forwarded and len(forwarded) <= 64:
            return forwarded
    return request.remote_addr or "unknown"


def rate_limit(
    key: str, limit: int, window: float = 60.0, identity: str = ""
) -> None:
    limiter = current_app.extensions["ttest_rate"]
    bucket = f"{key}:{client_ip()}"
    if identity:
        bucket += ":" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    if not limiter.allow(bucket, limit, window):
        abort(429, description="rate limit exceeded")


def bearer_token() -> str:
    header = request.headers.get("Authorization", "")
    if header.startswith("Bearer "):
        return header[7:].strip()
    return request.headers.get("X-Admin-Token", "").strip()


@api_bp.before_request
def admin_api_auth() -> None:
    svc = service()
    configured = svc.config.admin_token
    supplied = bearer_token()
    if not configured or not supplied or not hmac.compare_digest(
        configured.encode("utf-8"), supplied.encode("utf-8")
    ):
        abort(401, description="admin authentication required")


def json_body(required: bool = True) -> dict[str, Any]:
    payload = request.get_json(silent=True)
    if payload is None:
        if required:
            raise ValidationError("JSON object body is required")
        return {}
    if not isinstance(payload, dict):
        raise ValidationError("JSON body must be an object")
    return payload


@api_bp.errorhandler(ValidationError)
def handle_validation(error: ValidationError) -> Any:
    return jsonify({"error": str(error)}), 400


@api_bp.get("/users")
def admin_users() -> Any:
    users = []
    for user in service().db.list_users():
        users.append(
            {
                "id": user["id"],
                "username": user["username"],
                "email": user["email"],
                "role": user["role"],
                "status": user["status"],
                "created_at": user["created_at"],
                "approved_at": user["approved_at"],
                "approved_by": user["approved_by"],
                "last_login_at": user["last_login_at"],
                "worker_count": user["worker_count"],
            }
        )
    return jsonify({"users": users})


@api_bp.post("/users")
def admin_create_user() -> Any:
    svc = service()
    try:
        payload = json_body()
        role = str(payload.get("role", "user"))
        status = str(payload.get("status", "active"))
        if role not in ("user", "admin"):
            raise ValidationError("role must be user or admin")
        if status not in ("active", "pending", "disabled"):
            raise ValidationError("status must be active, pending, or disabled")
        user = svc.create_user(
            str(payload.get("username", "")),
            str(payload.get("password", "")),
            str(payload.get("email", "")),
            role,
            status,
            "admin-api",
        )
    except ValidationError as error:
        return jsonify({"error": str(error)}), 400
    svc.audit(
        "admin-api", "user.create",
        f"user #{user['id']} {user['username']} role={user['role']} status={user['status']}",
        client_ip(),
    )
    return jsonify({"user": _public_user(user)}), 201


def _public_user(user: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": user["id"],
        "username": user["username"],
        "email": user["email"],
        "role": user["role"],
        "status": user["status"],
        "created_at": user["created_at"],
        "approved_at": user.get("approved_at"),
        "approved_by": user.get("approved_by", ""),
    }


@api_bp.post("/tests")
def admin_create_test() -> Any:
    svc = service()
    try:
        payload = json_body()
        test = svc.create_test(
            payload, actor="admin-api", ip=client_ip()
        )
    except ValidationError as error:
        return jsonify({"error": str(error)}), 400
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify({"test": svc.serialize_test(int(test["id"]))}), 201


@api_bp.post("/tests/<int:test_id>/cancel")
def admin_cancel_test(test_id: int) -> Any:
    svc = service()
    payload = json_body(required=False)
    reason = " ".join(str(payload.get("reason", "cancelled by admin")).split())[:200]
    try:
        test = svc.cancel_test(test_id, reason, actor="admin-api", ip=client_ip())
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify({"test": svc.serialize_test(int(test["id"]))})


@api_bp.put("/builds/<commit>/<target>")
def admin_upload_build(commit: str, target: str) -> Any:
    svc = service()
    try:
        commit = validate_commit_sha(commit)
        target = validate_target(target)
        filename = request.headers.get("X-Filename", "").strip() or (
            "arsenic.exe" if target.startswith("windows-") else "arsenic"
        )
        filename = validate_filename(filename)
        data = request.get_data(cache=False)
        if len(data) > svc.config.build_upload_limit:
            return jsonify({"error": "artifact exceeds the upload limit"}), 413
        result = svc.store_uploaded_build(
            commit, target, filename, data, "admin-api", None, client_ip()
        )
    except ValidationError as error:
        return jsonify({"error": str(error)}), 400
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify(result)


@api_bp.post("/telemetry")
def admin_import_telemetry() -> Any:
    svc = service()
    try:
        payload = json_body()
        run = svc.store_telemetry_run(payload, "admin-api", client_ip())
    except ValidationError as error:
        return jsonify({"error": str(error)}), 400
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify({"run": run}), 201


@api_bp.get("/telemetry")
def admin_list_telemetry() -> Any:
    svc = service()
    return jsonify({"runs": svc.list_telemetry_runs(100)})


@api_bp.get("/telemetry/compare")
def admin_compare_telemetry() -> Any:
    svc = service()
    try:
        baseline_id = int(request.args.get("baseline", "0"))
        candidate_id = int(request.args.get("candidate", "0"))
    except ValueError:
        return jsonify({"error": "baseline and candidate run ids must be integers"}), 400
    try:
        comparison = svc.telemetry_comparison(baseline_id, candidate_id)
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify(comparison)


@api_bp.post("/bisects")
def admin_create_bisect() -> Any:
    svc = service()
    try:
        payload = json_body()
        result = svc.create_bisect(payload, actor="admin-api", ip=client_ip())
    except (ValidationError, ServiceError) as error:
        message = getattr(error, "message", str(error))
        status = getattr(error, "status", 400)
        return jsonify({"error": message}), status
    return jsonify({"bisect": result}), 201


@api_bp.get("/bisects")
def admin_list_bisects() -> Any:
    svc = service()
    return jsonify({"bisects": svc.list_bisects(100)})


@api_bp.get("/bisects/<int:bisect_id>")
def admin_get_bisect(bisect_id: int) -> Any:
    bisect = service().get_bisect(bisect_id)
    if bisect is None:
        return jsonify({"error": "bisect not found"}), 404
    return jsonify({"bisect": bisect})


@api_bp.post("/bisects/<int:bisect_id>/cancel")
def admin_cancel_bisect(bisect_id: int) -> Any:
    svc = service()
    payload = json_body(required=False)
    reason = " ".join(str(payload.get("reason", "cancelled by admin")).split())[:200]
    try:
        bisect = svc.cancel_bisect(
            bisect_id, reason, actor="admin-api", ip=client_ip()
        )
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify({"bisect": bisect})


@api_bp.post("/nnue/tournaments")
def admin_create_nnue_tournament() -> Any:
    svc = service()
    try:
        payload = json_body()
        result = svc.create_nnue_tournament(
            payload, actor="admin-api", ip=client_ip()
        )
    except (ValidationError, ServiceError) as error:
        message = getattr(error, "message", str(error))
        status = getattr(error, "status", 400)
        return jsonify({"error": message}), status
    return jsonify({"tournament": result}), 201


@api_bp.get("/nnue/tournaments")
def admin_list_nnue_tournaments() -> Any:
    svc = service()
    return jsonify({"tournaments": svc.list_nnue_tournaments(100)})


@api_bp.get("/nnue/tournaments/<int:tournament_id>")
def admin_get_nnue_tournament(tournament_id: int) -> Any:
    tournament = service().get_nnue_tournament(tournament_id)
    if tournament is None:
        return jsonify({"error": "tournament not found"}), 404
    return jsonify({"tournament": tournament})


@api_bp.post("/nnue/tournaments/<int:tournament_id>/cancel")
def admin_cancel_nnue_tournament(tournament_id: int) -> Any:
    svc = service()
    payload = json_body(required=False)
    reason = " ".join(str(payload.get("reason", "cancelled by admin")).split())[:200]
    try:
        tournament = svc.cancel_nnue_tournament(
            tournament_id, reason, actor="admin-api", ip=client_ip()
        )
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify({"tournament": tournament})


# ----------------------------------------------------------------------
# Worker API
# ----------------------------------------------------------------------
def _worker() -> dict[str, Any]:
    svc = service()
    token = bearer_token()
    worker = svc.worker_for_token(token)
    if worker is None:
        abort(401, description="worker authentication required")
    return worker


@worker_bp.post("/register")
def worker_register() -> Any:
    svc = service()
    rate_limit("register", svc.config.registration_limit_per_hour, 3600.0)
    try:
        payload = json_body()
        result = svc.register_worker(payload, client_ip())
    except ValidationError as error:
        return jsonify({"error": str(error)}), 400
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify(result), 201


@worker_bp.post("/heartbeat")
def worker_heartbeat() -> Any:
    svc = service()
    worker = _worker()
    rate_limit("heartbeat", svc.config.rate_limit_per_minute * 4)
    try:
        result = svc.worker_heartbeat(worker, client_ip())
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify(result)


@worker_bp.post("/claim")
def worker_claim() -> Any:
    svc = service()
    worker = _worker()
    rate_limit("claim", svc.config.rate_limit_per_minute * 2)
    now = now_ts()
    svc.db.touch_worker(int(worker["id"]), now, client_ip())
    try:
        claim = svc.claim_for_worker(worker)
    except ServiceError as error:
        body = {"error": error.message}
        if worker["status"] == "pending":
            body["status"] = "pending"
        return jsonify(body), error.status
    return jsonify(claim)


@worker_bp.post("/chunk/<int:chunk_id>/heartbeat")
def worker_chunk_heartbeat(chunk_id: int) -> Any:
    svc = service()
    worker = _worker()
    rate_limit("chunk_heartbeat", svc.config.rate_limit_per_minute * 4)
    if worker["owner_status"] != "active" or worker["status"] != "approved":
        return jsonify({"error": "worker is not approved"}), 403
    now = now_ts()
    svc.db.touch_worker(int(worker["id"]), now, client_ip())
    result = svc.db.heartbeat_chunk(
        chunk_id, int(worker["id"]), svc.config.lease_seconds, now
    )
    status = int(result.pop("http", 200))
    return jsonify(result), status


@worker_bp.post("/chunk/<int:chunk_id>/result")
def worker_chunk_result(chunk_id: int) -> Any:
    svc = service()
    worker = _worker()
    rate_limit("result", svc.config.rate_limit_per_minute * 2)
    if worker["owner_status"] != "active" or worker["status"] != "approved":
        return jsonify({"error": "worker is not approved"}), 403
    try:
        payload = json_body()
    except ValidationError as error:
        return jsonify({"error": str(error)}), 400
    result = svc.submit_result(worker, chunk_id, payload)
    status = int(result.pop("http", 200))
    if result.get("ok") and result.get("accepted"):
        svc.db.touch_worker(int(worker["id"]), now_ts(), client_ip())
    return jsonify(result), status


@worker_bp.get("/builds/<int:build_id>")
def worker_build_download(build_id: int) -> Any:
    svc = service()
    worker = _worker()
    rate_limit("download", svc.config.rate_limit_per_minute)
    if worker["owner_status"] != "active" or worker["status"] != "approved":
        return jsonify({"error": "worker is not approved"}), 403
    build = svc.db.build_by_id(build_id)
    if build is None or build["status"] != "ready" or not build["rel_path"]:
        return jsonify({"error": "build not found"}), 404
    data_root = svc.config.data_dir.resolve()
    source = (svc.config.data_dir / build["rel_path"]).resolve()
    try:
        source.relative_to(data_root)
    except ValueError:
        return jsonify({"error": "invalid build path"}), 404
    if not source.is_file():
        return jsonify({"error": "build artifact is missing"}), 404
    response = send_file(
        source,
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name=build["filename"],
        max_age=0,
    )
    response.headers["X-Checksum-Sha256"] = build["sha256"]
    return response


@worker_bp.get("/nnue/<int:network_id>")
def worker_network_download(network_id: int) -> Any:
    svc = service()
    worker = _worker()
    rate_limit("download", svc.config.rate_limit_per_minute)
    if worker["owner_status"] != "active" or worker["status"] != "approved":
        return jsonify({"error": "worker is not approved"}), 403
    descriptor = svc.nnue_network_descriptor(network_id)
    source = svc.nnue_network_path(network_id)
    if descriptor is None or source is None or not source.is_file():
        return jsonify({"error": "network not found"}), 404
    response = send_file(
        source,
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name=descriptor["filename"],
        max_age=0,
    )
    response.headers["X-Checksum-Sha256"] = descriptor["sha256"]
    return response


# ----------------------------------------------------------------------
# GitHub webhook
# ----------------------------------------------------------------------
@github_bp.post("/github/webhook")
def github_webhook() -> Any:
    svc = service()
    body = request.get_data(cache=False)
    if len(body) > 2_000_000:
        return jsonify({"error": "webhook body too large"}), 413
    event = request.headers.get("X-GitHub-Event", "")
    signature = request.headers.get("X-Hub-Signature-256", "")
    status, result = svc.handle_webhook(event, signature, body)
    return jsonify(result), status
