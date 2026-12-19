"""Public NNUE training page and trainer worker API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import (
    Blueprint, Response, abort, current_app, jsonify, render_template, request,
    send_file,
)
from flask import g

from .. import nnue
from ..service import ServiceError
from ..utils import now_ts
from ..validation import ValidationError
from .api import bearer_token, client_ip, rate_limit

bp = Blueprint("nnue", __name__)
nnue_api_bp = Blueprint("nnue_api", __name__, url_prefix="/api/nnue")


def service():
    return current_app.extensions["ttest"]


@bp.get("/nnue")
def page():
    svc = service()
    view = svc.nnue_state_view()
    return render_template("nnue.html", view=view)


def require_distributed() -> None:
    if not service().config.nnue_distributed_enabled:
        abort(404)


@bp.get("/nnue/weights/arsenic.nnue")
def download_nnue():
    svc = service()
    path = svc.nnue_local_nnue_path()
    if path is None:
        abort(404)
    return send_file(
        path,
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name="arsenic.nnue",
        max_age=0,
    )


@bp.get("/nnue/manifest.json")
def download_manifest():
    svc = service()
    path = svc.nnue_local_manifest_path()
    if path is None:
        abort(404)
    return send_file(
        path,
        mimetype="application/json",
        as_attachment=False,
        download_name="manifest.json",
        max_age=0,
    )


@bp.get("/worker/nnue_worker.py")
def download_trainer_worker():
    require_distributed()
    source = Path(__file__).resolve().parent.parent / "nnue_worker.py"
    if not source.is_file():
        abort(404)
    return send_file(
        source,
        mimetype="text/x-python; charset=utf-8",
        as_attachment=True,
        download_name="nnue_worker.py",
        max_age=0,
    )


@bp.get("/worker/arsenic_nnue.py")
def download_offline_nnue_tool():
    source = service().config.nnue_train_script
    if not source.is_file():
        abort(404)
    return send_file(
        source,
        mimetype="text/x-python; charset=utf-8",
        as_attachment=True,
        download_name="arsenic_nnue.py",
        max_age=0,
    )


@bp.get("/worker/nnue_requirements.txt")
def download_nnue_requirements():
    source = service().config.nnue_requirements_path
    if not source.is_file():
        abort(404)
    return send_file(
        source,
        mimetype="text/plain; charset=utf-8",
        as_attachment=True,
        download_name="nnue_requirements.txt",
        max_age=0,
    )


@bp.get("/worker/nnue_train.py")
def download_trainer_library():
    require_distributed()
    source = service().config.nnue_train_script.parent / "train.py"
    if not source.is_file():
        abort(404)
    return send_file(
        source,
        mimetype="text/x-python; charset=utf-8",
        as_attachment=True,
        download_name="nnue_train.py",
        max_age=0,
    )


def trainer_auth() -> dict[str, Any]:
    trainer = service().nnue_trainer_for_token(bearer_token())
    if trainer is None:
        abort(401, description="trainer authentication required")
    return trainer


def json_body(required: bool = True) -> dict[str, Any]:
    payload = request.get_json(silent=True)
    if payload is None:
        if required:
            raise ValidationError("JSON object body is required")
        return {}
    if not isinstance(payload, dict):
        raise ValidationError("JSON body must be an object")
    return payload


@nnue_api_bp.post("/register")
def register() -> Any:
    require_distributed()
    svc = service()
    rate_limit("nnue_register", svc.config.registration_limit_per_hour, 3600.0)
    try:
        payload = json_body()
        result = svc.register_nnue_trainer(payload, client_ip())
    except ValidationError as error:
        return jsonify({"error": str(error)}), 400
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify(result), 201


@nnue_api_bp.post("/heartbeat")
def heartbeat() -> Any:
    require_distributed()
    svc = service()
    trainer = trainer_auth()
    rate_limit("nnue_heartbeat", svc.config.rate_limit_per_minute * 4)
    try:
        result = svc.nnue_trainer_heartbeat(trainer, client_ip())
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify(result)


@nnue_api_bp.post("/claim")
def claim() -> Any:
    require_distributed()
    svc = service()
    trainer = trainer_auth()
    rate_limit("nnue_claim", svc.config.rate_limit_per_minute * 2)
    svc.db.touch_nnue_trainer(int(trainer["id"]), now_ts(), client_ip())
    try:
        result = svc.claim_for_nnue_trainer(trainer)
    except ServiceError as error:
        body = {"error": error.message}
        if trainer["status"] == "pending":
            body["status"] = "pending"
        return jsonify(body), error.status
    return jsonify(result)


@nnue_api_bp.post("/tasks/<int:task_id>/heartbeat")
def task_heartbeat(task_id: int) -> Any:
    require_distributed()
    svc = service()
    trainer = trainer_auth()
    rate_limit("nnue_task_heartbeat", svc.config.rate_limit_per_minute * 4)
    try:
        result = svc.nnue_task_heartbeat(trainer, task_id)
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify(result)


@nnue_api_bp.post("/tasks/<int:task_id>/fail")
def task_fail(task_id: int) -> Any:
    require_distributed()
    svc = service()
    trainer = trainer_auth()
    rate_limit("nnue_task_fail", svc.config.rate_limit_per_minute * 2)
    try:
        payload = json_body(required=False)
        error_text = str(payload.get("error", "trainer failed"))[:1000]
        result = svc.nnue_task_fail(trainer, task_id, error_text)
    except ValidationError as error:
        return jsonify({"error": str(error)}), 400
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify(result)


@nnue_api_bp.post("/tasks/<int:task_id>/result")
def task_result(task_id: int) -> Any:
    require_distributed()
    svc = service()
    trainer = trainer_auth()
    rate_limit("nnue_result", svc.config.rate_limit_per_minute * 2)
    try:
        payload = json_body()
        result = svc.submit_nnue_result(trainer, task_id, payload)
    except ValidationError as error:
        return jsonify({"error": str(error)}), 400
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    if result.get("accepted"):
        svc.db.touch_nnue_trainer(int(trainer["id"]), now_ts(), client_ip())
    return jsonify(result)


@nnue_api_bp.get("/tasks/<int:task_id>/data")
def task_data(task_id: int) -> Any:
    require_distributed()
    svc = service()
    trainer = trainer_auth()
    rate_limit("nnue_task_data", svc.config.rate_limit_per_minute * 2)
    try:
        text, positions = svc.nnue_dataset_slice(trainer, task_id)
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return Response(
        text,
        mimetype="text/plain; charset=utf-8",
        headers={
            "X-Positions": str(positions),
            "Cache-Control": "no-store",
        },
    )


@nnue_api_bp.post("/submit")
def submit_offline_network() -> Any:
    svc = service()
    owner = svc.nnue_submitter_for_key(bearer_token())
    if owner is None:
        return jsonify({"error": "a valid account worker key is required"}), 401
    rate_limit("nnue_submit", svc.config.rate_limit_per_minute, 60.0)
    try:
        payload = json_body()
        candidate = svc.submit_nnue_candidate(payload, owner, client_ip())
    except ValidationError as error:
        return jsonify({"error": str(error)}), 400
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify(
        {
            "id": int(candidate["id"]),
            "status": candidate["status"],
            "sha256": candidate["sha256"],
            "hidden": int(candidate["hidden"]),
            "size": int(candidate["size"]),
        }
    ), 201


@nnue_api_bp.get("/weights/<int:version>")
def task_weights(version: int) -> Any:
    require_distributed()
    svc = service()
    trainer = trainer_auth()
    rate_limit("nnue_weights", svc.config.rate_limit_per_minute)
    if trainer["owner_status"] != "active" or trainer["status"] != "approved":
        return jsonify({"error": "trainer is not approved"}), 403
    try:
        path = svc.nnue_weights_file(version)
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    response = send_file(
        path,
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name=path.name,
        max_age=0,
    )
    response.headers["X-Checksum-Sha256"] = nnue.sha256_file(path)
    return response
