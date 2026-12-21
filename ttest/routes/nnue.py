"""Public NNUE page and offline network submission API."""

from __future__ import annotations

from typing import Any

from flask import (
    Blueprint, abort, current_app, jsonify, render_template, request, send_file,
)

from ..service import ServiceError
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


@bp.get("/worker/arsenic_nnue.py")
def download_offline_nnue_helper():
    source = service().config.nnue_helper_script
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


@nnue_api_bp.get("/lineage/<sha256>")
def network_lineage(sha256: str) -> Any:
    view = service().nnue_lineage_view(sha256)
    if view is None:
        return jsonify({"error": "network not found"}), 404
    public_statuses = {"accepted", "promoted", "official"}
    view["candidates"] = [
        candidate for candidate in view["candidates"]
        if candidate["status"] in public_statuses
    ]
    view["ancestors"] = [
        {
            "sha256": entry.get("sha256", ""),
            "kind": entry.get("kind", "unknown"),
        }
        for entry in view["ancestors"]
    ]
    return jsonify(view)


@nnue_api_bp.post("/submit")
def submit_offline_network() -> Any:
    svc = service()
    try:
        owner = svc.nnue_submitter_for_key(bearer_token())
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    rate_limit("nnue_submit", svc.config.rate_limit_per_minute, 60.0)
    try:
        payload = request.get_json(silent=True)
        if payload is None:
            raise ValidationError("JSON object body is required")
        if not isinstance(payload, dict):
            raise ValidationError("JSON body must be an object")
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
