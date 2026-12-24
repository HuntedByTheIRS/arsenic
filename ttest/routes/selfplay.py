"""Public self-play dataset pages, downloads, and contributor API."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from flask import (
    Blueprint, Response, abort, current_app, jsonify, render_template, request,
    send_file,
)

from ..selfplay_quality import parse_quality_json
from ..service import ServiceError
from ..utils import now_ts
from ..validation import ValidationError
from .api import bearer_token, client_ip, rate_limit

bp = Blueprint("selfplay", __name__)
selfplay_api_bp = Blueprint("selfplay_api", __name__, url_prefix="/api/selfplay")


def service():
    return current_app.extensions["ttest"]


@bp.get("/selfplay")
def page():
    view = service().selfplay_state_view()
    return render_template("selfplay.html", view=view)


def _manifest_response(payload: dict[str, Any]) -> Any:
    import hashlib

    body = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    etag = hashlib.sha256(body.encode("utf-8")).hexdigest()[:32]
    headers = {"Cache-Control": "no-cache", "ETag": f'"{etag}"'}
    if request.if_none_match and etag in request.if_none_match:
        return Response(status=304, headers=headers)
    response = Response(body, mimetype="application/json", headers=headers)
    return response


@bp.get("/selfplay/manifest.json")
def download_manifest():
    return _manifest_response(service().selfplay_manifest())


@bp.get("/selfplay/quality.json")
def download_quality():
    return api_quality()


@bp.get("/selfplay/axcp/manifest.json")
def download_axcp_manifest():
    path = service().selfplay_axcp_path("manifest.json")
    if path is None:
        abort(404)
    return send_file(
        path,
        mimetype="application/json",
        as_attachment=False,
        max_age=0,
    )


@bp.get("/selfplay/axcp/index/<name>")
def download_axcp_index(name: str):
    if "/" in name or "\\" in name:
        abort(404)
    path = service().selfplay_axcp_path(f"index/{name}")
    if path is None:
        abort(404)
    return send_file(
        path,
        mimetype="application/json",
        as_attachment=False,
        max_age=0,
    )


@bp.get("/selfplay/contributors.json")
def download_contributors():
    path = service().selfplay_contributors_path()
    if path is None:
        abort(404)
    return send_file(
        path,
        mimetype="application/json",
        as_attachment=False,
        max_age=0,
    )


@bp.get("/selfplay/axcp/shards/<name>")
def download_axcp_shard(name: str):
    if "/" in name or "\\" in name:
        abort(404)
    path = service().selfplay_axcp_path(f"shards/{name}")
    if path is None:
        abort(404)
    return send_file(
        path,
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name=name,
        max_age=0,
    )


@bp.get("/selfplay/axcp/models/<name>")
def download_axcp_model(name: str):
    if "/" in name or "\\" in name:
        abort(404)
    path = service().selfplay_axcp_path(f"models/{name}")
    if path is None:
        abort(404)
    return send_file(
        path,
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name=name,
        max_age=0,
    )


@bp.get("/worker/selfplay_worker.py")
def download_worker_script():
    source = service().config.selfplay_worker_script
    if not source.is_file():
        abort(404)
    return send_file(
        source,
        mimetype="text/x-python; charset=utf-8",
        as_attachment=True,
        download_name="selfplay_worker.py",
        max_age=0,
    )


@bp.get("/worker/openings_random.txt")
def download_openings():
    source = service().config.selfplay_openings_path
    if not source.is_file():
        abort(404)
    return send_file(
        source,
        mimetype="text/plain; charset=utf-8",
        as_attachment=False,
        download_name="openings_random.txt",
        max_age=0,
    )


@selfplay_api_bp.get("/status")
def api_status() -> Any:
    svc = service()
    manifest = svc.selfplay_manifest()
    return _manifest_response(
        {
            "dataset": {
                "version": manifest["version"],
                "positions": manifest["positions"],
                "bytes": manifest["bytes"],
                "shards": manifest["shards_count"],
                "batches": manifest["batches"],
                "games": manifest["games"],
                "duplicates": manifest["duplicates"],
                "updated_at": manifest["updated_at"],
            },
            "manifest_url": manifest["manifest_url"],
            "axcp_manifest_url": manifest["axcp_manifest_url"],
            "openings_url": manifest["openings_url"],
            "recipe": manifest["recipe"],
            "quality": manifest.get("quality", {}),
        }
    )


@selfplay_api_bp.get("/quality")
def api_quality() -> Any:
    svc = service()
    rate_limit(
        "selfplay_quality_ip", svc.config.rate_limit_per_minute, 60.0
    )
    raw_limit = request.args.get("limit", "20")
    try:
        limit = int(raw_limit)
    except (TypeError, ValueError):
        return jsonify({"error": "limit must be a positive integer"}), 400
    if limit < 1 or limit > 100:
        return jsonify({"error": "limit must be between 1 and 100"}), 400
    before_raw = request.args.get("before_id")
    before_id: int | None = None
    if before_raw not in (None, ""):
        try:
            before_id = int(before_raw)
        except (TypeError, ValueError):
            return jsonify({"error": "before_id must be a positive integer"}), 400
        if before_id < 1:
            return jsonify({"error": "before_id must be a positive integer"}), 400
    rows, has_more = svc.db.selfplay_quality_batches(
        limit=limit, before_id=before_id
    )
    state = svc.db.get_selfplay_state()
    batches = []
    for row in rows:
        try:
            recipe = json.loads(row.get("recipe_json") or "{}")
        except ValueError:
            recipe = {}
        if not isinstance(recipe, dict):
            recipe = {}
        batches.append({
            "id": int(row["id"]),
            "username": str(row["username"]),
            "seed": int(row["seed"]),
            "games": int(row["games"]),
            "positions": int(row["positions"]),
            "added": int(row["added"]),
            "duplicates": int(row["duplicates"]),
            "bytes": int(row["bytes"]),
            "shard_sha256": str(row["shard_sha256"]),
            "completed_at": row["completed_at"],
            "duration_ms": int(row["duration_ms"]),
            "recipe": recipe,
            "openings_sha256": str(row["openings_sha256"]),
            "worker": {
                "name": str(row["worker_name"]),
                "version": str(row["worker_version"]),
                "threads": int(row["worker_threads"]),
                "cpu_model": str(row["cpu_model"]),
            },
            "quality": parse_quality_json(str(row["quality_json"])),
        })
    return jsonify({
        "aggregate": parse_quality_json(str(state.get("quality_json") or "")),
        "batches": batches,
        "has_more": has_more,
        "next_before_id": int(rows[-1]["id"]) if has_more and rows else None,
    })


@selfplay_api_bp.get("/worker-status")
def api_worker_status() -> Any:
    svc = service()
    token = bearer_token()
    limit = svc.config.rate_limit_per_minute
    rate_limit("selfplay_status_ip", limit, 60.0)
    if token:
        rate_limit("selfplay_status_key", limit, 60.0, identity=token)
    try:
        owner = svc.selfplay_contributor_for_key(token)
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    state = svc.db.get_selfplay_state()
    return jsonify({
        "username": str(owner["username"]),
        "server_time": now_ts(),
        "active_claims": svc.db.active_selfplay_claims(int(owner["id"])),
        "max_active_claims": int(svc.config.selfplay_max_active_claims),
        "recipe": svc.selfplay_recipe(),
        "dataset": {
            "version": int(state["version"]),
            "positions": int(state["positions"]),
            "shards": int(state["shards"]),
        },
    })


@selfplay_api_bp.post("/claim")
def api_claim() -> Any:
    svc = service()
    token = bearer_token()
    limit = svc.config.rate_limit_per_minute
    rate_limit("selfplay_claim_ip", limit, 60.0)
    if token:
        rate_limit("selfplay_claim_key", limit, 60.0, identity=token)
    try:
        owner = svc.selfplay_contributor_for_key(token)
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    payload = request.get_json(silent=True)
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        return jsonify({"error": "JSON body must be an object"}), 400
    try:
        result = svc.claim_selfplay_batch(payload, owner, client_ip())
    except ValidationError as error:
        return jsonify({"error": str(error)}), 400
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify(result), 201


@selfplay_api_bp.post("/submit")
def api_submit() -> Any:
    svc = service()
    token = bearer_token()
    limit = svc.config.rate_limit_per_minute
    rate_limit("selfplay_submit_ip", limit, 60.0)
    if token:
        rate_limit("selfplay_submit_key", limit, 60.0, identity=token)
    try:
        owner = svc.selfplay_contributor_for_key(token)
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "JSON object body is required"}), 400
    if not isinstance(payload, dict):
        return jsonify({"error": "JSON body must be an object"}), 400
    try:
        result = svc.submit_selfplay_batch(payload, owner, client_ip())
    except ValidationError as error:
        return jsonify({"error": str(error)}), 400
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    return jsonify(result), (200 if result.get("replayed") else 201)
