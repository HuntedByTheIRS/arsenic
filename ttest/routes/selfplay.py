"""Public self-play dataset pages, downloads, and contributor API."""

from __future__ import annotations

import gzip
from typing import Any

from flask import (
    Blueprint, Response, abort, current_app, jsonify, render_template, request,
    send_file, stream_with_context,
)

from ..service import ServiceError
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
    response = jsonify(payload)
    response.headers["Cache-Control"] = "no-store"
    return response


@bp.get("/selfplay/manifest.json")
def download_manifest():
    return _manifest_response(service().selfplay_manifest())


@bp.get("/selfplay/arsenic-selfplay.txt.gz")
def download_dataset():
    svc = service()
    paths = svc.selfplay_shard_paths()
    version = int(svc.db.get_selfplay_state()["version"])
    combined = svc.selfplay_combined_path()
    if combined.is_file():
        response = send_file(
            combined,
            mimetype="application/gzip",
            as_attachment=True,
            download_name="arsenic-selfplay.txt.gz",
            max_age=0,
        )
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Dataset-Version"] = str(version)
        return response
    def generate():
        if not paths:
            yield gzip.compress(b"", mtime=0)
            return
        for path in paths:
            try:
                with path.open("rb") as handle:
                    while True:
                        block = handle.read(1024 * 1024)
                        if not block:
                            break
                        yield block
            except OSError:
                continue
    response = Response(stream_with_context(generate()), mimetype="application/gzip")
    response.headers["Content-Disposition"] = (
        'attachment; filename="arsenic-selfplay.txt.gz"'
    )
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Dataset-Version"] = str(version)
    return response


@bp.get("/selfplay/shards/<int:batch_id>.txt.gz")
def download_shard(batch_id: int):
    path = service().selfplay_shard_path(batch_id)
    if path is None:
        abort(404)
    return send_file(
        path,
        mimetype="application/gzip",
        as_attachment=True,
        download_name=f"selfplay-shard-{batch_id}.txt.gz",
        max_age=0,
    )


@bp.get("/selfplay/arsenic-selfplay.data.gz")
def download_binary_dataset():
    svc = service()
    paths = svc.selfplay_binary_shard_paths()
    version = int(svc.db.get_selfplay_state()["version"])
    combined = svc.selfplay_binary_combined_path()
    if combined.is_file():
        response = send_file(
            combined,
            mimetype="application/gzip",
            as_attachment=True,
            download_name="arsenic-selfplay.data.gz",
            max_age=0,
        )
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Dataset-Version"] = str(version)
        return response
    def generate():
        if not paths:
            yield gzip.compress(b"", mtime=0)
            return
        for path in paths:
            try:
                with path.open("rb") as handle:
                    while True:
                        block = handle.read(1024 * 1024)
                        if not block:
                            break
                        yield block
            except OSError:
                continue
    response = Response(stream_with_context(generate()), mimetype="application/gzip")
    response.headers["Content-Disposition"] = (
        'attachment; filename="arsenic-selfplay.data.gz"'
    )
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Dataset-Version"] = str(version)
    return response


@bp.get("/selfplay/shards/<int:batch_id>.data.gz")
def download_binary_shard(batch_id: int):
    path = service().selfplay_binary_shard_path(batch_id)
    if path is None:
        abort(404)
    return send_file(
        path,
        mimetype="application/gzip",
        as_attachment=True,
        download_name=f"selfplay-shard-{batch_id}.data.gz",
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
        as_attachment=False,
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
            "download_url": manifest["download_url"],
            "manifest_url": manifest["manifest_url"],
            "openings_url": manifest["openings_url"],
            "recipe": manifest["recipe"],
        }
    )


@selfplay_api_bp.post("/claim")
def api_claim() -> Any:
    svc = service()
    try:
        owner = svc.selfplay_contributor_for_key(bearer_token())
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    rate_limit("selfplay_claim", svc.config.rate_limit_per_minute, 60.0)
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
    try:
        owner = svc.selfplay_contributor_for_key(bearer_token())
    except ServiceError as error:
        return jsonify({"error": error.message}), error.status
    rate_limit("selfplay_submit", svc.config.rate_limit_per_minute, 60.0)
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
