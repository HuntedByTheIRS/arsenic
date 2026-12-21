"""Public and authenticated user-facing routes."""

from __future__ import annotations

import json
from pathlib import Path

from flask import (
    Blueprint, abort, current_app, flash, g, jsonify, redirect, render_template,
    request, send_file, url_for,
)

from ..auth import login_required
from ..service import ServiceError
from ..utils import now_ts
from ..validation import ValidationError, parse_option_lines

bp = Blueprint("main", __name__)


def service():
    return current_app.extensions["ttest"]


@bp.get("/")
def index():
    view = request.args.get("filter", "all")
    if view not in ("all", "active", "finished"):
        view = "all"
    svc = service()
    tests = svc.list_tests_view(
        active_only=view == "active",
        finished_only=view == "finished",
        limit=100,
    )
    return render_template(
        "index.html",
        tests=tests,
        active_filter=view,
        counts=svc.db.counts(),
        worker_counts=svc.db.worker_counts(),
    )


@bp.get("/tests/new")
@login_required
def new_test():
    svc = service()
    return render_template(
        "test_new.html",
        values={
            "base_ref": "main",
            "candidate_ref": "",
            "name": "",
            "time_control": svc.config.default_control,
            "max_games": svc.config.default_max_games,
            "chunk_games": svc.config.default_chunk_games,
            "elo0": svc.config.default_elo0,
            "elo1": svc.config.default_elo1,
            "alpha": svc.config.default_alpha,
            "beta": svc.config.default_beta,
            "options_text": "",
            "a_options_text": "",
            "b_options_text": "",
            "stages_text": "",
        },
    )


@bp.post("/tests/new")
@login_required
def new_test_submit():
    svc = service()
    form = request.form
    values = {
        "base_ref": form.get("base_ref", "main").strip(),
        "candidate_ref": form.get("candidate_ref", "").strip(),
        "name": form.get("name", "").strip(),
        "time_control": form.get("time_control", "").strip(),
        "max_games": form.get("max_games", "").strip(),
        "chunk_games": form.get("chunk_games", "").strip(),
        "elo0": form.get("elo0", "").strip(),
        "elo1": form.get("elo1", "").strip(),
        "alpha": form.get("alpha", "").strip(),
        "beta": form.get("beta", "").strip(),
        "options_text": form.get("options_text", ""),
        "a_options_text": form.get("a_options_text", ""),
        "b_options_text": form.get("b_options_text", ""),
        "stages_text": form.get("stages_text", ""),
    }
    try:
        stages = []
        if values["stages_text"].strip():
            try:
                stages = json.loads(values["stages_text"])
            except ValueError as error:
                raise ValidationError("stages must be valid JSON") from error
            if not isinstance(stages, list):
                raise ValidationError("stages must be a JSON list")
        params = {
            "name": values["name"],
            "base_ref": values["base_ref"],
            "candidate_ref": values["candidate_ref"],
            "time_control": values["time_control"],
            "max_games": values["max_games"],
            "chunk_games": values["chunk_games"],
            "elo0": values["elo0"],
            "elo1": values["elo1"],
            "alpha": values["alpha"],
            "beta": values["beta"],
            "options": parse_option_lines(values["options_text"], "Shared options"),
            "a_options": parse_option_lines(values["a_options_text"], "Candidate options"),
            "b_options": parse_option_lines(values["b_options_text"], "Baseline options"),
        }
        if stages:
            params["stages"] = stages
        test = svc.create_test(
            params, actor_user=g.user, actor=g.user["username"],
            ip=(request.headers.get("CF-Connecting-IP") or request.remote_addr or ""),
        )
    except (ValidationError, ServiceError) as error:
        message = getattr(error, "message", str(error))
        flash(message, "error")
        return render_template("test_new.html", values=values), 400
    flash(f"Test #{test['id']} created.", "success")
    return redirect(url_for("main.test_detail", test_id=test["id"]))


@bp.get("/tests/<int:test_id>")
def test_detail(test_id: int):
    svc = service()
    test = svc.serialize_test(test_id, chunks=True)
    if test is None:
        abort(404)
    can_cancel = (
        g.get("user") is not None
        and (
            g.user["role"] == "admin"
            or test.get("user_id") == g.user["id"]
        )
    )
    return render_template("test_detail.html", test=test, can_cancel=can_cancel)


@bp.get("/test/<int:test_id>")
def legacy_test_detail(test_id: int):
    return redirect(url_for("main.test_detail", test_id=test_id), code=301)


@bp.post("/tests/<int:test_id>/cancel")
@login_required
def cancel_test(test_id: int):
    svc = service()
    test = svc.db.get_test(test_id)
    if test is None:
        abort(404)
    if g.user["role"] != "admin" and test.get("user_id") != g.user["id"]:
        abort(403, description="You can only cancel tests you created")
    reason = " ".join(request.form.get("reason", "").split())[:200]
    if not reason:
        reason = "cancelled by user"
    try:
        svc.cancel_test(
            test_id, reason, actor_user=g.user, actor=g.user["username"],
            ip=request.headers.get("CF-Connecting-IP") or request.remote_addr or "",
        )
    except ServiceError as error:
        flash(error.message, "error")
    else:
        flash(f"Test #{test_id} cancelled.", "success")
    return redirect(url_for("main.test_detail", test_id=test_id))


@bp.get("/tests/<int:test_id>/pgn/<int:chunk_id>")
def test_pgn(test_id: int, chunk_id: int):
    svc = service()
    chunk = svc.db.chunk_for_pgn(test_id, chunk_id)
    if chunk is None or not chunk["pgn_path"]:
        abort(404)
    source = svc.config.data_dir / chunk["pgn_path"]
    if not source.is_file():
        abort(404)
    return send_file(
        source,
        mimetype="application/x-chess-pgn",
        as_attachment=False,
        download_name=f"test-{test_id}-chunk-{chunk_id}.pgn",
        max_age=0,
    )


@bp.get("/workers")
def workers():
    svc = service()
    rows = svc.list_workers_view(include_pending=False)
    online = sum(1 for row in rows if row["online"])
    return render_template("workers.html", workers=rows, online=online)


@bp.get("/worker")
def worker_guide():
    svc = service()
    return render_template("worker_guide.html", base_url=svc.config.public_url)


@bp.get("/worker/worker.py")
def download_worker():
    source = Path(__file__).resolve().parent.parent / "worker.py"
    if not source.is_file():
        abort(404)
    return send_file(
        source,
        mimetype="text/x-python; charset=utf-8",
        as_attachment=False,
        download_name="worker.py",
        max_age=0,
    )


@bp.get("/worker/match.py")
def download_match():
    source = service().config.match_script
    if not source.is_file():
        abort(404)
    return send_file(
        source,
        mimetype="text/x-python; charset=utf-8",
        as_attachment=False,
        download_name="match.py",
        max_age=0,
    )


@bp.get("/users/<username>")
def user_profile(username: str):
    svc = service()
    user = svc.db.user_by_username(username)
    if user is None:
        abort(404)
    if user["status"] != "active" and not (
        g.get("user") and (g.user["role"] == "admin" or g.user["id"] == user["id"])
    ):
        abort(404)
    tests = svc.list_tests_view(limit=50, user_id=int(user["id"]))
    workers = [row for row in svc.list_workers_view(include_pending=True) if row["user_id"] == user["id"]]
    return render_template("profile.html", profile=user, tests=tests, workers=workers)


@bp.get("/healthz")
def healthz():
    return jsonify({"ok": True, "time": now_ts()})


@bp.get("/api/status")
def api_status():
    return jsonify(service().snapshot())


@bp.get("/api/tests")
def api_tests():
    return jsonify({"tests": service().list_tests_view(limit=100)})


@bp.get("/api/tests/<int:test_id>")
def api_test(test_id: int):
    test = service().serialize_test(test_id)
    if test is None:
        return jsonify({"error": "test not found"}), 404
    return jsonify({"test": test})


@bp.get("/api/workers")
def api_workers():
    return jsonify({"workers": service().list_workers_view(include_pending=True)})


@bp.get("/api/builds")
def api_builds():
    return jsonify({"builds": service().db.list_builds(200)})
