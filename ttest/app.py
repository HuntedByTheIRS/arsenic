"""Flask application factory for Trioxide Test."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from flask import Flask, g, jsonify, render_template, request

from .auth import load_user, validate_csrf
from .config import Config, config_from_env
from .service import TTestService
from .utils import RateLimiter, format_duration
from .validation import ValidationError


def format_ts(value: Any, style: str = "datetime") -> str:
    if value in (None, "", 0):
        return "-"
    try:
        stamp = float(value)
    except (TypeError, ValueError):
        return str(value)
    moment = datetime.fromtimestamp(stamp, tz=timezone.utc)
    if style == "date":
        return moment.strftime("%Y-%m-%d")
    if style == "time":
        return moment.strftime("%H:%M:%S UTC")
    return moment.strftime("%Y-%m-%d %H:%M UTC")


def age(value: Any) -> str:
    if value in (None, "", 0):
        return "-"
    try:
        seconds = time.time() - float(value)
    except (TypeError, ValueError):
        return "-"
    if seconds < 0:
        seconds = 0
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)}m ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)}h ago"
    return f"{int(seconds // 86400)}d ago"


def short_sha(value: Any) -> str:
    return str(value or "")[:12]


def format_control(value: Any) -> str:
    if isinstance(value, dict):
        if "depth" in value:
            return f"depth {value['depth']}"
        if "movetime" in value:
            return f"movetime {value['movetime']}ms"
        if "tc" in value:
            return f"tc {value['tc']}"
    return str(value)


def format_options(value: Any) -> str:
    if not value:
        return "-"
    if isinstance(value, dict):
        return ", ".join(f"{key}={val}" for key, val in sorted(value.items()))
    return str(value)


def create_app(config: Config | None = None, service: TTestService | None = None) -> Flask:
    config = config or config_from_env()
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
        static_url_path="/static",
    )
    max_upload = max(
        config.build_upload_limit,
        config.result_body_limit,
        config.nnue_upload_limit,
        config.selfplay_upload_limit * 2,
    )
    app.config.update(
        SECRET_KEY=config.secret_key,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=config.secure_cookies,
        MAX_CONTENT_LENGTH=max_upload,
        PREFERRED_URL_SCHEME="https" if config.secure_cookies else "http",
    )
    ttest = service or TTestService(config)
    app.extensions["ttest"] = ttest
    app.extensions["ttest_rate"] = RateLimiter()

    app.jinja_env.filters["dt"] = format_ts
    app.jinja_env.filters["age"] = age
    app.jinja_env.filters["duration"] = format_duration
    app.jinja_env.filters["short"] = short_sha
    app.jinja_env.filters["control"] = format_control
    app.jinja_env.filters["options"] = format_options

    @app.context_processor
    def inject_context() -> dict[str, Any]:
        return {
            "current_user": g.get("user"),
            "csrf_token": lambda: g.get("csrf_token", ""),
            "config": ttest.config,
            "now": time.time(),
            "version": "2.0",
        }

    @app.before_request
    def before_request() -> None:
        load_user()
        if request.method == "POST" and not request.path.startswith("/api/"):
            if not (request.endpoint or "").startswith("github."):
                validate_csrf()

    @app.errorhandler(ValidationError)
    def validation_error(error: ValidationError) -> Any:
        if request.path.startswith("/api/") or request.path.startswith("/github/"):
            return jsonify({"error": str(error)}), 400
        return render_template("error.html", code=400, message=str(error)), 400

    @app.errorhandler(400)
    def bad_request(error: Any) -> Any:
        message = getattr(error, "description", "Bad request")
        if request.path.startswith("/api/") or request.path.startswith("/github/"):
            return jsonify({"error": message}), 400
        return render_template("error.html", code=400, message=message), 400

    @app.errorhandler(403)
    def forbidden(error: Any) -> Any:
        message = getattr(error, "description", "Forbidden")
        if request.path.startswith("/api/"):
            return jsonify({"error": message}), 403
        return render_template("error.html", code=403, message=message), 403

    @app.errorhandler(401)
    def unauthorized(error: Any) -> Any:
        message = getattr(error, "description", "Authentication required")
        if request.path.startswith("/api/"):
            return jsonify({"error": message}), 401
        return render_template("error.html", code=401, message=message), 401

    @app.errorhandler(404)
    def not_found(error: Any) -> Any:
        if request.path.startswith("/api/"):
            return jsonify({"error": "not found"}), 404
        return render_template("error.html", code=404, message="Page not found"), 404

    @app.errorhandler(413)
    def too_large(error: Any) -> Any:
        if request.path.startswith("/api/"):
            return jsonify({"error": "request body too large"}), 413
        return render_template("error.html", code=413, message="Request body is too large"), 413

    from .routes.account import bp as account_bp
    from .routes.admin import bp as admin_bp
    from .routes.api import api_bp, github_bp, worker_bp
    from .routes.auth import bp as auth_bp
    from .routes.main import bp as main_bp
    from .routes.nnue import bp as nnue_bp, nnue_api_bp
    from .routes.selfplay import bp as selfplay_bp, selfplay_api_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(account_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(api_bp)
    app.register_blueprint(worker_bp)
    app.register_blueprint(nnue_bp)
    app.register_blueprint(nnue_api_bp)
    app.register_blueprint(selfplay_bp)
    app.register_blueprint(selfplay_api_bp)
    app.register_blueprint(github_bp)
    return app
