"""Run the Trioxide Test server with Waitress."""

from __future__ import annotations

import sys

from .app import create_app
from .config import config_from_env


def main() -> int:
    config = config_from_env()
    app = create_app(config)
    try:
        from waitress import serve
    except ImportError:
        print("waitress is required: install ttest/requirements.txt", file=sys.stderr)
        return 1
    print(
        f"[ttest] Trioxide Test listening on http://{config.host}:{config.port} "
        f"(public {config.public_url}, target {config.effective_auto_targets()})",
        file=sys.stderr,
        flush=True,
    )
    if not (
        config.nnue_train_script.is_file()
        and config.nnue_requirements_path.is_file()
    ):
        print(
            "[ttest] warning: NNUE trainer assets are missing under tools/nnue; "
            "/worker/arsenic_nnue.py and /worker/nnue_requirements.txt will return 404",
            file=sys.stderr,
            flush=True,
        )
    serve(
        app,
        host=config.host,
        port=config.port,
        threads=config.threads,
        ident="TrioxideTest/2.0",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
