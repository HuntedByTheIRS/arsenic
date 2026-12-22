"""Configuration for the Trioxide Test web application."""

from __future__ import annotations

import argparse
import os
import platform
from dataclasses import dataclass
from pathlib import Path

from .validation import normalize_control, validate_target

PACKAGE_DIR = Path(__file__).resolve().parent
SOURCE_ROOT = PACKAGE_DIR.parent


def host_target() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "darwin":
        system = "macos"
    if machine in ("x86_64", "amd64", "x64"):
        arch = "x64"
    elif machine in ("aarch64", "arm64"):
        arch = "arm64"
    elif machine.startswith("arm"):
        arch = "arm"
    else:
        arch = machine.replace("_", "-") or "unknown"
    return f"{system}-{arch}"


def find_match_script(explicit: str | os.PathLike[str] | None = None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    candidates.extend(
        [
            PACKAGE_DIR / "match.py",
            SOURCE_ROOT / "tools" / "match.py",
            Path.cwd() / "tools" / "match.py",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return (SOURCE_ROOT / "tools" / "match.py").resolve()


@dataclass
class Config:
    host: str = "127.0.0.1"
    port: int = 8180
    threads: int = 8
    data_dir: Path = Path("/opt/ttest/data")
    repo: Path = Path("/opt/ttest/arsenic")
    repo_url: str = "https://github.com/HuntedByTheIRS/arsenic.git"
    public_url: str = "https://ttest.spectoria.dev"
    secret_key: str = ""
    admin_token: str = ""
    github_secret: str = ""
    github_token: str = ""
    github_repo: str = "HuntedByTheIRS/arsenic"
    github_ref: str = "main"
    github_label: str = "ttest"
    auto_promote: bool = True
    merge_method: str = "merge"
    trust_proxy: bool = True
    registration_enabled: bool = True
    auto_approve_users: bool = False
    auto_approve_workers: bool = False
    secure_cookies: bool = True
    lease_seconds: int = 3600
    heartbeat_seconds: int = 30
    default_control: str = "depth:5"
    default_max_games: int = 2000
    default_chunk_games: int = 20
    default_elo0: float = 0.0
    default_elo1: float = 5.0
    default_alpha: float = 0.05
    default_beta: float = 0.05
    request_body_limit: int = 1_000_000
    result_body_limit: int = 6_000_000
    build_upload_limit: int = 64 * 1024 * 1024
    nnue_upload_limit: int = 4 * 1024 * 1024
    nnue_publish_dir: Path = Path("/mnt/storage/files/arsenic-nnue")
    nnue_public_url: str = "https://files.spectoria.dev/arsenic-nnue"
    nnue_keep_versions: int = 10
    selfplay_publish_dir: Path = Path("/mnt/storage/files/arsenic-dataset")
    selfplay_public_url: str = "https://files.spectoria.dev/arsenic-dataset"
    selfplay_upload_limit: int = 32 * 1024 * 1024
    selfplay_text_limit: int = 256 * 1024 * 1024
    selfplay_batch_games: int = 2000
    selfplay_max_batch_games: int = 10000
    selfplay_claim_ttl: int = 6 * 60 * 60
    selfplay_max_active_claims: int = 4
    selfplay_max_positions: int = 500_000
    selfplay_max_positions_per_game: int = 64
    selfplay_min_free_bytes: int = 256 * 1024 * 1024
    rate_limit_per_minute: int = 180
    registration_limit_per_hour: int = 12
    login_limit_per_minute: int = 20
    build_timeout: int = 1200
    max_chunk_attempts: int = 3
    online_window_seconds: int = 180
    build_command: tuple[str, ...] = ("python3", "build.py", "--release", "arsenic")
    build_image: str = ""
    auto_build_targets: tuple[str, ...] = ()
    start_background: bool = True
    log_level: int = 1
    match_script: Path = SOURCE_ROOT / "tools" / "match.py"

    def effective_auto_targets(self) -> tuple[str, ...]:
        if self.auto_build_targets:
            return tuple(validate_target(item) for item in self.auto_build_targets)
        return (host_target(),)

    def raw_github_url(self, path: str) -> str:
        repo = self.github_repo.strip("/")
        ref = self.github_ref.strip("/") or "main"
        return f"https://raw.githubusercontent.com/{repo}/{ref}/{path.lstrip('/')}"

    @property
    def nnue_potential_dir(self) -> Path:
        return self.nnue_publish_dir / "potential"

    @property
    def nnue_requirements_path(self) -> Path:
        folder = self.match_script.parent / "nnue"
        candidate = folder / "requirements.txt"
        if candidate.is_file():
            return candidate.resolve()
        return (SOURCE_ROOT / "tools" / "nnue" / "requirements.txt").resolve()

    @property
    def nnue_helper_script(self) -> Path:
        folder = self.match_script.parent / "nnue"
        candidate = folder / "arsenic_nnue.py"
        if candidate.is_file():
            return candidate.resolve()
        return (SOURCE_ROOT / "tools" / "nnue" / "arsenic_nnue.py").resolve()

    @property
    def selfplay_worker_script(self) -> Path:
        return (PACKAGE_DIR / "selfplay_worker.py").resolve()

    @property
    def selfplay_openings_path(self) -> Path:
        candidate = self.match_script.parent / "openings_random.txt"
        if candidate.is_file():
            return candidate.resolve()
        return (SOURCE_ROOT / "tools" / "openings_random.txt").resolve()


def _bool_env(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off", "")


def build_parser() -> argparse.ArgumentParser:
    env = os.environ
    parser = argparse.ArgumentParser(description="Trioxide Test server")
    parser.add_argument("--host", default=env.get("TTEST_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(env.get("TTEST_PORT", "8180")))
    parser.add_argument("--threads", type=int, default=int(env.get("TTEST_THREADS", "8")))
    parser.add_argument(
        "--data-dir", type=Path,
        default=Path(env.get("TTEST_DATA_DIR", "/opt/ttest/data")),
    )
    parser.add_argument(
        "--repo", type=Path,
        default=Path(env.get("TTEST_REPO", "/opt/ttest/arsenic")),
    )
    parser.add_argument(
        "--repo-url",
        default=env.get("TTEST_REPO_URL", "https://github.com/HuntedByTheIRS/arsenic.git"),
    )
    parser.add_argument(
        "--public-url",
        default=env.get("TTEST_PUBLIC_URL", "https://ttest.spectoria.dev"),
    )
    parser.add_argument(
        "--github-repo",
        default=env.get("TTEST_GITHUB_REPO", "HuntedByTheIRS/arsenic"),
    )
    parser.add_argument(
        "--github-ref",
        default=env.get("TTEST_GITHUB_REF", "main"),
    )
    parser.add_argument(
        "--github-label", default=env.get("TTEST_GITHUB_LABEL", "ttest")
    )
    parser.add_argument(
        "--merge-method",
        choices=("merge", "squash", "rebase"),
        default=env.get("TTEST_MERGE_METHOD", "merge"),
    )
    parser.add_argument("--build-target", action="append", default=None)
    parser.add_argument("--build-image", default=env.get("TTEST_BUILD_IMAGE", ""))
    parser.add_argument(
        "--match-script",
        default=env.get("TTEST_MATCH_SCRIPT", ""),
    )
    parser.add_argument(
        "--nnue-publish-dir",
        type=Path,
        default=Path(
            env.get("TTEST_NNUE_PUBLISH_DIR", "/mnt/storage/files/arsenic-nnue")
        ),
    )
    parser.add_argument(
        "--nnue-public-url",
        default=env.get(
            "TTEST_NNUE_PUBLIC_URL",
            "https://files.spectoria.dev/arsenic-nnue",
        ),
    )
    parser.add_argument(
        "--selfplay-upload-limit", type=int,
        default=int(env.get("TTEST_SELFPLAY_UPLOAD_LIMIT", str(32 * 1024 * 1024))),
    )
    parser.add_argument(
        "--selfplay-publish-dir",
        type=Path,
        default=Path(
            env.get("TTEST_SELFPLAY_PUBLISH_DIR", "/mnt/storage/files/arsenic-dataset")
        ),
    )
    parser.add_argument(
        "--selfplay-public-url",
        default=env.get(
            "TTEST_SELFPLAY_PUBLIC_URL",
            "https://files.spectoria.dev/arsenic-dataset",
        ),
    )
    parser.add_argument(
        "--selfplay-text-limit", type=int,
        default=int(env.get("TTEST_SELFPLAY_TEXT_LIMIT", str(256 * 1024 * 1024))),
    )
    parser.add_argument(
        "--selfplay-batch-games", type=int,
        default=int(env.get("TTEST_SELFPLAY_BATCH_GAMES", "2000")),
    )
    parser.add_argument(
        "--selfplay-max-batch-games", type=int,
        default=int(env.get("TTEST_SELFPLAY_MAX_BATCH_GAMES", "10000")),
    )
    parser.add_argument(
        "--selfplay-claim-ttl", type=int,
        default=int(env.get("TTEST_SELFPLAY_CLAIM_TTL", str(6 * 60 * 60))),
    )
    parser.add_argument(
        "--selfplay-max-active-claims", type=int,
        default=int(env.get("TTEST_SELFPLAY_MAX_ACTIVE_CLAIMS", "4")),
    )
    parser.add_argument(
        "--selfplay-max-positions", type=int,
        default=int(env.get("TTEST_SELFPLAY_MAX_POSITIONS", "500000")),
    )
    parser.add_argument(
        "--selfplay-max-positions-per-game", type=int,
        default=int(env.get("TTEST_SELFPLAY_MAX_POSITIONS_PER_GAME", "64")),
    )
    parser.add_argument(
        "--selfplay-min-free-bytes", type=int,
        default=int(env.get("TTEST_SELFPLAY_MIN_FREE_BYTES", str(256 * 1024 * 1024))),
    )
    parser.add_argument(
        "--lease-seconds", type=int,
        default=int(env.get("TTEST_LEASE_SECONDS", "3600")),
    )
    parser.add_argument(
        "--heartbeat-seconds", type=int,
        default=int(env.get("TTEST_HEARTBEAT_SECONDS", "30")),
    )
    parser.add_argument(
        "--default-control",
        default=env.get("TTEST_DEFAULT_CONTROL", "depth:5"),
    )
    parser.add_argument(
        "--default-max-games", type=int,
        default=int(env.get("TTEST_DEFAULT_MAX_GAMES", "2000")),
    )
    parser.add_argument(
        "--default-chunk-games", type=int,
        default=int(env.get("TTEST_DEFAULT_CHUNK_GAMES", "20")),
    )
    parser.add_argument(
        "--log-level", type=int, default=int(env.get("TTEST_LOG_LEVEL", "1"))
    )
    parser.add_argument("--no-auto-promote", action="store_true")
    parser.add_argument("--no-trust-proxy", action="store_true")
    parser.add_argument("--no-registration", action="store_true")
    parser.add_argument("--no-secure-cookies", action="store_true")
    parser.add_argument("--auto-approve-users", action="store_true")
    parser.add_argument("--auto-approve-workers", action="store_true")
    parser.add_argument("--no-build-thread", action="store_true")
    return parser


def config_from_env(argv: list[str] | None = None) -> Config:
    env = os.environ
    args = build_parser().parse_args(argv)
    targets = args.build_target
    if targets is None:
        raw = env.get("TTEST_AUTO_TARGETS", env.get("TTEST_BUILD_TARGETS", ""))
        targets = [item.strip() for item in raw.split(",") if item.strip()]
    public_url = args.public_url.rstrip("/")
    secure_default = public_url.startswith("https://")
    config = Config(
        host=args.host,
        port=args.port,
        threads=args.threads,
        data_dir=args.data_dir,
        repo=args.repo,
        repo_url=args.repo_url,
        public_url=public_url,
        secret_key=env.get("TTEST_SECRET_KEY", ""),
        admin_token=env.get("TTEST_ADMIN_TOKEN", ""),
        github_secret=env.get("TTEST_GITHUB_WEBHOOK_SECRET", ""),
        github_token=env.get("TTEST_GITHUB_TOKEN", ""),
        github_repo=args.github_repo,
        github_ref=args.github_ref,
        github_label=args.github_label,
        auto_promote=(
            not args.no_auto_promote
            and _bool_env(env.get("TTEST_AUTO_PROMOTE"), True)
        ),
        merge_method=args.merge_method,
        trust_proxy=(
            not args.no_trust_proxy
            and _bool_env(env.get("TTEST_TRUST_PROXY"), True)
        ),
        registration_enabled=(
            not args.no_registration
            and _bool_env(env.get("TTEST_REGISTRATION_ENABLED"), True)
        ),
        auto_approve_users=(
            args.auto_approve_users
            or _bool_env(env.get("TTEST_AUTO_APPROVE_USERS"), False)
        ),
        auto_approve_workers=(
            args.auto_approve_workers
            or _bool_env(env.get("TTEST_AUTO_APPROVE_WORKERS"), False)
        ),
        nnue_publish_dir=args.nnue_publish_dir,
        nnue_public_url=args.nnue_public_url.rstrip("/"),
        nnue_keep_versions=int(env.get("TTEST_NNUE_KEEP_VERSIONS", "10")),
        selfplay_publish_dir=args.selfplay_publish_dir,
        selfplay_public_url=args.selfplay_public_url.rstrip("/"),
        selfplay_upload_limit=args.selfplay_upload_limit,
        selfplay_text_limit=args.selfplay_text_limit,
        selfplay_batch_games=args.selfplay_batch_games,
        selfplay_max_batch_games=args.selfplay_max_batch_games,
        selfplay_claim_ttl=args.selfplay_claim_ttl,
        selfplay_max_active_claims=args.selfplay_max_active_claims,
        selfplay_max_positions=args.selfplay_max_positions,
        selfplay_max_positions_per_game=args.selfplay_max_positions_per_game,
        selfplay_min_free_bytes=args.selfplay_min_free_bytes,
        secure_cookies=(
            not args.no_secure_cookies
            and _bool_env(env.get("TTEST_SECURE_COOKIES"), secure_default)
        ),
        lease_seconds=args.lease_seconds,
        heartbeat_seconds=args.heartbeat_seconds,
        default_control=args.default_control,
        default_max_games=args.default_max_games,
        default_chunk_games=args.default_chunk_games,
        auto_build_targets=tuple(validate_target(item) for item in targets),
        build_image=args.build_image,
        match_script=find_match_script(args.match_script or None),
        start_background=not args.no_build_thread,
        log_level=args.log_level,
    )
    normalize_control(config.default_control)
    if not config.secret_key:
        raise SystemExit(
            "TTEST_SECRET_KEY is required for session cookies; set it in the service env"
        )
    if config.threads < 1:
        raise SystemExit("--threads must be at least 1")
    return config
