#!/usr/bin/env python3
"""Download and embed the official NNUE network for the build."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

nnue_default_base = "https://files.spectoria.dev/arsenic-nnue"
nnue_default_url = f"{nnue_default_base}/arsenic.nnue"
nnue_user_agent = "ArsenicNNUEBuild/1.0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, output: Path) -> None:
    last_error: Exception | None = None
    request = urllib.request.Request(url, headers={"User-Agent": nnue_user_agent})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                with output.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            return
        except (OSError, urllib.error.URLError, ValueError) as error:
            last_error = error
            if attempt < 2:
                time.sleep(1)
    assert last_error is not None
    raise last_error


def manifest_sha(manifest_path: Path) -> str:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sha = manifest["sha256"]["nnue"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"invalid NNUE manifest: {error}") from error
    if not isinstance(sha, str) or len(sha) != 64:
        raise SystemExit("invalid NNUE manifest sha256.nnue")
    return sha.lower()


def prepare_nnue(root: Path, build_dir: Path) -> None:
    cache_dir = build_dir / "nnue"
    expected = os.environ.get("NNUE_SHA256", "").lower()
    base_url = os.environ.get("NNUE_BASE_URL") or nnue_default_base
    url = os.environ.get("NNUE_URL") or f"{base_url}/arsenic.nnue"
    prefix = url.rsplit("/", 1)[0] if "/" in url else url
    manifest_url = os.environ.get("NNUE_MANIFEST_URL") or f"{prefix}/manifest.json"
    manifest_file = cache_dir / "manifest.json"
    input_file = os.environ.get("NNUE_FILE", "")
    cache_dir.mkdir(parents=True, exist_ok=True)

    if input_file:
        net_file = Path(input_file)
        if not net_file.is_file():
            raise SystemExit(f"error: NNUE_FILE does not exist: {input_file}")
        if expected and sha256_file(net_file) != expected:
            raise SystemExit("error: NNUE_FILE SHA-256 does not match NNUE_SHA256")
    else:
        net_file = cache_dir / "arsenic.nnue"
        if not expected:
            manifest_tmp = Path(f"{manifest_file}.tmp.{os.getpid()}")
            try:
                manifest_tmp.unlink()
            except FileNotFoundError:
                pass
            try:
                download(manifest_url, manifest_tmp)
                os.replace(manifest_tmp, manifest_file)
            except (OSError, urllib.error.URLError, ValueError) as error:
                try:
                    manifest_tmp.unlink()
                except FileNotFoundError:
                    pass
                if manifest_file.is_file() and manifest_file.stat().st_size > 0:
                    print(
                        f"warning: couldn't refresh {manifest_url}; using cached manifest",
                        file=sys.stderr,
                    )
                elif net_file.is_file():
                    print(
                        f"warning: couldn't fetch {manifest_url}; verifying cached network against its own hash",
                        file=sys.stderr,
                    )
                    expected = sha256_file(net_file)
                else:
                    raise SystemExit(
                        f"error: couldn't fetch {manifest_url} ({error}); "
                        "set NNUE_SHA256=<sha256> or NNUE_FILE=/path/to/net.nnue"
                    )
            if not expected:
                expected = manifest_sha(manifest_file)
        expected = expected.lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise SystemExit(
                f"error: NNUE SHA-256 must be 64 hex characters, got: {expected}"
            )
        if not net_file.is_file() or sha256_file(net_file) != expected:
            temporary = Path(f"{net_file}.tmp.{os.getpid()}")
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            try:
                download(url, temporary)
            except (OSError, urllib.error.URLError, ValueError) as error:
                try:
                    temporary.unlink()
                except FileNotFoundError:
                    pass
                raise SystemExit(f"error: failed to download NNUE network from {url} ({error})")
            actual = sha256_file(temporary)
            if actual != expected:
                try:
                    temporary.unlink()
                except FileNotFoundError:
                    pass
                raise SystemExit(
                    f"error: downloaded NNUE network SHA-256 {actual} does not match {expected}"
                )
            os.replace(temporary, net_file)

    actual = sha256_file(net_file)
    if os.environ.get("NNUE_SHA256", "") and actual != expected:
        raise SystemExit(
            f"error: NNUE network SHA-256 {actual} does not match NNUE_SHA256={os.environ['NNUE_SHA256']}"
        )
    if not input_file and actual != expected:
        raise SystemExit(
            f"error: cached NNUE network SHA-256 {actual} does not match {expected}"
        )

    source_file = cache_dir / "embedded_network.cpp"
    stamp_file = cache_dir / "embedded_network.sha256"
    stamp_matches = (
        stamp_file.is_file()
        and stamp_file.read_text(encoding="utf-8").strip() == actual
    )
    if not source_file.is_file() or source_file.stat().st_size == 0 or not stamp_matches:
        result = subprocess.run(
            [
                sys.executable,
                str(root / "buildstd" / "gen_embedded_nnue.py"),
                "--input",
                str(net_file),
                "--output",
                str(source_file),
                "--sha256",
                actual,
            ],
            check=False,
        )
        if result.returncode != 0:
            raise SystemExit(result.returncode)
        stamp_file.write_text(f"{actual}\n", encoding="utf-8")
        print(f"Embedded NNUE network {actual}", file=sys.stderr)

    os.environ["TRIOXIDE_NNUE_SOURCE"] = str(source_file)
