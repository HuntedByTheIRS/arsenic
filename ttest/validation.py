"""Input validation shared by forms, API routes, and the worker."""

from __future__ import annotations

import math
import re
from typing import Any

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
TARGET_RE = re.compile(r"^[a-z0-9]+-[a-z0-9]+$")
REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
OPTION_NAME_RE = re.compile(r"^[A-Za-z0-9 _.,()+/:-]{1,64}$")
FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
TC_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?(?:\+[0-9]+(?:\.[0-9]+)?)?$")
USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,31}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
LABEL_RE = re.compile(r"^[A-Za-z0-9 _.,()/:-]{0,64}$")


class ValidationError(ValueError):
    pass


def validate_target(target: str) -> str:
    value = str(target).strip().lower()
    if not TARGET_RE.match(value):
        raise ValidationError("target must look like linux-x64 or windows-x64")
    return value


def validate_ref(ref: str) -> str:
    value = str(ref).strip()
    if not value or len(value) > 200 or not REF_RE.match(value):
        raise ValidationError("invalid git ref")
    if value.startswith("-") or ".." in value or "@{" in value:
        raise ValidationError("invalid git ref")
    return value


def validate_commit_sha(sha: str) -> str:
    value = str(sha).strip().lower()
    if not SHA_RE.match(value):
        raise ValidationError("commit must be a 40-character hexadecimal SHA")
    return value


def validate_filename(filename: str) -> str:
    value = str(filename).strip()
    if not FILENAME_RE.match(value) or value in (".", ".."):
        raise ValidationError("invalid artifact filename")
    return value


def validate_username(username: str) -> str:
    value = str(username).strip()
    if not USERNAME_RE.match(value):
        raise ValidationError(
            "username must be 3 to 32 characters using letters, digits, dot, dash, or underscore"
        )
    return value


def validate_email(email: str) -> str:
    value = str(email).strip()
    if not value:
        return ""
    if len(value) > 120 or not EMAIL_RE.match(value):
        raise ValidationError("invalid email address")
    return value


def validate_password(password: str) -> str:
    value = str(password)
    if len(value) < 10:
        raise ValidationError("password must be at least 10 characters")
    if len(value) > 200:
        raise ValidationError("password is too long")
    if value.lower() in ("password12", "1234567890", "qwertyuiop"):
        raise ValidationError("password is too common")
    return value


def validate_label(label: str) -> str:
    value = " ".join(str(label).strip().split())
    if not LABEL_RE.match(value):
        raise ValidationError(
            "label must be at most 64 characters using letters, digits, spaces, and ._,()/:+-"
        )
    return value


def normalize_control(value: str) -> dict[str, Any]:
    text = str(value).strip()
    if text.startswith("depth:"):
        try:
            depth = int(text.split(":", 1)[1])
        except ValueError as error:
            raise ValidationError("depth control must be an integer") from error
        if not 1 <= depth <= 64:
            raise ValidationError("depth control must be between 1 and 64")
        return {"depth": depth}
    if text.startswith("movetime:"):
        try:
            millis = int(text.split(":", 1)[1])
        except ValueError as error:
            raise ValidationError("movetime control must be an integer") from error
        if not 1 <= millis <= 10_000_000:
            raise ValidationError("movetime control is out of range")
        return {"movetime": millis}
    if text.startswith("tc:"):
        tc = text.split(":", 1)[1].strip()
        if not TC_RE.match(tc):
            raise ValidationError("tc control must look like 10+0.1")
        return {"tc": tc}
    raise ValidationError("control must start with depth:, movetime:, or tc:")


def normalize_options(raw: Any, label: str) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValidationError(f"{label} must be an object of NAME: VALUE strings")
    if len(raw) > 32:
        raise ValidationError(f"{label} has too many entries")
    result: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValidationError(f"{label} names and values must be strings")
        key = key.strip()
        value = value.strip()
        if not OPTION_NAME_RE.match(key):
            raise ValidationError(f"invalid option name in {label}")
        if len(value) > 200 or "\n" in value or "\r" in value:
            raise ValidationError(f"invalid option value in {label}")
        result[key] = value
    return result


def parse_option_lines(text: str, label: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValidationError(f"{label}: expected NAME=VALUE on line: {line[:60]}")
        key, value = line.split("=", 1)
        result[key.strip()] = value.strip()
    return normalize_options(result, label)


def _normalize_stage_list(
    raw: Any, base: dict[str, Any]
) -> list[dict[str, Any]]:
    if raw in (None, "", []):
        return []
    if not isinstance(raw, list):
        raise ValidationError("stages must be a list of stage objects")
    if not 1 <= len(raw) <= 8:
        raise ValidationError("stages must contain between 1 and 8 entries")
    stages: list[dict[str, Any]] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValidationError("each stage must be an object")
        name = " ".join(str(entry.get("name", f"stage-{index + 1}")).split())[:32]
        if not name:
            name = f"stage-{index + 1}"
        control_source = entry.get("control", entry.get("time_control"))
        if control_source in (None, ""):
            control = base["control"]
        elif isinstance(control_source, str):
            control = normalize_control(control_source)
        elif isinstance(control_source, dict):
            control = _normalize_control_dict(control_source)
        else:
            raise ValidationError("stage time_control must be a string or object")
        sprt_raw = entry.get("sprt") if isinstance(entry.get("sprt"), dict) else {}
        try:
            elo0 = float(sprt_raw.get("elo0", entry.get("elo0", base["sprt"]["elo0"])))
            elo1 = float(sprt_raw.get("elo1", entry.get("elo1", base["sprt"]["elo1"])))
            alpha = float(sprt_raw.get("alpha", entry.get("alpha", base["sprt"]["alpha"])))
            beta = float(sprt_raw.get("beta", entry.get("beta", base["sprt"]["beta"])))
            max_games = int(entry.get("max_games", base["max_games"]))
            chunk_games = int(entry.get("chunk_games", base["chunk_games"]))
        except (TypeError, ValueError) as error:
            raise ValidationError("stage SPRT bounds and game limits must be numbers") from error
        if not (math.isfinite(elo0) and math.isfinite(elo1)) or elo0 >= elo1:
            raise ValidationError("stage SPRT requires finite elo0 < elo1")
        if not (0.0 < alpha < 1.0 and 0.0 < beta < 1.0):
            raise ValidationError("stage SPRT alpha and beta must be between 0 and 1")
        if not 2 <= max_games <= 100_000:
            raise ValidationError("stage max_games must be between 2 and 100000")
        if not 1 <= chunk_games <= 1000:
            raise ValidationError("stage chunk_games must be between 1 and 1000")
        if chunk_games > max_games:
            chunk_games = max_games
        stages.append(
            {
                "name": name,
                "control": control,
                "sprt": {
                    "elo0": elo0, "elo1": elo1, "alpha": alpha, "beta": beta,
                },
                "max_games": max_games,
                "chunk_games": chunk_games,
            }
        )
    return stages


def normalize_test_config(raw: dict[str, Any], config: Any) -> dict[str, Any]:
    control_source = raw.get("time_control", raw.get("control"))
    if control_source in (None, ""):
        control_source = config.default_control
    if isinstance(control_source, str):
        control = normalize_control(control_source)
    elif isinstance(control_source, dict):
        control = _normalize_control_dict(control_source)
    else:
        raise ValidationError("time_control must be a string or object")
    options = normalize_options(raw.get("options"), "options")
    a_options = normalize_options(raw.get("a_options"), "a_options")
    b_options = normalize_options(raw.get("b_options"), "b_options")
    sprt_raw = raw.get("sprt") if isinstance(raw.get("sprt"), dict) else {}
    try:
        elo0 = float(sprt_raw.get("elo0", raw.get("elo0", config.default_elo0)))
        elo1 = float(sprt_raw.get("elo1", raw.get("elo1", config.default_elo1)))
        alpha = float(sprt_raw.get("alpha", raw.get("alpha", config.default_alpha)))
        beta = float(sprt_raw.get("beta", raw.get("beta", config.default_beta)))
        max_games = int(raw.get("max_games", config.default_max_games))
        chunk_games = int(raw.get("chunk_games", config.default_chunk_games))
    except (TypeError, ValueError) as error:
        raise ValidationError(
            "SPRT bounds, rates, max_games, and chunk_games must be numbers"
        ) from error
    if not (math.isfinite(elo0) and math.isfinite(elo1)) or elo0 >= elo1:
        raise ValidationError("SPRT requires finite elo0 < elo1")
    if not (0.0 < alpha < 1.0 and 0.0 < beta < 1.0):
        raise ValidationError("SPRT alpha and beta must be between 0 and 1")
    if not 2 <= max_games <= 100_000:
        raise ValidationError("max_games must be between 2 and 100000")
    if not 1 <= chunk_games <= 1000:
        raise ValidationError("chunk_games must be between 1 and 1000")
    if chunk_games > max_games:
        chunk_games = max_games
    result = {
        "control": control,
        "options": options,
        "a_options": a_options,
        "b_options": b_options,
        "sprt": {
            "elo0": elo0,
            "elo1": elo1,
            "alpha": alpha,
            "beta": beta,
        },
        "max_games": max_games,
        "chunk_games": chunk_games,
    }
    stages = _normalize_stage_list(raw.get("stages"), result)
    if stages:
        result["stages"] = stages
        first = stages[0]
        result["control"] = first["control"]
        result["sprt"] = first["sprt"]
        result["max_games"] = first["max_games"]
        result["chunk_games"] = first["chunk_games"]
    return result


def _normalize_control_dict(raw: dict[str, Any]) -> dict[str, Any]:
    if set(raw.keys()) == {"depth"}:
        depth = int(raw["depth"])
        if not 1 <= depth <= 64:
            raise ValidationError("depth control must be between 1 and 64")
        return {"depth": depth}
    if set(raw.keys()) == {"movetime"}:
        millis = int(raw["movetime"])
        if not 1 <= millis <= 10_000_000:
            raise ValidationError("movetime control is out of range")
        return {"movetime": millis}
    if set(raw.keys()) == {"tc"}:
        tc = str(raw["tc"]).strip()
        if not TC_RE.match(tc):
            raise ValidationError("tc control must look like 10+0.1")
        return {"tc": tc}
    raise ValidationError("control object must have depth, movetime, or tc")
