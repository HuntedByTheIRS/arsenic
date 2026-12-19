"""GitHub API client for test statuses, comments, and promotion."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


class GitHubError(RuntimeError):
    pass


class GitHubClient:
    def __init__(
        self,
        token: str,
        repo: str,
        timeout: float = 5.0,
        api: str = "https://api.github.com",
    ) -> None:
        self.token = token
        self.repo = repo
        self.timeout = timeout
        self.api = api.rstrip("/")

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.repo)

    def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any] | list[Any] | None:
        if not self.enabled:
            return None
        url = f"{self.api}/repos/{self.repo}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(url, data=data, method=method)
        request.add_header("Authorization", f"Bearer {self.token}")
        request.add_header("Accept", "application/vnd.github+json")
        request.add_header("X-GitHub-Api-Version", "2022-11-28")
        request.add_header("User-Agent", "TrioxideTest/2.0")
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
                if not body:
                    return None
                return json.loads(body.decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read(2000).decode("utf-8", "replace") if error.fp else ""
            raise GitHubError(
                f"GitHub {method} {path} returned {error.code}: {detail}"
            ) from error
        except Exception as error:  # noqa: BLE001
            raise GitHubError(f"GitHub {method} {path} failed: {error}") from error

    def update_status(
        self, sha: str, state: str, description: str, target_url: str,
        context: str = "ttest",
    ) -> None:
        self._request(
            "POST",
            f"/statuses/{sha}",
            {
                "state": state,
                "description": description[:140],
                "target_url": target_url,
                "context": context,
            },
        )

    def comment(self, number: int, body: str) -> None:
        self._request("POST", f"/issues/{number}/comments", {"body": body})

    def merge(self, number: int, method: str = "merge") -> None:
        self._request(
            "PUT",
            f"/pulls/{number}/merge",
            {
                "merge_method": method,
                "commit_title": "Merge via Trioxide Test",
            },
        )
