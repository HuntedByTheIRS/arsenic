"""Git repository access for resolving refs and building worktrees."""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
from pathlib import Path

from .validation import ValidationError, validate_commit_sha, validate_ref

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
PR_REF_RE = re.compile(r"^pull/(\d+)/head$")


class GitError(RuntimeError):
    pass


class GitRepo:
    def __init__(self, path: Path, url: str = "") -> None:
        self.path = Path(path)
        self.url = url
        self.lock = threading.Lock()
        self.path.mkdir(parents=True, exist_ok=True)
        if not (self.path / ".git").exists():
            if not url:
                raise GitError(f"no git repository at {self.path} and no repo url")
            if any(self.path.iterdir()):
                raise GitError(f"{self.path} is not an empty directory or git repo")
            self._run_raw(
                ["git", "clone", "--no-tags", url, str(self.path)],
                cwd=self.path.parent,
                timeout=600,
            )

    def _run_raw(
        self, argv: list[str], cwd: Path | None = None, timeout: int = 120
    ) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                argv,
                cwd=str(cwd) if cwd else None,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise GitError(f"git command timed out: {' '.join(argv[:3])}") from error

    def _git(self, args: list[str], timeout: int = 120) -> str:
        proc = self._run_raw(["git", "-C", str(self.path), *args], timeout=timeout)
        if proc.returncode != 0:
            message = (proc.stderr or proc.stdout).strip().splitlines()
            raise GitError(message[-1] if message else "git failed")
        return proc.stdout.strip()

    def _rev_parse(self, ref: str) -> str | None:
        proc = self._run_raw(
            [
                "git", "-C", str(self.path), "rev-parse", "--verify",
                "--quiet", f"{ref}^{{commit}}",
            ],
            timeout=30,
        )
        if proc.returncode != 0:
            return None
        value = proc.stdout.strip().lower()
        return value if SHA_RE.match(value) else None

    def resolve_ref(self, ref: str) -> str:
        try:
            ref = validate_ref(ref)
        except ValidationError as error:
            raise GitError(str(error)) from error
        with self.lock:
            if SHA_RE.match(ref.lower()):
                sha = self._rev_parse(ref)
                if sha is None:
                    self._run_raw(
                        ["git", "-C", str(self.path), "fetch", "--no-tags", "origin", ref],
                        timeout=120,
                    )
                    sha = self._rev_parse(ref)
                if sha:
                    return sha
                raise GitError(f"commit {ref} is not available in the repository")
            pr_match = PR_REF_RE.match(ref)
            if pr_match:
                number = pr_match.group(1)
                remote = f"refs/remotes/ttest/pr/{number}"
                proc = self._run_raw(
                    [
                        "git", "-C", str(self.path), "fetch", "--no-tags", "origin",
                        f"refs/pull/{number}/head:{remote}",
                    ],
                    timeout=180,
                )
                if proc.returncode != 0:
                    message = (proc.stderr or proc.stdout).strip().splitlines()
                    raise GitError(message[-1] if message else "fetch of pull ref failed")
                sha = self._rev_parse(remote)
                if sha:
                    return sha
                raise GitError(f"pull request ref {ref} did not resolve")
            remote = f"refs/remotes/ttest/heads/{ref}"
            proc = self._run_raw(
                [
                    "git", "-C", str(self.path), "fetch", "--no-tags", "origin",
                    f"refs/heads/{ref}:{remote}",
                ],
                timeout=180,
            )
            if proc.returncode != 0:
                proc = self._run_raw(
                    ["git", "-C", str(self.path), "fetch", "--no-tags", "origin", ref],
                    timeout=180,
                )
            if proc.returncode == 0:
                sha = self._rev_parse(remote) or self._rev_parse("FETCH_HEAD")
                if sha:
                    return sha
            sha = self._rev_parse(ref)
            if sha:
                return sha
            raise GitError(f"ref {ref} was not found")

    def parent_of(self, sha: str) -> str:
        try:
            value = validate_commit_sha(sha)
        except ValidationError as error:
            raise GitError(str(error)) from error
        with self.lock:
            parent = self._rev_parse(f"{value}^1")
        if not parent:
            raise GitError(f"commit {value[:12]} has no parent")
        return parent

    def commits_between(self, good: str, bad: str) -> list[str]:
        try:
            good = validate_commit_sha(good)
            bad = validate_commit_sha(bad)
        except ValidationError as error:
            raise GitError(str(error)) from error
        with self.lock:
            output = self._git(
                ["rev-list", "--first-parent", "--reverse", f"{good}..{bad}"]
            )
        commits = [line.strip() for line in output.splitlines() if line.strip()]
        if not commits:
            raise GitError("no commits found between the good and bad revisions")
        return commits

    def worktree_add(self, directory: Path, sha: str) -> None:
        with self.lock:
            if directory.exists():
                shutil.rmtree(directory, ignore_errors=True)
            directory.parent.mkdir(parents=True, exist_ok=True)
            self._git(["worktree", "add", "--detach", str(directory), sha], timeout=180)

    def worktree_remove(self, directory: Path) -> None:
        with self.lock:
            self._run_raw(
                ["git", "-C", str(self.path), "worktree", "remove", "--force", str(directory)],
                timeout=120,
            )
            self._run_raw(
                ["git", "-C", str(self.path), "worktree", "prune"], timeout=60
            )
