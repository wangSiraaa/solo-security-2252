"""Git-worktree provenance for landed proofreading revisions.

The question this module answers is the one posed by the task materials:

> 将起始提交接到独立 Git 工作树，对同词两处实际落字执行原校录，
> 再用交件版本从原来入口查到底改到哪些出处、哪些是前版仍见的原片段。

Concretely: a "starting submission" (起始提交) is snapshotted into a real,
independent Git worktree.  The historic proofreading edit is then *performed
for real* on that worktree (the same word occurring at two sites, i.e. a
``replace_all`` replacement) and committed as the "submitted version" (交件版本).
Tracing the diff from the starting commit back to the submitted commit tells us

* ``changed_origins`` -- which original fragments were actually changed
  (到底改到哪些出处),
* ``retained_original_fragments`` -- which original fragments are still present
  verbatim in the submitted version (前版仍见的原片段).

The three behaviours the materials demand must stay genuine:

* **修订 (revision)** -- a valid replacement lands and is committed;
* **拒收 (rejection)** -- :func:`proofdesk.library.apply_replacements` semantics
  are reused unchanged, so a missing or non-unique target raises
  :class:`~proofdesk.library.TextConflictError` and *nothing is committed*;
* **回查 (re-query)** -- tracing is recomputed from the Git objects, so a second
  query returns the same evidence rather than an in-memory guess.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .library import TextConflictError, apply_replacements


class GitError(RuntimeError):
    """Raised when an underlying git command fails."""


def _git(cwd: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise GitError(
            f"git {' '.join(args)} failed in {cwd}: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    return completed.stdout


_SEGMENT_BREAKS = "。！？\n"


def segment_text(text: str) -> list[str]:
    """Split text into sentence-like segments, keeping the delimiters.

    Empty segments are dropped.  The segmentation is deliberately simple so
    that the same rule applies to the old and the submitted version.
    """
    segments: list[str] = []
    buffer = ""
    for char in text:
        buffer += char
        if char in _SEGMENT_BREAKS:
            if buffer:
                segments.append(buffer)
            buffer = ""
    if buffer:
        segments.append(buffer)
    return segments


@dataclass
class ChangeSite:
    """One file's change, as a list of original and submitted fragments."""

    path: str
    old_fragments: list[str] = field(default_factory=list)
    new_fragments: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "old_fragments": self.old_fragments,
            "new_fragments": self.new_fragments,
        }


@dataclass
class TraceReport:
    """The evidence produced by re-querying the Git objects."""

    starting_commit: str
    submitted_commit: str
    sites: list[ChangeSite] = field(default_factory=list)
    changed_origins: list[str] = field(default_factory=list)
    retained_original_fragments: list[str] = field(default_factory=list)
    focus_word: str | None = None
    focus_occurrences_before: int | None = None
    focus_occurrences_after: int | None = None

    @property
    def same_word_multiple_sites(self) -> bool:
        """True when the focus word was changed at more than one origin segment.

        The historic proofreading replaced the same word at two places (e.g. a
        ``replace_all`` of 顶沸→鼎沸).  The word may appear on either side of
        the change -- as the replaced original or as the landed new text -- so
        both old and new fragments are inspected.
        """
        if not self.focus_word:
            return False
        count = 0
        for site in self.sites:
            n = max(len(site.old_fragments), len(site.new_fragments))
            for idx in range(n):
                old = site.old_fragments[idx] if idx < len(site.old_fragments) else ""
                new = site.new_fragments[idx] if idx < len(site.new_fragments) else ""
                if self.focus_word in old or self.focus_word in new:
                    count += 1
        return count > 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "starting_commit": self.starting_commit,
            "submitted_commit": self.submitted_commit,
            "sites": [site.to_dict() for site in self.sites],
            "changed_origins": self.changed_origins,
            "retained_original_fragments": self.retained_original_fragments,
            "focus_word": self.focus_word,
            "focus_occurrences_before": self.focus_occurrences_before,
            "focus_occurrences_after": self.focus_occurrences_after,
            "same_word_multiple_sites": self.same_word_multiple_sites,
        }


class GitProvenance:
    """A real Git worktree attached to the starting submission.

    ``root`` holds the primary repository; the independent worktree lives in a
    sibling directory so that it is never accidentally staged by the primary
    repository's ``git add -A``.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if not (self.root / ".git").exists():
            _git(self.root, "init", "-q")
            _git(self.root, "config", "user.email", "provenance@local")
            _git(self.root, "config", "user.name", "provenance")
        # Sibling of root: kept outside the primary working tree.
        self.worktree = self.root.parent / f"{self.root.name}-wt"
        self.starting_commit: str | None = None
        self.submitted_commit: str | None = None
        self.paths: list[str] = []

    # ------------------------------------------------------------------ setup
    def start_submission(
        self, texts: dict[str, str], *, message: str = "起始提交"
    ) -> str:
        """Commit the starting submission and attach an independent worktree."""
        for rel_path, text in texts.items():
            self._write(self.root / rel_path, text)
        self.paths = sorted(texts)
        _git(self.root, "add", "-A")
        _git(self.root, "commit", "-q", "-m", message)
        self.starting_commit = _git(self.root, "rev-parse", "HEAD").strip()
        self._attach_worktree()
        return self.starting_commit

    def _attach_worktree(self) -> None:
        if self.starting_commit is None:
            raise GitError("start_submission must run before attaching worktree")
        if self.worktree.exists():
            shutil.rmtree(self.worktree)
        _git(self.root, "worktree", "prune")
        _git(
            self.root,
            "worktree",
            "add",
            "--detach",
            "--force",
            str(self.worktree),
            self.starting_commit,
        )

    @staticmethod
    def _write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    # --------------------------------------------------------------- revision
    def apply_revision(
        self,
        path: str,
        replacements: list[dict[str, Any]],
        *,
        message: str = "交件版本",
    ) -> tuple[str, str]:
        """Perform the historic proofreading on the worktree and commit it.

        The exact same ``apply_replacements`` used by the revision library is
        reused, so a missing target or a non-unique target (without
        ``replace_all``) raises :class:`TextConflictError` and leaves the
        worktree and commit history untouched -- a genuine rejection.
        """
        if self.starting_commit is None:
            raise GitError("call start_submission first")
        target = self.worktree / path
        old_text = target.read_text(encoding="utf-8")
        new_text = apply_replacements(old_text, replacements)
        self._write(target, new_text)
        _git(self.worktree, "add", "-A")
        _git(self.worktree, "commit", "-q", "-m", message)
        self.submitted_commit = _git(self.worktree, "rev-parse", "HEAD").strip()
        return old_text, new_text

    def commit_landed_text(
        self, path: str, text: str, *, message: str = "交件版本"
    ) -> str:
        """Commit text that the revision library already accepted/landed.

        Used when the library is the source of truth: the worktree simply
        records the genuinely landed bytes, then the same trace applies.
        """
        if self.starting_commit is None:
            raise GitError("call start_submission first")
        self._write(self.worktree / path, text)
        _git(self.worktree, "add", "-A")
        _git(self.worktree, "commit", "-q", "-m", message)
        self.submitted_commit = _git(self.worktree, "rev-parse", "HEAD").strip()
        return self.submitted_commit

    # ------------------------------------------------------------- re-querying
    def _blob(self, commit: str, path: str) -> str:
        return _git(self.root, "show", f"{commit}:{path}")

    def trace(self, *, focus_word: str | None = None) -> TraceReport:
        """Recompute the provenance evidence from the Git objects."""
        if self.starting_commit is None or self.submitted_commit is None:
            raise GitError("both a starting and a submitted commit are required")

        sites: list[ChangeSite] = []
        changed: list[str] = []
        retained: list[str] = []
        for path in self.paths:
            old_text = self._blob(self.starting_commit, path)
            new_text = self._blob(self.submitted_commit, path)
            old_segments = segment_text(old_text)
            new_segments = segment_text(new_text)
            site = ChangeSite(path=path)
            matcher = SequenceMatcher(a=old_segments, b=new_segments, autojunk=False)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag == "equal":
                    # 前版仍见的原片段: unchanged in the submitted version.
                    retained.extend(old_segments[i1:i2])
                elif tag in {"replace", "delete"}:
                    # 到底改到哪些出处: the original fragments that changed.
                    site.old_fragments.extend(old_segments[i1:i2])
                    site.new_fragments.extend(new_segments[j1:j2])
                    changed.extend(old_segments[i1:i2])
                elif tag == "insert":
                    site.new_fragments.extend(new_segments[j1:j2])
            if site.old_fragments or site.new_fragments:
                sites.append(site)

        report = TraceReport(
            starting_commit=self.starting_commit,
            submitted_commit=self.submitted_commit,
            sites=sites,
            changed_origins=changed,
            retained_original_fragments=retained,
            focus_word=focus_word,
        )
        if focus_word:
            report.focus_occurrences_before = sum(
                text.count(focus_word)
                for text in (
                    self._blob(self.starting_commit, path) for path in self.paths
                )
            )
            report.focus_occurrences_after = sum(
                text.count(focus_word)
                for text in (
                    self._blob(self.submitted_commit, path) for path in self.paths
                )
            )
        return report

    def retained_still_visible(self, report: TraceReport) -> bool:
        """Confirm every retained original fragment is verbatim in the submitted text."""
        submitted = "\n".join(
            self._blob(report.submitted_commit, path) for path in self.paths
        )
        return all(fragment in submitted for fragment in report.retained_original_fragments)
