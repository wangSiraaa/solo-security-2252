"""Exam-administration service: papers, exposure control, receipts and seating.

This layer sits on top of the proofreading simulation.  The proofreading
*revision provenance* (see :mod:`proofdesk.provenance`) is treated as the
"source" (来源) that provides material for drafting papers.  The exam office
(考务处) then owns:

* the per-trainee collection log (亲领练习实录),
* paper-setting roles and usable paper materials (出卷岗位 / 可用卷材),
* issuing ("实发") an *immutable* paper version,
* answering, sign-off receipts (回条),
* real advancement seating (真实进阶入席),
* reconciling collection facts that arrive *after* issuance without ever
  rewriting the issued paper (补来的领练事实不改写实发卷).

Core rules decoded from the materials
=====================================

1. **Exposure is orthogonal to authorization.**  A revision may be perfectly
   authorized (the proofdesk mandate is unchanged), yet a question derived from
   it can still be exposed if it is a *light variation* of an original fragment
   a trainee already collected (已领取原片).  "许可不变也要识别暴露".
2. **Exposure is judged from provenance origin kind.**  The two kinds of source
   are the *retained original fragments* (前版仍见的原片段, i.e. the old draft
   that was once public) and the *changed origins* (新落字).  Two materials from
   different sources expose the same answering clue when their clue is shared
   and at least one is anchored in a retained-original fragment that matches a
   collected exercise.
3. **Issued papers are immutable snapshots.**  A receipt (回条) re-queries the
   exact issued version hash and the seating result.  Later collection records
   are reconciled *against* the snapshot, never by rewriting it.
4. **Issued vs pending records differ.**  An actually-issued old exercise
   (发出记录) can create exposure after the fact; an unissued to-do
   (未实发的待办) does not count as exposure.
5. **Seating requires eligibility, plus on-time submission for material papers.**
   有进阶课资格的人若收到资料卷还要按时交卷才可入席.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from .common import canonical_json, now_iso

# A "light variation" (轻改) is a near-copy: high textual similarity.  An exact
# copy also counts and is simply the similarity == 1.0 case.
LIGHT_EDIT_THRESHOLD = 0.70


def similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(a=a, b=b, autojunk=False).ratio()


def is_light_variation(original: str, candidate: str) -> bool:
    """True when ``candidate`` is a near-copy of ``original`` (轻改/照抄)."""
    return similarity(original, candidate) >= LIGHT_EDIT_THRESHOLD


def version_hash(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


class ExamError(RuntimeError):
    """Raised when a paper cannot be issued under the requested policy."""


@dataclass(frozen=True)
class Trainee:
    id: str
    name: str
    group: str
    advancement_eligible: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "group": self.group,
            "advancement_eligible": self.advancement_eligible,
        }


@dataclass(frozen=True)
class CollectionRecord:
    """One entry of the per-trainee collection log (亲领练习实录).

    ``status`` is decisive for late reconciliation:

    * ``"issued"``  -- 发出记录: the exercise was actually issued (counts as
      exposure once a matching question exists).
    * ``"pending"`` -- 未实发的待办: planned but never issued (never exposure).
    """

    id: str
    trainee_id: str
    group: str
    exercise_id: str
    source: str
    fragment: str
    clue: str
    status: str = "issued"
    recorded_at: str = field(default_factory=now_iso)

    def __post_init__(self) -> None:
        if self.status not in {"issued", "pending"}:
            raise ValueError(f"unknown collection status: {self.status}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "trainee_id": self.trainee_id,
            "group": self.group,
            "exercise_id": self.exercise_id,
            "source": self.source,
            "fragment": self.fragment,
            "clue": self.clue,
            "status": self.status,
            "recorded_at": self.recorded_at,
        }


@dataclass(frozen=True)
class Material:
    """A paper material segment (卷材), tied back to a provenance origin.

    ``origin_kind`` is one of:

    * ``"retained_original"`` -- 前版仍见的原片段 (the public old draft).
    * ``"changed_origin"``    -- 实际修订后新落的文字.
    """

    id: str
    source: str
    text: str
    clue: str
    origin_kind: str = "changed_origin"

    def __post_init__(self) -> None:
        if self.origin_kind not in {"retained_original", "changed_origin"}:
            raise ValueError(f"unknown origin_kind: {self.origin_kind}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "text": self.text,
            "clue": self.clue,
            "origin_kind": self.origin_kind,
        }


@dataclass(frozen=True)
class Question:
    id: str
    prompt: str
    answer: str
    clue: str
    material_id: str
    fragment: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "answer": self.answer,
            "clue": self.clue,
            "material_id": self.material_id,
            "fragment": self.fragment,
        }


@dataclass
class PaperSpec:
    """A paper draft.  It is not yet issued; :meth:`ExamService.issue` snapshots it."""

    id: str
    title: str
    kind: str  # "shared" | "class" | "personal" | "material"
    questions: list[Question] = field(default_factory=list)
    class_id: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"shared", "class", "personal", "material"}:
            raise ValueError(f"unknown paper kind: {self.kind}")

    def content_payload(self) -> dict[str, Any]:
        return {
            "paper_id": self.id,
            "kind": self.kind,
            "title": self.title,
            "class_id": self.class_id,
            "questions": [q.to_dict() for q in self.questions],
        }

    def version(self) -> str:
        return version_hash(self.content_payload())

    def source_material_ids(self) -> list[str]:
        """Distinct material ids referenced by this paper's questions."""
        return sorted({q.material_id for q in self.questions})


@dataclass(frozen=True)
class ExposureFinding:
    question_id: str
    collection_id: str
    clue: str
    similarity: float
    kind: str  # "light_variation" | "exact_reuse"
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "collection_id": self.collection_id,
            "clue": self.clue,
            "similarity": round(self.similarity, 3),
            "kind": self.kind,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class IssuedPaper:
    """An immutable issuance snapshot.  Never edited after creation."""

    snapshot_id: str
    receipt_id: str
    paper_id: str
    paper_kind: str
    title: str
    version: str
    issued_at: str
    recipients: tuple[str, ...]
    group: str | None
    questions: tuple[Question, ...]
    exposure_findings: tuple[ExposureFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "receipt_id": self.receipt_id,
            "paper_id": self.paper_id,
            "paper_kind": self.paper_kind,
            "title": self.title,
            "version": self.version,
            "issued_at": self.issued_at,
            "recipients": list(self.recipients),
            "group": self.group,
            "questions": [q.to_dict() for q in self.questions],
            "exposure_findings": [f.to_dict() for f in self.exposure_findings],
        }


@dataclass
class Submission:
    trainee_id: str
    submitted_at: str
    answers: dict[str, str]
    on_time: bool
    correct: bool
    revision: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "trainee_id": self.trainee_id,
            "submitted_at": self.submitted_at,
            "answers": dict(self.answers),
            "on_time": self.on_time,
            "correct": self.correct,
            "revision": self.revision,
        }


@dataclass
class ReceiptRecord:
    receipt_id: str
    snapshot: IssuedPaper
    submissions: dict[str, Submission] = field(default_factory=dict)
    # Post-issuance reconciliation notes.  They are appended, never applied by
    # mutating the snapshot.
    reconciliation_notes: list[dict[str, Any]] = field(default_factory=list)
    extra_exposure: list[ExposureFinding] = field(default_factory=list)


class ExamService:
    """In-memory exam-administration service."""

    def __init__(self) -> None:
        self.trainees: dict[str, Trainee] = {}
        self.collections: dict[str, CollectionRecord] = {}
        self.materials: dict[str, Material] = {}
        self.papers: dict[str, PaperSpec] = {}
        self.receipts: dict[str, ReceiptRecord] = {}
        self._snapshot_seq = 0
        self._receipt_seq = 0
        # 当日余下仅一次能定稿的个人卷手续.
        self.personal_finalizations_left = 1

    # ------------------------------------------------------------- registration
    def add_trainee(self, trainee: Trainee) -> Trainee:
        self.trainees[trainee.id] = trainee
        return trainee

    def add_material(self, material: Material) -> Material:
        self.materials[material.id] = material
        return material

    def add_paper(self, paper: PaperSpec) -> PaperSpec:
        self.papers[paper.id] = paper
        return paper

    def add_collection(self, record: CollectionRecord) -> CollectionRecord:
        self.collections[record.id] = record
        return record

    def trainee_group(self, trainee_id: str) -> str | None:
        trainee = self.trainees.get(trainee_id)
        return trainee.group if trainee else None

    # --------------------------------------------------------- exposure analysis
    def _records_for(self, *, group: str | None, trainee_ids: tuple[str, ...]) -> list[CollectionRecord]:
        seen: list[CollectionRecord] = []
        for record in self.collections.values():
            if trainee_ids and record.trainee_id in trainee_ids:
                seen.append(record)
            elif group is not None and record.group == group:
                seen.append(record)
        return seen

    def exposure_for_questions(
        self,
        questions: list[Question],
        *,
        group: str | None = None,
        trainee_ids: tuple[str, ...] = (),
    ) -> list[ExposureFinding]:
        """Find questions that re-use a collected original fragment (原片).

        Only ``status == "issued"`` records count.  A ``pending`` to-do does not
        expose anything because it was never actually handed out.
        """
        records = [
            r for r in self._records_for(group=group, trainee_ids=trainee_ids)
            if r.status == "issued"
        ]
        findings: list[ExposureFinding] = []
        for question in questions:
            for record in records:
                if question.clue != record.clue:
                    continue
                ratio = similarity(record.fragment, question.fragment)
                if ratio >= LIGHT_EDIT_THRESHOLD:
                    kind = "exact_reuse" if ratio >= 0.999 else "light_variation"
                    findings.append(ExposureFinding(
                        question_id=question.id,
                        collection_id=record.id,
                        clue=question.clue,
                        similarity=ratio,
                        kind=kind,
                        detail=(
                            f"题目 {question.id} 是已领取原片 {record.exercise_id} 的"
                            f"{'照抄' if kind == 'exact_reuse' else '轻改'}，"
                            "许可是否变化不影响暴露判定"
                        ),
                    ))
        return findings

    def same_clue_exposed(
        self,
        material_ids: list[str],
        *,
        group: str | None = None,
        trainee_ids: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Judge whether two materials from different sources share an exposed clue.

        The judgment source is the *provenance origin kind*: only a clue anchored
        in a ``retained_original`` fragment (i.e. the public old draft) that
        matches a collected exercise counts as exposed.  A ``changed_origin``
        fragment is the newly landed text and is a candidate for a blind-test
        question (盲测题).
        """
        materials = [self.materials[m] for m in material_ids]
        issued = [
            r for r in self._records_for(group=group, trainee_ids=trainee_ids)
            if r.status == "issued"
        ]
        exposed_clues: dict[str, dict[str, Any]] = {}
        for material in materials:
            if material.origin_kind != "retained_original":
                continue
            for record in issued:
                if record.clue != material.clue:
                    continue
                if is_light_variation(record.fragment, material.text):
                    exposed_clues[material.clue] = {
                        "clue": material.clue,
                        "judged_from": "retained_original_provenance",
                        "material_id": material.id,
                        "source": material.source,
                        "collection_id": record.id,
                        "similarity": round(similarity(record.fragment, material.text), 3),
                    }
        shared_clues = sorted(
            clue for clue in exposed_clues
            if sum(1 for m in materials if m.clue == clue) > 1
        )
        return {
            "materials": material_ids,
            "exposed_clues": exposed_clues,
            "shared_exposed_clues": shared_clues,
            "pending_ignored": sorted(
                r.id for r in self._records_for(group=group, trainee_ids=trainee_ids)
                if r.status == "pending"
            ),
        }

    # ------------------------------------------------------------------- issuing
    def issue(
        self,
        paper_id: str,
        *,
        recipients: list[str],
        group: str | None = None,
        allow_exposed: bool = False,
        now: str | None = None,
    ) -> dict[str, Any]:
        """Issue an immutable snapshot and return a receipt (回条).

        If the paper exposes a collected original and ``allow_exposed`` is False,
        issuance raises :class:`ExamError` -- a genuine refusal to hand out an
        exposed blind-test paper.  ``allow_exposed=True`` is for practice papers
        that are knowingly exposed; those still cannot seat a blind test.
        """
        paper = self.papers.get(paper_id)
        if paper is None:
            raise KeyError(paper_id)
        # 当日余下仅一次能定稿的个人卷手续: only personal papers consume the quota.
        if paper.kind == "personal" and self.personal_finalizations_left <= 0:
            raise ExamError("当日已无剩余的个人卷定稿手续")

        findings = self.exposure_for_questions(
            paper.questions, group=group, trainee_ids=tuple(recipients)
        )
        if findings and not allow_exposed:
            raise ExamError(
                "该卷含已领取原片的暴露题：" + ", ".join(f.question_id for f in findings)
            )

        issued_at = now or now_iso()
        self._snapshot_seq += 1
        self._receipt_seq += 1
        snapshot = IssuedPaper(
            snapshot_id=f"snap-{self._snapshot_seq:04d}",
            receipt_id=f"rcp-{self._receipt_seq:04d}",
            paper_id=paper.id,
            paper_kind=paper.kind,
            title=paper.title,
            version=paper.version(),
            issued_at=issued_at,
            recipients=tuple(recipients),
            group=group,
            questions=tuple(paper.questions),
            exposure_findings=tuple(findings),
        )
        receipt = ReceiptRecord(receipt_id=snapshot.receipt_id, snapshot=snapshot)
        self.receipts[receipt.receipt_id] = receipt
        if paper.kind == "personal":
            self.personal_finalizations_left -= 1
        return {
            "receipt_id": receipt.receipt_id,
            "snapshot_id": snapshot.snapshot_id,
            "version": snapshot.version,
            "kind": paper.kind,
            "exposure_findings": [f.to_dict() for f in findings],
        }

    # ---------------------------------------------------------------- answering
    def submit(
        self,
        receipt_id: str,
        trainee_id: str,
        answers: dict[str, str],
        *,
        now: str | None = None,
        deadline: str | None = None,
        on_time_selector: Any = None,
    ) -> dict[str, Any]:
        """Record an answer submission against an issued snapshot.

        ``on_time_selector(submitted_at, deadline) -> bool`` lets the caller
        decide timeliness; defaults to comparing ISO strings when a deadline is
        supplied.
        """
        receipt = self._receipt(receipt_id)
        submitted_at = now or now_iso()
        if on_time_selector is not None:
            on_time = bool(on_time_selector(submitted_at, deadline))
        elif deadline is not None:
            on_time = submitted_at <= deadline
        else:
            on_time = True

        questions = receipt.snapshot.questions
        correct = all(
            answers.get(q.id, "").strip() == q.answer.strip() for q in questions
        )
        existing = receipt.submissions.get(trainee_id)
        revision = existing.revision + 1 if existing else 1
        submission = Submission(
            trainee_id=trainee_id,
            submitted_at=submitted_at,
            answers=dict(answers),
            on_time=on_time,
            correct=correct,
            revision=revision,
        )
        receipt.submissions[trainee_id] = submission
        return {"submission": submission.to_dict(), "seating": self.seating(receipt_id, trainee_id)}

    # ------------------------------------------------------------------ seating
    def seating(self, receipt_id: str, trainee_id: str) -> dict[str, Any]:
        """Real advancement seating (真实进阶入席)."""
        receipt = self._receipt(receipt_id)
        trainee = self.trainees.get(trainee_id)
        if trainee is None:
            return {"status": "unknown_trainee", "reason": "未登记的学员"}
        if not trainee.advancement_eligible:
            return {"status": "not_eligible", "reason": "无进阶课资格"}
        requires_submission = receipt.snapshot.paper_kind == "material"
        if requires_submission:
            submission = receipt.submissions.get(trainee_id)
            if submission is None:
                return {"status": "awaiting_submission", "reason": "资料卷须按时交卷才可入席"}
            if not submission.on_time:
                return {"status": "not_seated_late", "reason": "资料卷逾期交卷，不可入席"}
        return {"status": "seated", "reason": "符合进阶入席条件", "submission_required": requires_submission}

    # ------------------------------------------------------------------ receipts
    def _receipt(self, receipt_id: str) -> ReceiptRecord:
        if receipt_id not in self.receipts:
            raise KeyError(receipt_id)
        return self.receipts[receipt_id]

    def requery(self, receipt_id: str) -> dict[str, Any]:
        """Re-query the issued version and seating result from a receipt (回条)."""
        receipt = self._receipt(receipt_id)
        snap = receipt.snapshot
        return {
            "receipt_id": receipt.receipt_id,
            "snapshot_id": snap.snapshot_id,
            "paper_id": snap.paper_id,
            "paper_kind": snap.paper_kind,
            "issued_version": snap.version,
            "issued_at": snap.issued_at,
            "recipients": list(snap.recipients),
            "group": snap.group,
            "questions": [q.to_dict() for q in snap.questions],
            "exposure_findings_at_issue": [f.to_dict() for f in snap.exposure_findings],
            "submissions": {tid: s.to_dict() for tid, s in receipt.submissions.items()},
            "seating": {tid: self.seating(receipt_id, tid) for tid in snap.recipients},
            "reconciliation_notes": list(receipt.reconciliation_notes),
            "extra_exposure": [f.to_dict() for f in receipt.extra_exposure],
        }

    # ------------------------------------------------- late collection records
    def record_late_collection(
        self, receipt_id: str, record: CollectionRecord
    ) -> dict[str, Any]:
        """Reconcile a collection fact that arrived *after* issuance.

        The issued snapshot is never rewritten.  The fact is checked against the
        snapshot's questions:

        * ``pending`` (未实发的待办) -- recorded, no exposure, no note.
        * ``issued`` (发出记录) + matching exposed question -- a reconciliation
          note and ``extra_exposure`` are appended to the receipt; the original
          issued version is retained unchanged.
        """
        receipt = self._receipt(receipt_id)
        self.collections[record.id] = record
        if record.status == "pending":
            receipt.reconciliation_notes.append({
                "at": now_iso(),
                "record_id": record.id,
                "kind": "pending_only",
                "applied_to_issued_version": False,
                "note": "只补到未实发的待办，不计为暴露，不改写实发卷",
            })
            return {"reconciled": True, "exposure": False, "issued_version": receipt.snapshot.version}

        findings = self.exposure_for_questions(
            list(receipt.snapshot.questions),
            group=record.group,
            trainee_ids=(record.trainee_id,),
        )
        findings = [f for f in findings if f.collection_id == record.id]
        if findings:
            receipt.extra_exposure.extend(findings)
            receipt.reconciliation_notes.append({
                "at": now_iso(),
                "record_id": record.id,
                "kind": "issued_record_exposes",
                "applied_to_issued_version": False,
                "issued_version": receipt.snapshot.version,
                "question_ids": [f.question_id for f in findings],
                "note": "补到的是已发出记录，事后发现暴露；不改写实发卷，只在回条上追加核对",
            })
        else:
            receipt.reconciliation_notes.append({
                "at": now_iso(),
                "record_id": record.id,
                "kind": "issued_record_no_conflict",
                "applied_to_issued_version": False,
                "issued_version": receipt.snapshot.version,
            })
        return {
            "reconciled": True,
            "exposure": bool(findings),
            "issued_version": receipt.snapshot.version,
            "extra_exposure": [f.to_dict() for f in findings],
        }

    # ------------------------------------- cross-group related exercises
    def issue_related_exercise(
        self,
        paper_id: str,
        *,
        trainee_id: str,
        related_group: str,
        allow_exposed: bool = False,
        now: str | None = None,
    ) -> dict[str, Any]:
        """Issue a related exercise collected by *another* group to one trainee.

        Exposure is evaluated against *that trainee's own* issued collection log
        only, so a paper that exposes another group's record but not this
        trainee's record is still issuable to him.  The related group is recorded
        for provenance on the receipt but does not, by itself, expose this
        trainee.
        """
        result = self.issue(
            paper_id,
            recipients=[trainee_id],
            group=None,  # judge against the trainee's own log, not the group's
            allow_exposed=allow_exposed,
            now=now,
        )
        result["related_group"] = related_group
        result["recipient_group"] = self.trainee_group(trainee_id)
        return result

    def receivable_papers(self, trainee_id: str) -> dict[str, Any]:
        """Which of the registered papers this trainee can actually receive.

        A paper is receivable when it is free of exposure *to this trainee's own
        issued collection log* (and, for personal papers, within the day's
        remaining finalization quota).  Group membership and advancement
        eligibility are reported alongside for the seating check.
        """
        trainee = self.trainees.get(trainee_id)
        if trainee is None:
            raise KeyError(trainee_id)
        receivable: list[dict[str, Any]] = []
        blocked: list[dict[str, Any]] = []
        for paper in self.papers.values():
            findings = self.exposure_for_questions(
                paper.questions, group=None, trainee_ids=(trainee_id,)
            )
            quota_ok = paper.kind != "personal" or self.personal_finalizations_left > 0
            exposure_ok = not findings
            if exposure_ok and quota_ok:
                receivable.append({
                    "paper_id": paper.id,
                    "kind": paper.kind,
                    "title": paper.title,
                })
            else:
                blocked.append({
                    "paper_id": paper.id,
                    "kind": paper.kind,
                    "reason": (
                        "暴露" if not exposure_ok else "个人卷定稿手续已用尽"
                    ),
                    "exposed_question_ids": [f.question_id for f in findings],
                })
        return {
            "trainee_id": trainee_id,
            "group": trainee.group,
            "advancement_eligible": trainee.advancement_eligible,
            "receivable": receivable,
            "blocked": blocked,
            "receivable_paper_ids": [p["paper_id"] for p in receivable],
        }

    def receipt_for_questions(self, questions: list[Question]) -> dict[str, tuple[str, ...]]:
        """Map a question id to receipt ids whose snapshot contains it."""
        mapping: dict[str, tuple[str, ...]] = {}
        for receipt in self.receipts.values():
            for q in receipt.snapshot.questions:
                current = list(mapping.get(q.id, ()))
                current.append(receipt.receipt_id)
                mapping[q.id] = tuple(current)
        return mapping
