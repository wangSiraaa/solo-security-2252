"""End-to-end exam scenario wired on top of revision provenance.

This exercises the full requirement chain:

1. Build real provenance from Git (a starting commit and a submitted commit,
   with the same word changed at two sites and old fragments retained).
2. Turn the provenance into *materials*: retained-original fragments and the
   newly-landed changed origin.
3. Draft a new paper with two materials from *different sources*, partly
   overlapping what each of the two classes actually collected.
4. Offer an already-approved shared paper plus a single personal-paper
   finalization remaining for the day.
5. Issue real papers to both classes, record answers, and report real
   advancement seating.
6. Re-query the issued version and seating from the receipt.
7. Handle a late-arriving collection fact in both forms (issued record vs
   pending to-do) without rewriting the issued paper.
8. Check that a fresh new trainee, with no exposure, can genuinely answer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .exams import (
    CollectionRecord,
    ExamError,
    ExamService,
    Material,
    PaperSpec,
    Question,
    Trainee,
)
from .provenance import GitProvenance


def _build_provenance(work_root: Path) -> tuple[GitProvenance, dict[str, Any]]:
    gp = GitProvenance(work_root / "provenance")
    original = (
        "青灯亮起时，阿苓穿过灯市。"
        "灯市如昼，人声顶沸。"
        "桥上人声顶沸，阿苓停住。"
        "卖灯人说，今夜的灯只照归人。"
    )
    gp.start_submission({"ch1.txt": original})
    gp.apply_revision("ch1.txt", [{"old": "顶沸", "new": "鼎沸", "replace_all": True}])
    report = gp.trace(focus_word="鼎沸")
    return gp, report.to_dict()


def run_exam_scenario(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    gp, trace = _build_provenance(root)
    trace_dict = trace

    svc = ExamService()
    # Two classes, each with one advanced-eligible trainee.
    a = svc.add_trainee(Trainee("class-a-1", "甲班学员", "A", advancement_eligible=True))
    b = svc.add_trainee(Trainee("class-b-1", "乙班学员", "B", advancement_eligible=True))
    fresh = svc.add_trainee(Trainee("class-b-new", "乙班新生", "B", advancement_eligible=True))

    # Materials from two different provenance origins.
    retained_material = Material(
        "mat-retained", "旧稿（前版仍见）", "灯市如昼，人声顶沸。", "clue-lamp",
        origin_kind="retained_original",
    )
    changed_material = Material(
        "mat-changed", "新落字（交件版本）", "灯市如昼，人声鼎沸。", "clue-lamp",
        origin_kind="changed_origin",
    )
    other_material = Material(
        "mat-rain", "旧稿（前版仍见）", "雨落进青石板的缝里。", "clue-rain",
        origin_kind="retained_original",
    )
    for material in (retained_material, changed_material, other_material):
        svc.add_material(material)

    # Each class actually collected a partly-overlapping exercise.
    svc.add_collection(CollectionRecord(
        id="a-collected", trainee_id=a.id, group="A", exercise_id="ex-a",
        source="旧稿", fragment="灯市如昼，人声顶沸。", clue="clue-lamp", status="issued",
    ))
    svc.add_collection(CollectionRecord(
        id="b-collected", trainee_id=b.id, group="B", exercise_id="ex-b",
        source="旧稿", fragment="雨落进青石板的缝里。", clue="clue-rain", status="issued",
    ))

    # New paper with two materials from different sources; overlaps both classes
    # partially.  The changed material is a blind-test candidate for A's clue,
    # while the rain material overlaps B.
    new_paper_qs = [
        Question("q-lamp-changed", "点出改后的字", "鼎沸", "clue-lamp",
                 "mat-changed", "灯市如昼，人声鼎沸。"),
        Question("q-rain", "补全", "缝隙里", "clue-rain",
                 "mat-rain", "雨落进青石板的缝里。"),
    ]
    svc.add_paper(PaperSpec("p-new", "两源材料新卷", "class", new_paper_qs, class_id="A"))

    # An already-approved shared paper.
    shared_qs = [
        Question("q-shared", "改字", "鼎沸", "clue-shared",
                 "mat-changed", "灯市如昼，人声鼎沸。"),
    ]
    svc.add_paper(PaperSpec("p-shared", "已过审共用卷", "shared", shared_qs))

    # One personal-paper finalization remains for the whole day.
    personal_qs = [
        Question("q-personal", "释义", "归人", "clue-personal",
                 "mat-retained", "今夜的灯只照归人。"),
    ]
    svc.add_paper(PaperSpec("p-personal", "个人卷", "personal", personal_qs))

    scenario: dict[str, Any] = {
        "trace": trace_dict,
        "materials": [m.to_dict() for m in (retained_material, changed_material, other_material)],
    }

    # Judgement: which provenance origin proves the shared clue is exposed.
    scenario["shared_clue_verdict"] = svc.same_clue_exposed(
        ["mat-retained", "mat-changed"], group="A"
    )

    # --- Issue to class A on the new paper.  It contains the exposed lamp
    # question (from A's own issued record), so blind-test issuance is refused.
    try:
        svc.issue("p-new", recipients=[a.id], group="A")
        scenario["a_issue_status"] = "issued"
    except ExamError as exc:
        scenario["a_issue_status"] = "refused"
        scenario["a_issue_reason"] = str(exc)

    # Class A may instead take the approved shared paper (no overlap with A's log
    # on its clue) ...
    shared_to_a = svc.issue("p-shared", recipients=[a.id], group="A")
    scenario["shared_to_a"] = shared_to_a
    # ... or a personal paper (using the single remaining finalization).
    personal_to_a = svc.issue("p-personal", recipients=[a.id], group="A")
    scenario["personal_to_a"] = personal_to_a

    # --- Issue to class B on the same new paper: the rain question overlaps B.
    try:
        svc.issue("p-new", recipients=[b.id], group="B")
        scenario["b_issue_status"] = "issued"
    except ExamError as exc:
        scenario["b_issue_status"] = "refused"
        scenario["b_issue_reason"] = str(exc)

    # B can receive the shared paper (its clue is not in B's log).
    shared_to_b = svc.issue("p-shared", recipients=[b.id], group="B")
    scenario["shared_to_b"] = shared_to_b

    # --- Answers and seating on the shared paper.
    svc.submit(shared_to_a["receipt_id"], a.id, {"q-shared": "鼎沸"},
               deadline="2999-01-01T00:00:00+00:00")
    svc.submit(shared_to_b["receipt_id"], b.id, {"q-shared": "鼎沸"},
               deadline="2999-01-01T00:00:00+00:00")
    scenario["a_seating"] = svc.seating(shared_to_a["receipt_id"], a.id)
    scenario["b_seating"] = svc.seating(shared_to_b["receipt_id"], b.id)

    # --- A late record arrives *after* issuance, in both forms.
    late_issued = CollectionRecord(
        id="late-issued", trainee_id=b.id, group="B", exercise_id="ex-late",
        source="旧稿", fragment="灯市如昼，人声顶沸。", clue="clue-shared", status="issued",
    )
    scenario["late_issued"] = svc.record_late_collection(shared_to_b["receipt_id"], late_issued)
    late_pending = CollectionRecord(
        id="late-pending", trainee_id=b.id, group="B", exercise_id="ex-todo",
        source="旧稿", fragment="灯市如昼，人声顶沸。", clue="clue-shared", status="pending",
    )
    scenario["late_pending"] = svc.record_late_collection(shared_to_b["receipt_id"], late_pending)
    scenario["b_receipt_requery"] = svc.requery(shared_to_b["receipt_id"])

    # --- Re-query A's receipt: version and seating unchanged.
    scenario["a_receipt_requery"] = svc.requery(shared_to_a["receipt_id"])

    # --- Fresh trainee: no exposure, can genuinely answer the new paper's
    # clean-overlap-free question set?  The new paper is exposed for A but not
    # for a B trainee whose own log lacks the lamp clue.  Use a demoted paper
    # with only the rain question to show a genuinely answerable, unexposed paper.
    clean_paper = PaperSpec(
        "p-clean", "无暴露新卷", "class",
        [Question("q-clean", "补全", "缝隙里", "clue-none",
                  "mat-rain", "雨落进青石板的缝里。")],
        class_id="B",
    )
    svc.add_paper(clean_paper)
    issued_fresh = svc.issue("p-clean", recipients=[fresh.id], group="B")
    fresh_answer = svc.submit(
        issued_fresh["receipt_id"], fresh.id, {"q-clean": "缝隙里"},
        deadline="2999-01-01T00:00:00+00:00",
    )
    scenario["fresh_issue"] = issued_fresh
    scenario["fresh_answer"] = fresh_answer
    scenario["fresh_receivable"] = svc.receivable_papers(fresh.id)

    # --- Cross-group related exercise, then check which papers each can receive.
    scenario["receivable_a"] = svc.receivable_papers(a.id)
    scenario["receivable_b"] = svc.receivable_papers(b.id)

    # --- Issue a related exercise (previously collected by the *other* group)
    # to fresh; then verify only his own log decides what he receives.
    related = svc.issue_related_exercise(
        "p-new", trainee_id=fresh.id, related_group="A", allow_exposed=False
    )
    scenario["related_to_fresh"] = related
    scenario["fresh_receivable_after_related"] = svc.receivable_papers(fresh.id)

    scenario["service"] = svc
    scenario["provenance"] = gp
    scenario["state_dir"] = str(root)
    return scenario
