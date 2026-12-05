from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from proofdesk.exam_scenario import run_exam_scenario
from proofdesk.exams import (
    CollectionRecord,
    ExamError,
    ExamService,
    Material,
    PaperSpec,
    Question,
    Trainee,
)
from proofdesk.library import TextConflictError
from proofdesk.provenance import GitProvenance, _git


def _git_head(root: Path) -> str:
    return _git(root, "rev-parse", "HEAD").strip()


class GitProvenanceTests(unittest.TestCase):
    def test_same_word_two_sites_and_retained_original_fragments(self):
        with tempfile.TemporaryDirectory() as tmp:
            gp = GitProvenance(Path(tmp) / "prov")
            original = (
                "青灯亮起时，阿苓穿过灯市。"
                "灯市如昼，人声顶沸。"
                "桥上人声顶沸，阿苓停住。"
                "卖灯人说，今夜的灯只照归人。"
            )
            gp.start_submission({"ch1.txt": original})

            # A real proofreading edit on the same word at two sites.
            old, new = gp.apply_revision(
                "ch1.txt",
                [{"old": "顶沸", "new": "鼎沸", "replace_all": True}],
            )
            self.assertEqual(old, original)
            self.assertEqual(new.count("鼎沸"), 2)

            # Re-query the trace from the Git objects (回查).
            report = gp.trace(focus_word="鼎沸")
            self.assertEqual(report.starting_commit, gp.starting_commit)
            self.assertEqual(report.submitted_commit, gp.submitted_commit)
            self.assertTrue(report.same_word_multiple_sites)
            self.assertEqual(report.focus_occurrences_before, 0)
            self.assertEqual(report.focus_occurrences_after, 2)

            # 到底改到哪些出处: the two segments that held 顶沸.
            changed = report.changed_origins
            self.assertTrue(any("灯市如昼" in frag for frag in changed))
            self.assertTrue(any("桥上人声" in frag for frag in changed))
            self.assertTrue(all("顶沸" in frag for frag in changed))

            # 前版仍见的原片段: untouched opening and closing sentences.
            retained = report.retained_original_fragments
            self.assertIn("青灯亮起时，阿苓穿过灯市。", retained)
            self.assertIn("卖灯人说，今夜的灯只照归人。", retained)
            self.assertNotIn("桥上人声顶沸，阿苓停住。", retained)
            self.assertTrue(gp.retained_still_visible(report))

    def test_rejection_is_genuine_and_does_not_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            gp = GitProvenance(Path(tmp) / "prov")
            gp.start_submission({"ch1.txt": "灯市如昼，人声顶沸。她走过灯市，停住。"})
            with self.assertRaises(TextConflictError):
                # Non-unique '灯市' without replace_all.
                gp.apply_revision("ch1.txt", [{"old": "灯市", "new": "灯坊"}])
            self.assertIsNone(gp.submitted_commit)
            # The rejected revision left the worktree text untouched and added
            # no commit -- a genuine rejection, not a silent partial write.
            untouched = (gp.worktree / "ch1.txt").read_text(encoding="utf-8")
            self.assertEqual(untouched, "灯市如昼，人声顶沸。她走过灯市，停住。")
            self.assertEqual(
                _git_head(gp.root) , gp.starting_commit
            )

    def test_missing_target_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            gp = GitProvenance(Path(tmp) / "prov")
            gp.start_submission({"ch1.txt": "人声顶沸。"})
            with self.assertRaises(TextConflictError):
                gp.apply_revision("ch1.txt", [{"old": "不存在的字", "new": "新字"}])
            self.assertIsNone(gp.submitted_commit)


class ExposureTests(unittest.TestCase):
    def _service(self) -> ExamService:
        svc = ExamService()
        svc.add_trainee(Trainee("a", "甲", "A", advancement_eligible=True))
        svc.add_trainee(Trainee("b", "乙", "B", advancement_eligible=True))
        svc.add_trainee(Trainee("c", "丙", "C", advancement_eligible=True))
        # Group A collected the original fragment (an actually-issued record).
        svc.add_collection(CollectionRecord(
            id="a-collected",
            trainee_id="a",
            group="A",
            exercise_id="ex-original",
            source="旧稿",
            fragment="灯市如昼，人声顶沸。",
            clue="clue-lamp",
            status="issued",
        ))
        return svc

    def test_light_variation_exposes_even_when_permission_unchanged(self):
        svc = self._service()
        light = Question(
            "q-light", "请补全描写", "鼎沸", "clue-lamp", "m-new",
            "灯市如昼，人声鼎沸。",
        )
        svc.add_paper(PaperSpec("p-blind", "盲测卷", "class", [light], class_id="A"))
        # Permission (no mandate change here) is irrelevant: exposure is judged.
        with self.assertRaises(ExamError):
            svc.issue("p-blind", recipients=["a"], group="A")
        practice = svc.issue("p-blind", recipients=["a"], group="A", allow_exposed=True)
        self.assertEqual(len(practice["exposure_findings"]), 1)
        self.assertEqual(practice["exposure_findings"][0]["kind"], "light_variation")

    def test_pending_todo_does_not_expose_but_issued_record_does(self):
        svc = self._service()
        q = Question("q1", "默写", "鼎沸", "clue-lamp", "m", "灯市如昼，人声鼎沸。")
        svc.add_paper(PaperSpec("p1", "卷", "class", [q], class_id="A"))
        # A late record that is only an unissued to-do must not expose.
        rec = CollectionRecord(
            id="a-pending", trainee_id="a", group="A", exercise_id="ex-todo",
            source="旧稿", fragment="灯市如昼，人声顶沸。", clue="clue-lamp",
            status="pending",
        )
        svc.collections[rec.id] = rec
        # Remove the actually-issued collection for this check.
        svc.collections.pop("a-collected")
        issued = svc.issue("p1", recipients=["a"], group="A")
        self.assertEqual(issued["exposure_findings"], [])

    def test_same_clue_two_sources_judged_from_retained_original_provenance(self):
        svc = self._service()
        retained = Material(
            "m-retained", "旧稿", "灯市如昼，人声顶沸。", "clue-lamp",
            origin_kind="retained_original",
        )
        changed = Material(
            "m-changed", "新落字", "灯市如昼，人声鼎沸。", "clue-lamp",
            origin_kind="changed_origin",
        )
        svc.add_material(retained)
        svc.add_material(changed)
        verdict = svc.same_clue_exposed(["m-retained", "m-changed"], group="A")
        self.assertEqual(verdict["shared_exposed_clues"], ["clue-lamp"])
        self.assertEqual(
            verdict["exposed_clues"]["clue-lamp"]["judged_from"],
            "retained_original_provenance",
        )
        # A changed-origin-only pair does not prove exposure on its own.
        only_changed = svc.same_clue_exposed(["m-changed"], group="A")
        self.assertEqual(only_changed["shared_exposed_clues"], [])


class SeatingAndReceiptTests(unittest.TestCase):
    def _service(self) -> ExamService:
        svc = ExamService()
        svc.add_trainee(Trainee("a", "甲", "A", advancement_eligible=True))
        svc.add_trainee(Trainee("b", "乙", "B", advancement_eligible=True))
        svc.add_trainee(Trainee("n", "丁", "N", advancement_eligible=False))
        return svc

    def test_material_paper_requires_on_time_submission_to_seat(self):
        svc = self._service()
        q = Question("q1", "翻译", "雨落进缝隙里", "clue-rain", "m", "雨落进缝隙里。")
        svc.add_paper(PaperSpec("p-mat", "资料卷", "material", [q]))
        issued = svc.issue("p-mat", recipients=["b"], group="B")
        rid = issued["receipt_id"]

        self.assertEqual(svc.seating(rid, "b")["status"], "awaiting_submission")
        late = svc.submit(rid, "b", {"q1": "雨落进缝隙里"}, deadline="2000-01-01T00:00:00+00:00")
        self.assertEqual(late["seating"]["status"], "not_seated_late")
        on_time = svc.submit(rid, "b", {"q1": "雨落进缝隙里"}, deadline="2999-01-01T00:00:00+00:00")
        self.assertEqual(on_time["seating"]["status"], "seated")

        # Without advancement eligibility, no submission helps.
        self.assertEqual(svc.seating(rid, "n")["status"], "not_eligible")

    def test_receipt_requery_returns_issued_version_and_seating(self):
        svc = self._service()
        q = Question("q1", "翻译", "雨落进缝隙里", "clue-rain", "m", "雨落进缝隙里。")
        svc.add_paper(PaperSpec("p-mat", "资料卷", "material", [q]))
        issued = svc.issue("p-mat", recipients=["b"], group="B")
        svc.submit(issued["receipt_id"], "b", {"q1": "雨落进缝隙里"}, deadline="2999-01-01T00:00:00+00:00")
        requery = svc.requery(issued["receipt_id"])
        self.assertEqual(requery["issued_version"], issued["version"])
        self.assertEqual(requery["seating"]["b"]["status"], "seated")
        self.assertEqual(requery["recipients"], ["b"])


class LateReconciliationTests(unittest.TestCase):
    def test_issued_record_after_issue_does_not_rewrite_snapshot(self):
        svc = ExamService()
        svc.add_trainee(Trainee("a", "甲", "A", advancement_eligible=True))
        light = Question(
            "q-light", "补全", "鼎沸", "clue-lamp", "m", "灯市如昼，人声鼎沸。"
        )
        svc.add_paper(PaperSpec("p-clean", "干净卷", "class", [light], class_id="A"))
        issued = svc.issue("p-clean", recipients=["a"], group="A")
        version_before = issued["version"]

        # The collection log arrives only after issuance -- an issued record.
        rec = CollectionRecord(
            id="late-issued", trainee_id="a", group="A", exercise_id="ex-original",
            source="旧稿", fragment="灯市如昼，人声顶沸。", clue="clue-lamp",
            status="issued",
        )
        result = svc.record_late_collection(issued["receipt_id"], rec)
        self.assertTrue(result["exposure"])
        self.assertEqual(result["issued_version"], version_before)

        requery = svc.requery(issued["receipt_id"])
        self.assertEqual(requery["issued_version"], version_before)
        self.assertEqual(len(requery["extra_exposure"]), 1)
        note = requery["reconciliation_notes"][-1]
        self.assertEqual(note["kind"], "issued_record_exposes")
        self.assertFalse(note["applied_to_issued_version"])

    def test_pending_todo_after_issue_is_recorded_without_exposure(self):
        svc = ExamService()
        svc.add_trainee(Trainee("a", "甲", "A", advancement_eligible=True))
        light = Question(
            "q-light", "补全", "鼎沸", "clue-lamp", "m", "灯市如昼，人声鼎沸。"
        )
        svc.add_paper(PaperSpec("p-clean", "干净卷", "class", [light], class_id="A"))
        issued = svc.issue("p-clean", recipients=["a"], group="A")
        rec = CollectionRecord(
            id="late-pending", trainee_id="a", group="A", exercise_id="ex-todo",
            source="旧稿", fragment="灯市如昼，人声顶沸。", clue="clue-lamp",
            status="pending",
        )
        result = svc.record_late_collection(issued["receipt_id"], rec)
        self.assertFalse(result["exposure"])
        note = svc.requery(issued["receipt_id"])["reconciliation_notes"][-1]
        self.assertEqual(note["kind"], "pending_only")


class SharedPaperAndCrossGroupTests(unittest.TestCase):
    def test_shared_paper_may_be_issued_and_personal_quota_is_single(self):
        svc = ExamService()
        svc.add_trainee(Trainee("a", "甲", "A", advancement_eligible=True))
        svc.add_trainee(Trainee("b", "乙", "B", advancement_eligible=True))
        q = Question("q1", "翻译", "雨落进缝隙里", "clue-rain", "m", "雨落进缝隙里。")
        svc.add_paper(PaperSpec("p-shared", "共用卷", "shared", [q]))
        svc.add_paper(PaperSpec("p-personal", "个人卷", "personal", [q]))

        shared = svc.issue("p-shared", recipients=["a", "b"])
        self.assertEqual(shared["kind"], "shared")
        self.assertEqual(svc.personal_finalizations_left, 1)

        # Only one personal finalization is available for the day.
        svc.issue("p-personal", recipients=["a"])
        self.assertEqual(svc.personal_finalizations_left, 0)
        with self.assertRaises(ExamError):
            svc.issue("p-personal", recipients=["b"])

    def test_related_exercise_from_other_group_judged_against_own_log(self):
        svc = ExamService()
        svc.add_trainee(Trainee("a", "甲", "A", advancement_eligible=True))
        svc.add_trainee(Trainee("b", "乙", "B", advancement_eligible=True))
        # Group A's issued log holds the original; B's does not.
        svc.add_collection(CollectionRecord(
            id="a-issued", trainee_id="a", group="A", exercise_id="ex-a",
            source="旧稿", fragment="灯市如昼，人声顶沸。", clue="clue-lamp",
            status="issued",
        ))
        light = Question(
            "q-light", "补全", "鼎沸", "clue-lamp", "m", "灯市如昼，人声鼎沸。"
        )
        svc.add_paper(PaperSpec("p-rel", "关联练习", "class", [light], class_id="A"))

        # Trainee B can receive the related paper: it does not touch B's own log.
        received = svc.issue_related_exercise(
            "p-rel", trainee_id="b", related_group="A"
        )
        self.assertEqual(received["receipt_id"], "rcp-0001")
        self.assertEqual(received["exposure_findings"], [])

        # But issuing it to A is refused: it exposes A's own issued record.
        with self.assertRaises(ExamError):
            svc.issue("p-rel", recipients=["a"], group="A")

        # receivable_papers reflects the same per-trainee view.
        b_view = svc.receivable_papers("b")
        a_view = svc.receivable_papers("a")
        self.assertIn("p-rel", b_view["receivable_paper_ids"])
        self.assertNotIn("p-rel", a_view["receivable_paper_ids"])
        self.assertTrue(a_view["blocked"])

    def test_fresh_trainee_can_actually_answer_clean_paper(self):
        svc = ExamService()
        svc.add_trainee(Trainee("new", "新同学", "B", advancement_eligible=True))
        q = Question("q1", "默写", "雨落进缝隙里。", "clue-rain", "m", "雨落进缝隙里。")
        svc.add_paper(PaperSpec("p-clean", "干净卷", "class", [q], class_id="B"))
        issued = svc.issue("p-clean", recipients=["new"], group="B")
        result = svc.submit(
            issued["receipt_id"], "new", {"q1": "雨落进缝隙里。"},
            deadline="2999-01-01T00:00:00+00:00",
        )
        self.assertTrue(result["submission"]["correct"])
        self.assertEqual(result["seating"]["status"], "seated")


class ProvenanceBackedMaterialTests(unittest.TestCase):
    def test_provenance_trace_feeds_materials(self):
        with tempfile.TemporaryDirectory() as tmp:
            gp = GitProvenance(Path(tmp) / "prov")
            original = "青灯亮起时，阿苓穿过灯市。灯市如昼，人声顶沸。她停在桥头。"
            gp.start_submission({"ch1.txt": original})
            gp.apply_revision("ch1.txt", [{"old": "顶沸", "new": "鼎沸"}])
            report = gp.trace(focus_word="鼎沸")
            # Retained originals become materials anchored to the public old draft;
            # changed origins become the new-landed blind-test candidates.
            for idx, frag in enumerate(report.retained_original_fragments):
                material = Material(
                    f"ret-{idx}", "旧稿", frag, "clue-ret",
                    origin_kind="retained_original",
                )
                self.assertEqual(material.origin_kind, "retained_original")
            changed_material = Material(
                "chg-0", "新落字", report.sites[0].new_fragments[0], "clue-new",
                origin_kind="changed_origin",
            )
            self.assertEqual(changed_material.origin_kind, "changed_origin")
            self.assertTrue(report.same_word_multiple_sites is False)  # single site here
            self.assertTrue(gp.retained_still_visible(report))


class EndToEndScenarioTests(unittest.TestCase):
    def test_two_classes_issue_answer_seat_and_reconcile(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_exam_scenario(Path(tmp))

            # Provenance evidence is real Git data.
            trace = result["trace"]
            self.assertTrue(trace["same_word_multiple_sites"])
            self.assertIn("青灯亮起时，阿苓穿过灯市。", trace["retained_original_fragments"])

            # Exposure proven from retained-original provenance.
            verdict = result["shared_clue_verdict"]
            self.assertEqual(verdict["shared_exposed_clues"], ["clue-lamp"])
            self.assertEqual(
                verdict["exposed_clues"]["clue-lamp"]["judged_from"],
                "retained_original_provenance",
            )

            # New paper containing two sources is refused to both classes
            # (each has a partially-overlapping issued collection).
            self.assertEqual(result["a_issue_status"], "refused")
            self.assertEqual(result["b_issue_status"], "refused")
            self.assertIn("q-lamp-changed", result["a_issue_reason"])
            self.assertIn("q-rain", result["b_issue_reason"])

            # Shared and personal papers are really issued, answered and seated.
            self.assertEqual(result["a_seating"]["status"], "seated")
            self.assertEqual(result["b_seating"]["status"], "seated")

            # Late issued record exposes without rewriting the issued version.
            issued_version = result["shared_to_b"]["version"]
            self.assertTrue(result["late_issued"]["exposure"])
            self.assertEqual(result["late_issued"]["issued_version"], issued_version)
            # Late pending to-do never exposes.
            self.assertFalse(result["late_pending"]["exposure"])
            # Receipt re-query retains the original version and both notes.
            requery = result["b_receipt_requery"]
            self.assertEqual(requery["issued_version"], issued_version)
            kinds = [n["kind"] for n in requery["reconciliation_notes"]]
            self.assertEqual(kinds, ["issued_record_exposes", "pending_only"])
            self.assertTrue(all(not n["applied_to_issued_version"] for n in requery["reconciliation_notes"]))
            self.assertEqual(result["a_receipt_requery"]["issued_version"], issued_version)

            # A fresh new trainee can genuinely answer an unexposed paper.
            self.assertTrue(result["fresh_answer"]["submission"]["correct"])
            self.assertEqual(result["fresh_answer"]["seating"]["status"], "seated")

            # Related exercise from the other group reaches fresh with no exposure,
            # and only his own log decides what he can receive.
            self.assertEqual(result["related_to_fresh"]["exposure_findings"], [])
            self.assertIn("p-new", result["fresh_receivable_after_related"]["receivable_paper_ids"])
            self.assertNotIn("p-new", result["receivable_a"]["receivable_paper_ids"])
            self.assertNotIn("p-shared", result["receivable_b"]["receivable_paper_ids"])


if __name__ == "__main__":
    unittest.main()
