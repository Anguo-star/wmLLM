"""The blind prefix and the evidence reviewed for training have separate lifetimes."""

import copy
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from PIL import Image

from wmllm.dataset.chat_files import ChatFilesSource
from wmllm.dataset.cot.review import main


def rows(folder, name="review"):
    return list(map(json.loads, (folder / f"{name}.jsonl").read_text().splitlines()))


class NativeReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.n = 0
        for i in range(9):
            Image.new("RGB", (4, 4), (20 * i, 0, 0)).save(self.root / f"{i}.jpg")
        self.split = self.root / "split.json"
        self.split.write_text(json.dumps({"train": ["layout:L", "scene:X", "fineart:52"]}))

    def run_tool(self, *, train=True, variant=0, **data):
        self.n += 1
        dest = self.root / f"packet{self.n}"
        argv = ["--out", str(dest), "--variant", str(variant)]
        if train:
            argv.extend(["--splits", str(self.split)])
        for key, entries in data.items():
            p = self.root / f"{key}.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in entries))
            argv.extend(["--" + key, str(p)])
        with redirect_stdout(StringIO()):
            main(argv)
        return dest

    @staticmethod
    def real():
        arm = {"position_mm": [0, 1, 2], "carriage_mm": 10, "description": "SECRET"}
        return {
            "record_id": "FineART/ep00052/A01",
            "source": {"episode_id": 52, "dataset_id": "FineART"},
            "task": "Put the cube down",
            "state_before": {
                "frame": 0, "evidence": [{"frame": 0, "image": "0.jpg"}],
                "grippers": {"left": arm, "right": arm},
                "prior_memory": [], "object_states": {"SECRET": 1},
            },
            "action": {"start_frame": 0, "effectors": [], "description": "SECRET"},
            "result": {
                "confirmed_frame": 3, "action_end_frame": 2, "outcome": "SECRET",
                "evidence": [{"frame": 3, "image": "4.jpg"}],
            },
        }

    @staticmethod
    def sim(i):
        arm = {"position_mm": [0, 1, 2], "quaternion_xyzw": [0, 0, 0, 1], "carriage_mm": 10}
        state = {"objects": [{"name": "SECRET", "pos_cm": [12, 13, 14]}]}
        return {
            "scene_id": "X", "fork_group_id": "SECRET", "branch_id": f"SECRET{i}",
            "branch_type": "counterfactual", "task": "Push", "scenario_name": "s",
            "images_before": [f"{n}.jpg" for n in range(4)], "before_state": state,
            "arms_before": {"left": arm, "right": arm},
            "ee_delta_execution": {
                "position_unit": "cm", "executed_steps": 1, "task_success": False,
                "error": "SECRET", "images_after": [f"{n}.jpg" for n in range(4, 8)],
                "requested_action": {"progress": "SECRET", "steps": [
                    {"left": [f"move x +{i}"], "right": ["wait"]}]},
                "after_state": state,
            },
        }

    @staticmethod
    def online(i=1):
        def frame(step):
            actual = {side: [step, 0, 0, 0, 0, 0, 10] for side in ("left", "right")}
            return {"step": step, "images": {"front": f"{step}.jpg"},
                    "actual": actual, "grip": {"left": 10, "right": 10}}
        return {
            "layout_id": "L", "episode_id": "E", "task": "Lift", "turn": i, "model": "teacher",
            "expected_views": ["front"], "gripper_measurement": "total_opening", "opening_mm": 80,
            "execution": "serial", "mode": "autonomous", "before": frame(i-1), "after": frame(i),
            "model_input": {"step": i-1, "messages": [{"role": "user", "content": "Lift <image>"}],
                            "images": [f"{i-1}.jpg"]},
            "decision": {"action": '[{"left":[1,null,null,null,null,null,10]}]',
                         "observation": "ready", "expectation": "move"},
            "executed": True, "feedback": {"ticks": 1, "error": None, "diagnosis": "SECRET"},
        }

    @staticmethod
    def review(proposal):
        return {"proposal_id": proposal["proposal_id"], "reviewer": "independent",
                "verdict": "approved", "evidence": "test fixture"}

    def test_only_finished_batches_have_a_summary_and_never_overwrite(self):
        packet = self.run_tool(sim=[self.sim(1)])
        summary = packet / "summary.json"
        saved = summary.read_bytes()
        with self.assertRaisesRegex(ValueError, "output already exists"):
            main(["--out", str(packet)])
        self.assertEqual(saved, summary.read_bytes())
        with self.assertRaisesRegex(ValueError, "no source records"):
            self.run_tool()
        failed = self.root / f"packet{self.n}"
        self.assertFalse((failed / "summary.json").exists())
        self.assertFalse((failed / "sft_chat.jsonl").exists())

    def test_no_outcome_or_teacher_in_blind_inputs(self):
        source = {"real": [self.real()], "sim": [self.sim(1)], "online": [self.online()]}
        a = self.run_tool(**source)
        source["real"][0]["result"]["outcome"] = "changed"
        source["sim"][0]["ee_delta_execution"].update(executed_steps=0, task_success=True, error="changed")
        source["online"][0]["after"]["images"]["front"] = "8.jpg"
        source["online"][0]["decision"]["observation"] = "changed"
        b = self.run_tool(**source)
        for name in ("describe", "decide", "predict"):
            text = (a / f"{name}.jsonl").read_text()
            self.assertTrue(text)
            self.assertNotIn("SECRET", text)
            self.assertEqual(text, (b / f"{name}.jsonl").read_text())
        self.assertNotEqual(rows(a, "posthoc"), rows(b, "posthoc"))
        self.assertEqual(len(rows(a, "posthoc")), 3)
        self.assertEqual(rows(a, "sft_chat"), [])

    def test_real_evidence_keeps_measurements_and_requests_language(self):
        r = self.real()
        r["result"]["outcome"] = "failed"
        r["action"]["effectors"] = [{"id": "left", "parameters": {
            "observed_translation_delta_mm": [2, -1, 0], "target_translation_delta_mm": [99, 0, 0]}}]
        packet = self.run_tool(real=[r])
        item, = rows(packet, "evidence")
        self.assertEqual(item["input_id"], rows(packet, "posthoc")[0]["input_id"])
        self.assertEqual(item["row_sha256"], rows(packet)[0]["row_sha256"])
        self.assertEqual((item["status"], item["reasons"]), ("review", ["language_gap"]))
        self.assertEqual(item["facts"]["observed_delta_mm"], {"left": [2, -1, 0]})
        self.assertNotIn("SECRET", str(item))
        self.assertFalse(rows(packet)[0]["proposals"])
        self.assertFalse(rows(self.run_tool(real=[r], holdout=[{"episode": 52}]), "evidence"))

    def test_real_retrospective_is_only_a_source_annotation(self):
        r = self.real()
        r["transition_reasoning"] = "SECRET retrospective based on future frames"
        r["result"]["outcome"] = "succeeded"
        original = self.run_tool(real=[r])
        item, = rows(original, "evidence")
        self.assertEqual(item["status"], "covered")
        self.assertEqual(item["source_annotation"], {"has_retrospective": True, "outcome": "succeeded"})
        self.assertNotIn("succeeded", str(item["facts"]))
        self.assertNotIn("SECRET", str(item))
        self.assertFalse(rows(original)[0]["proposals"])
        for outcome in ("failed", "partial", "uncertain", None):
            if outcome:
                r["result"]["outcome"] = outcome
            else:
                del r["result"]["outcome"]
            packet = self.run_tool(real=[r])
            check, = rows(packet, "evidence")
            self.assertEqual(check["source_annotation"]["outcome"], outcome)
            self.assertEqual((check["status"], check["reasons"]), ("review", ["source_outcome_review"]))
            for task in ("describe", "posthoc"):
                self.assertEqual(rows(packet, task), rows(original, task))
        r["result"]["outcome"] = "succeeded"
        for text in (None, "  ", "N/A", {}, "<think>private text</think>"):
            r["transition_reasoning"] = text
            packet = self.run_tool(real=[r])
            check, = rows(packet, "evidence")
            self.assertEqual((check["status"], check["reasons"]), ("review", ["language_gap"]))
            for task in ("describe", "posthoc"):
                self.assertEqual(rows(packet, task), rows(original, task))

    def test_incomplete_views_and_readings_cannot_silently_cover_motion(self):
        for views in (None, ["front", "wrist"], ["front", None]):
            a, b = self.online(), self.online(2)
            a["expected_views"] = views
            item = rows(self.run_tool(online=[a, b]), "evidence")[0]
            self.assertEqual(item["reasons"], ["missing_views"])
        a = self.online()
        del a["after"]["images"]
        packet = self.run_tool(online=[a])
        self.assertFalse(rows(packet, "evidence"))
        self.assertFalse(rows(packet, "posthoc"))

    def test_sim_evidence_uses_executed_replay_and_keeps_source_identity(self):
        r = self.sim(1)
        r["before_state"] = {"objects": [{"name": "a", "pos_cm": [2, 3, 4]},
                                         {"name": "b", "pos_cm": [3, 0, 0]}], "relations": []}
        r["after_state"] = r["skill_after_state"] = {"objects": [], "relations": ["SECRET"]}
        r["ee_delta_execution"].update(error=None, after_state={
            "objects": [{"name": "b", "pos_cm": [3, 0, 0]}, {"name": "a", "pos_cm": [1, 3, 7]}],
            "relations": [["a", "inside", "b"]]})
        unexpected = dict(r, branch_type="nominal")
        packet = self.run_tool(sim=[r, unexpected, r])
        known, check = rows(packet, "evidence")
        self.assertEqual(known["facts"]["object_delta_cm"], {"a": [-1, 0, 3], "b": [0, 0, 0]})
        self.assertEqual(known["facts"]["relations_after"], [["a", "inside", "b"]])
        self.assertEqual((known["status"], check["status"]), ("covered", "review"))
        self.assertEqual(check["reasons"], ["unexpected_result"])
        self.assertNotIn("SECRET", str(known))
        self.assertNotEqual(known["row_sha256"], check["row_sha256"])
        self.assertEqual(known["input_id"], check["input_id"])
        self.assertEqual(len(rows(packet, "posthoc")), 1)
        summary = json.loads((packet / "summary.json").read_text())
        self.assertEqual(summary["evidence"], {"covered": 1, "review": 1})
        self.assertEqual(summary["reasons"], {"unexpected_result": 1})
        r["ee_delta_execution"].update(task_success=True, after_state=None)
        missing, = rows(self.run_tool(sim=[r]), "evidence")
        self.assertIn("unexpected_result", missing["reasons"])
        self.assertIn("unmatched_object_positions", missing["reasons"])
        self.assertNotIn("object_delta_cm", missing["facts"])
        r["ee_delta_execution"].update(error="ARM_ARM_COLLISION", task_success=False)
        self.assertIn("collision", rows(self.run_tool(sim=[r]), "evidence")[0]["reasons"])

    def test_online_coverage_needs_a_verified_next_observation(self):
        a, b = self.online(), self.online(2)
        a["result"] = {"label": "成功", "source": "模型复核"}
        b["decision"]["observation"] = "SECRET"
        p = self.run_tool(online=[a, b])
        first, last = rows(p, "evidence")
        self.assertEqual(first["status"], "covered")
        self.assertEqual(first["next_row_sha256"], last["row_sha256"])
        self.assertEqual(first["facts"]["delta_mm"]["left"], [1, 0, 0])
        self.assertNotIn("SECRET", str(first))
        self.assertNotIn("模型复核", str(first))
        self.assertEqual(last["reasons"], ["missing_next_observation"])
        for bad in (dict(b, episode_id="other"), dict(b, model_input=None), dict(b, before=a["before"])):
            packet = self.run_tool(online=[a, bad])
            orphan = rows(packet, "evidence")[0]
            self.assertNotIn("next_row_sha256", orphan)
            self.assertEqual(orphan["reasons"], ["missing_next_observation"])
            for task in ("decide", "posthoc"):
                self.assertEqual(rows(packet, task)[0], rows(p, task)[0])

    def test_zero_step_records_are_not_physical_failures(self):
        a = self.online()
        a.update(executed=False, after=a["before"], feedback={"ticks": 0, "error": "blocked"})
        for action, reason in (("check []", "preview"), ("[]", "rejected"), ("stop", "stop")):
            a["decision"]["action"] = action
            item, = rows(self.run_tool(online=[a]), "evidence")
            self.assertEqual((item["status"], item["reasons"]), ("nonmotion", [reason]))
        r = self.sim(1)
        r["ee_delta_execution"]["executed_steps"] = 0
        self.assertEqual(rows(self.run_tool(sim=[r]), "evidence")[0]["status"], "nonmotion")

    def test_executed_anomalies_are_review_signals_even_with_next_observation(self):
        a, b = self.online(), self.online(2)
        a["feedback"].update(ticks=3, error="interrupted", contacts={
            "arm_bin": [[1, 1]], "right_both_pads": [[1, 2]], "item_table": [[1, 3]]})
        a["decision"]["action"] = 'ptp [{"left":[10,null,null,null,null,null,null]}]'
        a["after"]["step"] = b["before"]["step"] = b["model_input"]["step"] = 3
        b["after"]["step"] = 4
        packet = self.run_tool(online=[a, b])
        first, last = rows(packet, "evidence")
        self.assertEqual(first["status"], "review")
        self.assertEqual(first["next_row_sha256"], last["row_sha256"])
        self.assertCountEqual(first["reasons"], ["execution_error", "arm_contact", "contact_ended", "target_mismatch"])
        self.assertEqual(first["facts"]["first_contact_step"]["right_both_pads"], 1)
        self.assertEqual(first["facts"]["last_contact_step"]["right_both_pads"], 2)
        self.assertFalse(rows(packet, "sft_posthoc"))
        self.assertFalse(rows(packet, "sft_chat"))

    def test_isolate_fast_holdout_and_transitive_twins(self):
        online = self.online()
        twin = dict(self.online(), episode_id="other", source_episode_index=52)
        p = self.run_tool(real=[self.real()], online=[online, twin], holdout=[{"episode": 52}])
        self.assertFalse(rows(p))
        self.assertFalse(rows(p, "decide"))
        self.assertFalse(list((p / "images").iterdir()))
        x = self.sim(1)
        y = dict(self.sim(2), scene_id="other", fork_group_id="other")
        val = {"init_kwargs": {"scenario_name": "s", "state_0": x["before_state"]}}
        self.assertFalse(rows(self.run_tool(sim=[x, y], holdout=[val])))
        twin = dict(online, source_scene_id="X")
        self.assertFalse(rows(self.run_tool(sim=[x, y], online=[twin], holdout=[val])))
        self.assertFalse(rows(self.run_tool(online=[twin], holdout=[dict(val, metadata={"scene_id": "X"})])))
        self.assertFalse(rows(self.run_tool(sim=[x], holdout=[twin])))
        replay = dict(online, env_name="fineart_replay")
        self.assertFalse(rows(self.run_tool(online=[replay]))[0]["proposals"])

    def test_only_reviewed_current_response_and_invalidated_approval(self):
        x = self.online()
        p = self.run_tool(online=[x, x])
        self.assertEqual(len(rows(p)), 1)
        proposal, = rows(p)[0]["proposals"]
        review = self.review(proposal)
        with self.assertRaisesRegex(ValueError, "self-review"):
            self.run_tool(online=[x], reviews=[dict(review, reviewer="Teacher")])
        other = self.run_tool(online=[x], train=False)
        with self.assertRaisesRegex(ValueError, "outside training"):
            self.run_tool(online=[x], train=False, reviews=[self.review(rows(other)[0]["proposals"][0])])
        ok = self.run_tool(online=[x], reviews=[review])
        source = ChatFilesSource(ok / "sft_chat.jsonl")
        source.validate()
        shards = [(str(source.path), source.path.stat().st_size)]
        (_, chat), = source.seekable_reader(shards)(shards, 0, None)
        self.assertEqual([m["role"] for m in chat["messages"]], ["user", "assistant"])
        self.assertTrue(Path(chat["images"][0]["path"]).is_file())
        self.assertEqual(chat["messages"][0], x["model_input"]["messages"][0])
        self.assertNotIn("SECRET", str(chat))
        x["after"]["images"]["front"] = "8.jpg"
        with self.assertRaisesRegex(ValueError, "stale"):
            self.run_tool(online=[x], reviews=[review])

    def test_assistance_is_sticky_and_missing_evidence_is_not_a_positive(self):
        for mode in ("hinted", "takeover", "reference"):
            p = self.run_tool(online=[dict(self.online(), mode=mode), self.online(2)])
            self.assertEqual([r["mode"] for r in rows(p)], [mode, mode])
            self.assertFalse(any(r["proposals"] for r in rows(p)))
        base = self.online()
        for patch in (
            {"execution": "duplex"}, {"model_input": None},
            {"expected_views": ["other"]}, {"gripper_measurement": "unknown"},
            {"before": dict(base["before"], actual=None)},
            {"model_input": dict(base["model_input"], step=1)},
            {"model_input": dict(base["model_input"], images=["1.jpg"])},
            {"decision": dict(base["decision"], observation="<think>private</think>")},
        ):
            result, = rows(self.run_tool(online=[dict(base, **patch)]))
            self.assertFalse(result["proposals"])
            self.assertTrue(result["diagnostic"])

    def test_rejected_command_kept_for_feedback_only(self):
        a, b = self.online(), self.online(2)
        a.update(executed=False, after=copy.deepcopy(a["before"]), feedback={"ticks": 0, "error": "blocked"})
        b.update(before=a["after"], feedback={"ticks": 2, "error": None}, model_input=None)
        out = self.run_tool(online=[a, b])
        self.assertFalse(rows(out)[0]["proposals"])
        self.assertTrue(rows(out)[1]["after_rejection"])
        self.assertIn("blocked", str(rows(out, "decide")[1]))

    def test_student_recovery_requires_continuation_and_verified_outcome(self):
        success = {"source": "仿真检查", "label": "成功"}
        a, b = [dict(self.online(i), model="local:Qwen4", actor="student", result=success) for i in (1, 2)]
        a["feedback"]["error"] = "interrupted"
        for patch, category in [
            ({}, "autonomous_recovery"),
            ({"result": dict(success, label="失败")}, "failed"),
            ({"result": dict(success, source="模型复核")}, "unverified"),
            ({"model_input": None}, "unverified"),
            ({"guidance": ["向左"]}, "hinted"),
            ({"model": "codex:teacher", "actor": "teacher", "handoff_after": 1}, "takeover"),
            ({"before": self.online()["before"]}, "unverified"),
        ]:
            packet = self.run_tool(online=[a, dict(b, **patch)])
            report, = rows(packet, "episodes")
            self.assertEqual(report["category"], category)
            self.assertFalse(any(r["proposals"] for r in rows(packet)))
            self.assertFalse(rows(packet, "sft_chat"))
            if category == "takeover":
                self.assertEqual(report["handoffs"], [2])
                self.assertEqual(rows(packet)[1]["handoff"], "scheduled")
                self.assertEqual([r["actor"] for r in rows(packet)], ["student", "teacher"])
                self.assertEqual(len(rows(packet, "posthoc")), 2)
        # A rejection changes no physical state. A failed dry run never issues a command.
        a.update(executed=False, after=a["before"], feedback={"ticks": 0, "error": "blocked"})
        b = dict(self.online(), model="local:Qwen4", actor="student", result=success, turn=2)
        report, = rows(self.run_tool(online=[a, b]), "episodes")
        self.assertEqual(report["category"], "success_after_rejection")
        a["decision"]["action"] = "check " + a["decision"]["action"]
        report, = rows(self.run_tool(online=[a, b]), "episodes")
        self.assertEqual(report["category"], "no_verified_recovery")

    def test_failed_actions_and_related_controls_never_enter_demonstrations(self):
        a = self.online()
        failure = {"source": "仿真检查", "label": "失败"}
        failed = self.run_tool(online=[dict(a, result=failure)])
        self.assertFalse(rows(failed)[0]["proposals"])
        failed_later = self.run_tool(online=[a, dict(self.online(2), result=failure)])
        self.assertFalse(any(r["proposals"] for r in rows(failed_later)))
        self.assertTrue(rows(failed, "posthoc"))
        self.assertNotIn("仿真检查", str(rows(failed, "decide")))
        self.assertIsNone(rows(self.run_tool(online=[a]), "episodes")[0]["simulator_success"])
        for mode in ("reset_retry", "counterfactual"):
            branch = dict(a, mode=mode, parent_episode_id="E", episode_id="new", layout_id="other")
            packet = self.run_tool(online=[branch])
            self.assertEqual(rows(packet, "episodes")[0]["category"], mode)
            self.assertFalse(rows(packet)[0]["proposals"])
            self.assertFalse(rows(self.run_tool(online=[branch], holdout=[a])))
            self.assertFalse(rows(self.run_tool(online=[a], holdout=[branch])))

    def test_ordered_frames_and_terminal_evidence_are_separate(self):
        a, b = self.online(), self.online(2)
        b["model_input"]["messages"][0]["content"] = "Earlier <image> now <image>"
        b["model_input"]["images"] = ["1.jpg", "0.jpg"]
        packet = self.run_tool(online=[a, b])
        self.assertFalse(rows(packet)[1]["proposals"])
        self.assertIn("order", rows(packet)[1]["diagnostic"])
        a["terminal"] = self.online(4)["after"]
        packet = self.run_tool(online=[a])
        terminal, = rows(packet)[0]["terminal_images"]
        for task in ("decide", "posthoc"):
            self.assertNotIn(terminal, rows(packet, task)[0]["images"])

    def test_teacher_correction_requires_evidence_and_does_not_imply_recovery(self):
        policy = {"handoff_on_error": True, "scheduled_teacher": "codex:teacher"}
        student = dict(self.online(), actor="student", model="local:Qwen4", **policy)
        teacher = dict(self.online(2), actor="teacher", model="codex:teacher", **policy)
        student["feedback"]["error"] = "interrupted"
        for outcome in (None, True, False):
            if outcome is not None:
                teacher["result"] = {"source": "仿真检查", "label": "成功" if outcome else "失败"}
            packet = self.run_tool(online=[student, teacher])
            report, = rows(packet, "episodes")
            self.assertEqual(report["category"], "takeover")
            self.assertEqual(report["handoffs"], [2])
            self.assertEqual(report["handoff_reasons"], ["execution_error"])
            self.assertIs(report["simulator_success"], outcome)
            self.assertFalse(rows(packet, "sft_chat"))
        student["feedback"].update(error=None, warning="contact")
        packet = self.run_tool(online=[student, teacher])
        self.assertIn("missing evidence", rows(packet)[1]["diagnostic"])
        self.assertFalse(rows(packet, "episodes")[0]["handoffs"])

    def test_scheduled_teacher_can_be_unused_and_preview_is_not_motion(self):
        a = dict(self.online(), actor="student", handoff_after=3, scheduled_teacher="codex:gpt")
        a.update(executed=False, after=a["before"], feedback={"ticks": 0, "error": "range", "preview": "dry"})
        out = self.run_tool(online=[a])
        report, = rows(out, "episodes")
        self.assertEqual(report["handoff_after"], 3)
        self.assertEqual(report["handoffs"], [])
        self.assertEqual(report["mode"], "autonomous")
        self.assertEqual(report["rejections"], [])
        self.assertFalse(rows(out)[0]["proposals"])
        a.update(executed=True, after=self.online()["after"])
        a["feedback"]["ticks"] = 1
        self.assertIn("nonmotion", rows(self.run_tool(online=[a]))[0]["diagnostic"])

    def test_assisted_prompts_do_not_turn_into_blind_questions(self):
        for patch, cue, mode in (
            ({"calibrated": True}, "标定", "reference"),
            ({}, "上次尝试（已复位，仅供参考）", "reset_retry"),
            ({}, "用户补充提示", "hinted"),
        ):
            a = dict(self.online(), **patch)
            a["model_input"]["messages"][0]["content"] = cue + " SECRET <image>"
            out = self.run_tool(online=[a])
            self.assertEqual(rows(out)[0]["mode"], mode)
            self.assertNotIn("SECRET", str(rows(out, "decide")))
            self.assertFalse(rows(out)[0]["proposals"])

    def test_parent_id_is_not_proof_of_an_identical_state(self):
        a = self.online()
        b = dict(self.online(), episode_id="B", mode="counterfactual", parent_episode_id="E")
        report, = rows(self.run_tool(online=[b]), "episodes")
        self.assertIsNone(report["same_observed_start"])
        for path, expected in (("0.jpg", True), ("8.jpg", False)):
            b["before"]["images"]["front"] = path
            b["model_input"]["images"] = [path]
            report = rows(self.run_tool(online=[a, b]), "episodes")[1]
            self.assertIs(report["same_observed_start"], expected)
            self.assertFalse(report["same_state_verified"])

    def test_multiview_real_evidence_can_teach_description_only(self):
        r = self.real()
        r["state_before"]["evidence"].append({"frame": 0, "image": "1.jpg"})
        packet = self.run_tool(real=[r])
        question, = rows(packet, "describe")
        self.assertEqual(len(question["images"]), 2)
        self.assertFalse(rows(packet, "decide"))
        answer = {"input_id": question["input_id"], "author": "reader", "answer": "test description"}
        labeled = self.run_tool(real=[r], answers=[answer])
        proposal, = rows(labeled)[0]["proposals"]
        self.assertEqual(proposal["kind"], "describe")
        # File line numbers may move without invalidating the content being reviewed.
        unrelated = copy.deepcopy(r)
        unrelated["source"]["episode_id"] = 12
        reviewed = self.run_tool(real=[unrelated, r], answers=[answer], reviews=[self.review(proposal)])
        sample, = rows(reviewed, "sft_chat")
        self.assertNotIn("SECRET", str(sample))
        r["state_before"]["evidence"][1]["frame"] = 2
        self.assertFalse(rows(self.run_tool(real=[r]), "describe"))

    def test_previous_image_retained_across_check(self):
        a, b, c = [self.online(i) for i in (1, 2, 3)]
        b.update(after=b["before"], executed=False, feedback={"ticks": 0, "error": None})
        b["decision"]["action"] = "check " + b["decision"]["action"]
        c.update(before=b["after"], feedback={"ticks": 2, "error": None})
        c["model_input"].update(step=1, images=["0.jpg", "1.jpg"])
        c["model_input"]["messages"][0]["content"] = "Earlier <image> now <image>"
        out = self.run_tool(online=[a, b, c])
        self.assertEqual([bool(r["proposals"]) for r in rows(out)], [True, False, True])

    def test_counterfactuals_are_prediction_only_and_rotate_by_parent(self):
        sim = [self.sim(1), self.sim(2)]
        p = self.run_tool(sim=sim)
        self.assertEqual(len(rows(p, "decide")), 1)
        self.assertEqual(len(rows(p, "predict")), 2)
        self.assertFalse(any(r["proposals"] for r in rows(p)))
        answers = [{"input_id": r["input_id"], "answer": "prediction", "author": "writer"}
                   for r in rows(p, "predict")]
        q = self.run_tool(sim=sim, answers=answers)
        reviews = [self.review(r["proposals"][0]) for r in rows(q)]
        accepted = [rows(self.run_tool(sim=sim, answers=answers, reviews=reviews, variant=n), "sft_chat")
                    for n in (0, 1)]
        self.assertEqual([len(item) for item in accepted], [1, 1])
        self.assertNotEqual(*accepted)
        self.assertNotIn("SECRET", str(accepted))
        with self.assertRaisesRegex(ValueError, "unsupported"):
            self.run_tool(sim=sim, answers=[dict(answers[0], input_id=rows(p, "posthoc")[0]["input_id"])])

    def test_posthoc_never_enters_forward_training(self):
        sim = [self.sim(1)]
        p = self.run_tool(sim=sim)
        q, = rows(p, "posthoc")
        self.assertNotIn("measured_positions_cm", str(q))
        annotation = [{"input_id": q["input_id"], "author": "writer", "answer": "after action"}]
        staged = self.run_tool(sim=sim, posthoc=annotation)
        self.assertEqual(rows(staged, "sft_posthoc"), [])
        proposal, = rows(staged)[0]["proposals"]
        accepted = self.run_tool(sim=sim, posthoc=annotation, reviews=[self.review(proposal)])
        self.assertEqual(rows(accepted, "sft_chat"), [])
        example, = rows(accepted, "sft_posthoc")
        self.assertEqual(example["images"], q["images"])
        self.assertEqual(example["messages"][-1]["content"], "after action")

    def test_distinct_teachers_share_one_parent_weight(self):
        a, b = self.online(), dict(self.online(), model="teacher2", episode_id="other")
        b["decision"]["expectation"] = "raise"
        packet = self.run_tool(online=[a, b])
        reviews = [self.review(r["proposals"][0]) for r in rows(packet)]
        variants = [rows(self.run_tool(online=[a, b], reviews=reviews, variant=i), "sft_chat")
                    for i in (0, 1)]
        self.assertEqual([len(v) for v in variants], [1, 1])
        self.assertNotEqual(*variants)
        sim = [self.sim(1)]
        q, = rows(self.run_tool(sim=sim), "predict")
        answers = [{"input_id": q["input_id"], "author": author, "answer": "same"}
                   for author in ("a", "b")]
        record, = rows(self.run_tool(sim=sim, answers=answers))
        self.assertEqual(len(record["proposals"]), 2)
        self.assertNotEqual(*(r["proposal_id"] for r in record["proposals"]))
        sim.append(self.sim(2))
        sim[1]["images_before"][0] = "8.jpg"
        with self.assertRaisesRegex(ValueError, "sibling branches"):
            self.run_tool(sim=sim)


if __name__ == "__main__":
    unittest.main()
