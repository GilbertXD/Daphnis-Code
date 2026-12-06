import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from daphnis import History, Operations, TurnStatus
from daphnis.agent import TITLE_PROMPT
from daphnis.app import Application
from daphnis.prompt_groups import PromptInput
from daphnis.tool_state import PENDING, RUNNING, TOOL_STATE
from daphnis.turn_state import project_turn_messages


def write_call(call_id, **arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "write_file", "arguments": json.dumps(arguments)},
    }


def tool_results(messages):
    return [message for message in messages if message["role"] == "tool"]


class ToolPersistenceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.history = History(self.root / "sessions")
        self.calls = [write_call(name, path=f"{name}.txt", content=name) for name in "ab"]
        self.requests = []

    def application(self, *, interactive=False, restore=None, max_primary_requests=20):
        def model(request):
            messages = json.loads(request.content)["messages"]
            if messages[0]["content"] == TITLE_PROMPT:
                return httpx.Response(200, json={"choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "写入测试文件"},
                }]})
            self.requests.append(messages)
            if len(self.requests) == 1:
                message = {"role": "assistant", "tool_calls": self.calls}
                finish = "tool_calls"
            else:
                message = {"role": "assistant", "content": "done"}
                finish = "stop"
            return httpx.Response(200, json={
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            })

        app = Application(
            workspace=self.root, provider="mimo", model_id="mimo-v2.6-flash",
            connections={"mimo": {
                "base_url": "https://model.test", "transport": httpx.MockTransport(model),
            }},
            history=self.history, interactive=interactive, max_primary_requests=max_primary_requests,
        )
        ops = Operations(app, initial_session_id=restore)
        self.addAsyncCleanup(ops.close)
        return ops

    def saved(self, ops):
        return self.history.load(ops.initial_session_id).messages.snapshot()

    def approve_writes(self, ops):
        async def approve(event):
            ops.resolve_approval(event.data["request_id"], "allow_once", session_id=ops.initial_session_id)

        ops.subscribe("tool.approval_requested", approve)

    def question_call(self, questions=None):
        self.calls = [{
            "id": "question", "type": "function", "function": {"name": "ask_user", "arguments": json.dumps({
                "questions": questions if questions is not None else [
                    {"id": "scope", "type": "single_select", "question": "Which scope?", "options": ["A", "B"]},
                    {"id": "tests", "type": "multi_select", "question": "Which tests?", "options": ["C", "D"]},
                    {"id": "note", "type": "text", "question": "Any note?"},
                ],
            })},
        }]

    async def test_question_waits_after_persistence_and_checks_answer_identity(self):
        self.question_call()
        ops = self.application(interactive=True)
        sid = ops.initial_session_id
        ops.set_approval_mode("ask", session_id=sid)
        requests = asyncio.Queue()
        approvals = []
        ops.subscribe("tool.question_requested", requests.put_nowait)
        ops.subscribe("tool.approval_requested", approvals.append)
        pending = asyncio.create_task(ops.send("Ask me", stream=False, session_id=sid))
        event = await asyncio.wait_for(requests.get(), 3)
        question = ops.pending_question(sid)
        self.assertEqual(question.request_id, event.data["request_id"])
        self.assertEqual(tool_results(self.saved(ops))[-1][TOOL_STATE], RUNNING)
        other = await ops.new_session(session_id=sid)
        answers = {"scope": "Other scope", "tests": ["C", "D", "Other test"], "note": "不回答"}
        self.assertFalse(ops.answer_question(question.request_id, event.turn_id, answers, session_id=other.id))
        self.assertFalse(ops.answer_question(question.request_id, "wrong-turn", answers, session_id=sid))
        for invalid in ({}, {**answers, "scope": ["A"]}, {**answers, "tests": ["X", "Y"]}, {**answers, "note": " "},
                        {**answers, "note": "x" * 2001}, {**answers, "tests": ["C", "C"]}):
            with self.assertRaises(ValueError):
                ops.answer_question(question.request_id, event.turn_id, invalid, session_id=sid)
            self.assertIsNotNone(ops.pending_question(sid))
        self.assertTrue(ops.answer_question(question.request_id, event.turn_id, answers, session_id=sid))
        self.assertFalse(ops.answer_question(question.request_id, event.turn_id, answers, session_id=sid))
        self.assertEqual((await pending).status, TurnStatus.COMPLETED)
        saved = self.saved(ops)
        self.assertEqual([item["role"] for item in saved], ["user", "assistant", "tool", "assistant"])
        self.assertEqual(json.loads(saved[2]["content"]), {"ok": True, "answers": answers})
        self.assertEqual(approvals, [])

    async def test_question_cancel_clears_pending_request_and_uses_running_recovery(self):
        self.question_call()
        ops = self.application(interactive=True)
        sid = ops.initial_session_id
        requests = asyncio.Queue()
        ops.subscribe("tool.question_requested", requests.put_nowait)
        pending = asyncio.create_task(ops.send("Ask me", stream=False, session_id=sid))
        event = await asyncio.wait_for(requests.get(), 3)
        await ops.cancel(sid)
        with self.assertRaises(asyncio.CancelledError):
            await pending
        self.assertIsNone(ops.pending_question(sid))
        self.assertFalse(ops.answer_question(event.data["request_id"], event.turn_id, {}, session_id=sid))
        self.assertEqual(tool_results(self.saved(ops))[-1][TOOL_STATE], RUNNING)
        self.assertEqual(ops.recovery(sid).kind, "INTERRUPTED_TURN")

    async def test_question_without_recipient_and_invalid_questions_finish_as_tool_errors(self):
        self.question_call()
        ops = self.application(interactive=True)
        sid = ops.initial_session_id
        self.assertEqual((await ops.send("Ask me", stream=False, session_id=sid)).status, TurnStatus.COMPLETED)
        self.assertEqual(json.loads(tool_results(self.saved(ops))[-1]["content"])["error"]["code"], "question_unavailable")
        text = {"id": "same", "type": "text", "question": "Question"}
        for questions, code in (([], "arguments_schema_mismatch"), ([text, text], "invalid_questions"),
                                ([{**text, "type": "single_select"}], "invalid_questions")):
            self.requests.clear()
            self.question_call(questions)
            self.assertEqual((await ops.send("Ask again", stream=False, session_id=sid)).status, TurnStatus.COMPLETED)
            self.assertEqual(json.loads(tool_results(self.saved(ops))[-1]["content"])["error"]["code"], code)

    async def test_glob_and_grep_await_approval_and_commit_execution_before_searching(self):
        (self.root / "calc.py").write_text("value = 42\n")
        self.calls = [{
            "id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)},
        } for name, arguments in (("glob", {"pattern": "*.py"}), ("grep", {"pattern": r"value\s*=\s*42"}))]
        ops = self.application(interactive=True)
        sid = ops.initial_session_id
        ops.set_approval_mode("ask", session_id=sid)
        await ops.set_tools(["glob", "grep"], session_id=sid)
        approved = []
        executed = []

        async def approve(event):
            approved.append(event.data["name"])
            ops.resolve_approval(event.data["request_id"], "allow_once", session_id=sid)

        def executing(event):
            running = [item["tool_call_id"] for item in tool_results(self.saved(ops)) if item.get(TOOL_STATE) == RUNNING]
            executed.append((event.data["name"], running))

        ops.subscribe("tool.approval_requested", approve)
        ops.subscribe("tool.executing", executing)
        outcome = await asyncio.wait_for(ops.send("Find value", stream=False, session_id=sid), 3)
        self.assertEqual(outcome.status, TurnStatus.COMPLETED, outcome.error)
        self.assertEqual(approved, ["glob", "grep"])
        self.assertEqual(executed, [("glob", ["glob"]), ("grep", ["grep"])])
        paths, hits = [json.loads(item["content"]) for item in tool_results(self.saved(ops))]
        self.assertEqual(paths["matches"], ["calc.py"])
        self.assertEqual(hits["matches"][0]["line"], 1)

    async def test_complete_tool_results_can_continue_or_terminate(self):
        await self.check_complete_tool_recovery(grouped=False)

    async def test_prompt_group_can_continue_or_terminate(self):
        await self.check_complete_tool_recovery(grouped=True)

    async def check_complete_tool_recovery(self, *, grouped):
        for terminate in (False, True):
            with self.subTest(terminate=terminate):
                self.requests.clear()
                ops = self.application(interactive=terminate, max_primary_requests=1)
                if terminate:
                    self.approve_writes(ops)
                if grouped:
                    prompt = PromptInput("writes", "test", "writes", (
                        ("assistant", "Sample response"), ("user", "Write files"),
                    ))
                    pending = ops.run_mcp_prompt(prompt, stream=False, session_id=ops.initial_session_id)
                else:
                    pending = ops.send("write files", stream=False, session_id=ops.initial_session_id)
                paused = await asyncio.wait_for(pending, 3)
                self.assertEqual(paused.status, TurnStatus.PAUSED_LIMIT)
                original = tool_results(self.saved(ops))
                resumed = self.application(restore=ops.initial_session_id)
                self.assertEqual(resumed.recovery(resumed.initial_session_id).message_index, 0)
                key = resumed.recovery(resumed.initial_session_id).key
                if terminate:
                    result = await resumed.terminate_interrupted_turn(key, session_id=resumed.initial_session_id)
                    self.assertEqual(result.status, TurnStatus.TERMINATED)
                    self.assertEqual(len(self.requests), 1)
                    resumed.restore_session(ops.initial_session_id)
                    self.assertIsNone(resumed.recovery(resumed.initial_session_id))
                    self.assertEqual((await resumed.send("new task", stream=False, session_id=resumed.initial_session_id)).status, TurnStatus.COMPLETED)
                    projected = tool_results(self.requests[-1])
                    self.assertEqual(projected[:-1], original[:-1])
                    last = json.loads(projected[-1]["content"])
                    self.assertEqual(last.pop("_daphnis_runtime"), {"turn_terminated_by_user": True})
                    self.assertTrue(last["ok"])
                    self.assertEqual(last, json.loads(original[-1]["content"]))
                else:
                    result = await resumed.continue_interrupted_turn(key, stream=False, session_id=resumed.initial_session_id)
                    self.assertEqual(result.status, TurnStatus.COMPLETED)
                    self.assertEqual(self.requests[-1][-1]["role"], "tool")
                self.assertEqual(tool_results(self.saved(resumed)), original)
                self.assertIsNone(resumed.recovery(resumed.initial_session_id))

    async def test_group_and_each_transition_are_saved_before_notifications(self):
        self.calls.append(write_call("invalid", content="missing path"))
        ops = self.application(interactive=True)
        self.approve_writes(ops)
        observed = []

        def record(event):
            saved = self.saved(ops)
            observed.append((event.name, event.data, saved, ops.message_snapshot(ops.initial_session_id)))

        for name in ("tool.started", "tool.executing", "tool.finished"):
            ops.subscribe(name, record)
        result = await asyncio.wait_for(ops.send("write files", stream=False, session_id=ops.initial_session_id), 3)
        self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)
        self.assertEqual([
            (name, data["tool_call_id"], [msg.get(TOOL_STATE) for msg in tool_results(saved)])
            for name, data, saved, _ in observed
        ], [
            ("tool.started", "a", [PENDING, PENDING, PENDING]),
            ("tool.executing", "a", [RUNNING, PENDING, PENDING]),
            ("tool.finished", "a", [None, PENDING, PENDING]),
            ("tool.started", "b", [None, PENDING, PENDING]),
            ("tool.executing", "b", [None, RUNNING, PENDING]),
            ("tool.finished", "b", [None, None, PENDING]),
            ("tool.started", "invalid", [None, None, PENDING]),
            ("tool.finished", "invalid", [None, None, None]),
        ])
        for _, _, saved, published in observed:
            self.assertEqual(saved, published)
        self.assertEqual(observed[0][2][1]["tool_calls"], self.calls)
        self.assertEqual([data["status"] for name, data, _, _ in observed if name == "tool.finished"],
                         ["COMPLETED", "COMPLETED", "ERROR"])
        self.assertEqual(self.requests[1][1:], observed[-1][2])
        self.assertTrue(all(TOOL_STATE not in message for message in self.requests[1]))

    async def test_save_failures_stop_all_later_execution_and_notifications(self):
        replace_file = self.history._replace
        for boundary, saved_states, effect, expected_events in (
            (PENDING, [], False, []),
            (RUNNING, [PENDING, PENDING], False, ["tool.started"]),
            ("FINISHED", [RUNNING, PENDING], True, ["tool.started", "tool.executing"]),
        ):
            with self.subTest(boundary=boundary):
                self.requests.clear()
                ops = self.application(interactive=True)
                self.approve_writes(ops)
                observed = []
                for name in ("tool.started", "tool.executing", "tool.finished"):
                    ops.subscribe(name, lambda event, observed=observed: observed.append(event.name))

                def save(path, data, boundary=boundary):
                    results = tool_results(json.loads(data)["messages"])
                    if results and results[0].get(TOOL_STATE, "FINISHED") == boundary:
                        raise OSError("injected save failure")
                    replace_file(path, data)

                with patch.object(self.history, "_replace", side_effect=save):
                    result = await asyncio.wait_for(ops.send("write files", stream=False, session_id=ops.initial_session_id), 3)
                self.assertEqual(result.status, TurnStatus.FAILED)
                self.assertIn("injected save failure", result.error)
                self.assertEqual(result.external_side_effects_possible, effect)
                self.assertEqual(observed, expected_events)
                self.assertEqual(len(self.requests), 1)
                saved = self.saved(ops)
                self.assertEqual(ops.message_snapshot(ops.initial_session_id), saved)
                self.assertEqual([msg.get(TOOL_STATE) for msg in tool_results(saved)], saved_states)
                self.assertEqual((self.root / "a.txt").exists(), effect)
                self.assertFalse((self.root / "b.txt").exists())

        # The real write succeeded before its result save failed. Recovery must
        # preserve that uncertainty even though this test knows the file exists.
        resumed = self.application(interactive=True, restore=ops.initial_session_id)
        self.approve_writes(resumed)
        result = await asyncio.wait_for(resumed.continue_interrupted_turn(resumed.recovery(resumed.initial_session_id).key, stream=False, session_id=resumed.initial_session_id), 3)
        self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)
        first, second = tool_results(self.saved(resumed))
        self.assertEqual(json.loads(first["content"])["error"]["code"], "execution_result_unknown")
        self.assertEqual(json.loads(second["content"])["error"]["code"], "execution_skipped")
        self.assertFalse((self.root / "b.txt").exists())

    async def test_reload_requires_explicit_resume_and_rechecks_approval_and_targets(self):
        self.calls.extend(write_call(name, path=f"{name}.txt", content=name) for name in "cd")
        ops = self.application(interactive=True)
        self.approve_writes(ops)

        def interrupt(event):
            if event.data["tool_call_id"] == "a":
                asyncio.current_task().cancel()

        ops.subscribe("tool.started", interrupt)
        task = asyncio.create_task(ops.send("write files", stream=False, session_id=ops.initial_session_id))
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        await ops.close()
        interrupted = self.saved(ops)
        self.assertEqual([msg[TOOL_STATE] for msg in tool_results(interrupted)],
                         [PENDING, PENDING, PENDING, PENDING])
        self.assertFalse((self.root / "a.txt").exists())

        resumed = self.application(interactive=True, restore=ops.initial_session_id)
        resumed.restore_session(ops.initial_session_id)
        self.assertEqual(resumed.message_snapshot(resumed.initial_session_id), interrupted)
        self.assertEqual(len(self.requests), 1)
        with self.assertRaisesRegex(ValueError, "继续"):
            await resumed.compact(resumed.initial_session_id)
        blocked = await resumed.send("new task", stream=False, session_id=resumed.initial_session_id)
        self.assertEqual(blocked.status, TurnStatus.FAILED)
        self.assertIn("继续", blocked.error)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.saved(resumed), interrupted)

        approvals, executed = asyncio.Queue(), []
        resumed.subscribe("tool.approval_requested", approvals.put_nowait)
        resumed.subscribe("tool.executing", lambda event: executed.append(event.data["tool_call_id"]))
        old_key = resumed.recovery(resumed.initial_session_id).key
        task = asyncio.create_task(resumed.continue_interrupted_turn(old_key, stream=False, session_id=resumed.initial_session_id))
        try:
            for name, decision in (("a", "deny"), ("b", "deny"), ("c", "allow_once"), ("d", "allow_once")):
                event = await asyncio.wait_for(approvals.get(), 2)
                self.assertEqual(event.data["tool_call_id"], name)
                if name == "c":
                    (self.root / "c.txt").write_text("changed during approval")
                self.assertTrue(resumed.resolve_approval(event.data["request_id"], decision, session_id=resumed.initial_session_id))
            result = await asyncio.wait_for(task, 2)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(result.status, TurnStatus.COMPLETED, result.error)
        self.assertEqual(executed, ["d"])
        self.assertFalse((self.root / "a.txt").exists())
        self.assertFalse((self.root / "b.txt").exists())
        self.assertEqual((self.root / "c.txt").read_text(), "changed during approval")
        self.assertEqual((self.root / "d.txt").read_text(), "d")
        saved = self.saved(resumed)
        results = [json.loads(msg["content"]) for msg in tool_results(saved)]
        self.assertEqual(results[0]["error"]["code"], "permission_denied")
        self.assertEqual([value["error"]["code"] for value in results[1:3]],
                         ["permission_denied", "target_changed"])
        self.assertTrue(results[3]["ok"])
        self.assertEqual(self.requests[1][1:], project_turn_messages(saved[:-1]))
        resumed.restore_session(ops.initial_session_id)
        self.assertIsNone(resumed.recovery(resumed.initial_session_id))
        self.assertEqual((await resumed.continue_interrupted_turn(old_key, stream=False, session_id=resumed.initial_session_id)).status, TurnStatus.FAILED)
        self.assertEqual(executed, ["d"])
        self.assertEqual(tool_results(self.saved(resumed)), tool_results(saved))
