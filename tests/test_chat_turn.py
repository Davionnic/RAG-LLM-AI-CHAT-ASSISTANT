import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _load_handle_chat_turn():
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "handle_chat_turn"
    )
    mod = ast.Module(body=[func_node], type_ignores=[])
    namespace = {}
    exec(compile(mod, str(APP_PATH), "exec"), namespace)
    return namespace["handle_chat_turn"]


class ChatTurnTests(unittest.TestCase):
    def test_failed_turn_does_not_leave_orphaned_user_message(self):
        handle_chat_turn = _load_handle_chat_turn()
        messages = []
        seen_histories = []

        def failing_answer(q, h):
            seen_histories.append(list(h))
            raise RuntimeError("missing key")

        ok, msg, sources = handle_chat_turn(messages, "hello", failing_answer)
        self.assertFalse(ok)
        self.assertIn("missing key", msg)
        self.assertEqual(sources, [])
        self.assertEqual(messages, [])

        def ok_answer(q, h):
            seen_histories.append(list(h))
            return "hi back", [SimpleNamespace(page_content="ctx", metadata={"source": "a.txt"})]

        ok, msg, sources = handle_chat_turn(messages, "hello again", ok_answer)
        self.assertTrue(ok)
        self.assertEqual(msg, "hi back")
        self.assertEqual(len(messages), 2)
        self.assertEqual(seen_histories, [[], []])

        handle_chat_turn(messages, "follow up", ok_answer)
        self.assertEqual(
            seen_histories[-1],
            [("user", "hello again"), ("assistant", "hi back")],
        )

    def test_blank_question_is_skipped(self):
        handle_chat_turn = _load_handle_chat_turn()
        called = False

        def never_call(q, h):
            nonlocal called
            called = True
            return "", []

        self.assertIsNone(handle_chat_turn([], "   \n\t ", never_call))
        self.assertFalse(called)


if __name__ == "__main__":
    unittest.main()
