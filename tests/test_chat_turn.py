import ast
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _load_func(name, namespace=None):
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    mod = ast.Module(body=[func_node], type_ignores=[])
    ns = dict(namespace or {})
    exec(compile(mod, str(APP_PATH), "exec"), ns)
    return ns[name]


def _load_handle_chat_turn():
    return _load_func("handle_chat_turn")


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

    def test_save_and_ingest_validates_all_names_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            ingested = []
            save_and_ingest = _load_func(
                "save_and_ingest",
                {
                    "Path": Path,
                    "shutil": shutil,
                    "tempfile": tempfile,
                    "SUPPORTED_EXTENSIONS": {".pdf", ".txt", ".md", ".docx"},
                    "config": SimpleNamespace(DATA_DIR=data_dir),
                    "ingest_paths": lambda paths: ingested.extend(p.name for p in paths) or len(paths),
                },
            )
            good = SimpleNamespace(name="ok.txt", getbuffer=lambda: b"hello")
            bad_blank = SimpleNamespace(name="   ", getbuffer=lambda: b"bad")
            bad_none = SimpleNamespace(name=None, getbuffer=lambda: b"bad")
            bad_dot = SimpleNamespace(name="..", getbuffer=lambda: b"bad")
            bad_ext = SimpleNamespace(name="sheet.csv", getbuffer=lambda: b"a,b")
            dup_a = SimpleNamespace(name="a/notes.txt", getbuffer=lambda: b"one")
            dup_b = SimpleNamespace(name="b/notes.txt", getbuffer=lambda: b"two")

            with self.assertRaises(ValueError):
                save_and_ingest([good, bad_dot])
            with self.assertRaises(ValueError):
                save_and_ingest([good, bad_ext])
            with self.assertRaises(ValueError):
                save_and_ingest([dup_a, dup_b])
            self.assertFalse(data_dir.exists())

            with self.assertRaises(ValueError):
                save_and_ingest([bad_blank])
            with self.assertRaises(ValueError):
                save_and_ingest([bad_none])
            for weird in (123, "notes.txt/.", "dir/notes.txt/", "bad\x00.txt"):
                with self.assertRaises(ValueError):
                    save_and_ingest([good, SimpleNamespace(name=weird, getbuffer=lambda: b"bad")])
            self.assertEqual(save_and_ingest(None), 0)
            self.assertEqual(save_and_ingest([]), 0)
            self.assertFalse(data_dir.exists())
            self.assertEqual(ingested, [])

            zero_ingest = _load_func(
                "save_and_ingest",
                {
                    "Path": Path,
                    "shutil": shutil,
                    "tempfile": tempfile,
                    "SUPPORTED_EXTENSIONS": {".pdf", ".txt", ".md", ".docx"},
                    "config": SimpleNamespace(DATA_DIR=data_dir),
                    "ingest_paths": lambda _paths: 0,
                },
            )
            self.assertEqual(
                zero_ingest([SimpleNamespace(name="empty.txt", getbuffer=lambda: b"   ")]),
                0,
            )
            self.assertFalse(data_dir.exists())

            data_dir.mkdir(parents=True, exist_ok=True)
            stale_file = data_dir / "notes.txt"
            stale_file.write_bytes(b"old")
            self.assertEqual(
                zero_ingest([SimpleNamespace(name="notes.txt", getbuffer=lambda: b"   ")]),
                0,
            )
            self.assertFalse(stale_file.exists())

            padded = SimpleNamespace(name="  notes.txt  ", getbuffer=lambda: b"hi")
            self.assertEqual(save_and_ingest([padded]), 1)
            self.assertEqual(ingested[0], "notes.txt")
            self.assertEqual((data_dir / "notes.txt").read_bytes(), b"hi")

            def fail_ingest(_paths):
                raise RuntimeError("corrupt file")

            failing = _load_func(
                "save_and_ingest",
                {
                    "Path": Path,
                    "shutil": shutil,
                    "tempfile": tempfile,
                    "SUPPORTED_EXTENSIONS": {".pdf", ".txt", ".md", ".docx"},
                    "config": SimpleNamespace(DATA_DIR=data_dir),
                    "ingest_paths": fail_ingest,
                },
            )
            with self.assertRaisesRegex(RuntimeError, "corrupt file"):
                failing([SimpleNamespace(name="notes.txt", getbuffer=lambda: b"broken")])
            self.assertEqual((data_dir / "notes.txt").read_bytes(), b"hi")

    def test_handle_chat_turn_handles_missing_metadata_and_none_content(self):
        handle_chat_turn = _load_handle_chat_turn()
        messages = []
        docs = [
            SimpleNamespace(page_content=None, metadata=None),
            SimpleNamespace(page_content="ok snippet", metadata={"source": "  "}),
        ]
        ok, reply, sources = handle_chat_turn(messages, "q", lambda q, h: ("ans", docs))
        self.assertTrue(ok)
        self.assertEqual(reply, "ans")
        self.assertEqual(
            sources,
            [
                {"source": "unknown", "snippet": ""},
                {"source": "unknown", "snippet": "ok snippet"},
            ],
        )
        self.assertIsNone(handle_chat_turn(messages, None, lambda q, h: ("x", [])))
        self.assertIsNone(handle_chat_turn(messages, 123, lambda q, h: ("x", [])))
        self.assertIsNone(handle_chat_turn(messages, ["hi"], lambda q, h: ("x", [])))

    def test_source_dedup_keeps_distinct_chunks_with_shared_prefix(self):
        handle_chat_turn = _load_handle_chat_turn()
        prefix = "Company Policy Header — Confidential Internal Document. " * 2
        docs = [
            SimpleNamespace(page_content=prefix + "Section A details.", metadata={"source": "policy.pdf"}),
            SimpleNamespace(page_content=prefix + "Section B details.", metadata={"source": "policy.pdf"}),
            SimpleNamespace(page_content=prefix + "Section A details.", metadata={"source": "policy.pdf"}),
        ]
        messages = []
        ok, _, sources = handle_chat_turn(messages, "q", lambda q, h: ("ans", docs))
        self.assertTrue(ok)
        self.assertEqual(len(sources), 2)
        self.assertIn("Section A", sources[0]["snippet"])
        self.assertIn("Section B", sources[1]["snippet"])

    def test_app_guards_none_outcome_before_subscripting(self):
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertIn("if outcome is None:\n        st.stop()", src)

    def test_non_string_reply_does_not_poison_history(self):
        handle_chat_turn = _load_handle_chat_turn()
        messages = []
        for bad_reply in (None, 123, ["hi"], "", "   "):
            ok, msg, sources = handle_chat_turn(
                messages, "hello", lambda q, h, r=bad_reply: (r, [])
            )
            self.assertFalse(ok)
            self.assertIn("invalid response", msg)
            self.assertEqual(sources, [])
            self.assertEqual(messages, [])

    def test_handle_chat_turn_handles_malformed_source_docs_and_metadata(self):
        handle_chat_turn = _load_handle_chat_turn()
        for bad_docs in ("not-a-list", 42, None):
            messages = []
            ok, reply, sources = handle_chat_turn(
                messages, "q", lambda q, h, d=bad_docs: ("ans", d)
            )
            self.assertTrue(ok)
            self.assertEqual(reply, "ans")
            self.assertEqual(sources, [])

        messages = []
        weird_docs = [SimpleNamespace(page_content="snippet", metadata=["bad"])]
        ok, _, sources = handle_chat_turn(messages, "q", lambda q, h: ("ans", weird_docs))
        self.assertTrue(ok)
        self.assertEqual(sources, [{"source": "unknown", "snippet": "snippet"}])


if __name__ == "__main__":
    unittest.main()
