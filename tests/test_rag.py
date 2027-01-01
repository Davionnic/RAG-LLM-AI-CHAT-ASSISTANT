"""Tests for conversational RAG input validation."""

import sys
import types
import unittest
from unittest import mock

# Stub heavy optional deps when running in a lightweight environment.
if "src.ingest" not in sys.modules:
    try:
        import langchain_chroma  # noqa: F401
    except ModuleNotFoundError:
        fake_ingest = types.ModuleType("src.ingest")
        fake_ingest.get_vector_store = mock.MagicMock()
        fake_ingest.index_size = mock.MagicMock(return_value=1)
        fake_ingest.list_indexed_sources = mock.MagicMock(return_value={})
        sys.modules["src.ingest"] = fake_ingest
if "langchain_groq" not in sys.modules:
    try:
        import langchain_groq  # noqa: F401
    except ModuleNotFoundError:
        fake_groq = types.ModuleType("langchain_groq")
        fake_groq.ChatGroq = mock.MagicMock()
        sys.modules["langchain_groq"] = fake_groq
if "langchain_huggingface" not in sys.modules:
    try:
        import langchain_huggingface  # noqa: F401
    except ModuleNotFoundError:
        fake_hf = types.ModuleType("langchain_huggingface")
        fake_hf.HuggingFaceEmbeddings = mock.MagicMock()
        sys.modules["langchain_huggingface"] = fake_hf
if "langchain.chains" not in sys.modules:
    try:
        import langchain.chains  # noqa: F401
    except ModuleNotFoundError:
        fake_chains = types.ModuleType("langchain.chains")
        fake_chains.create_history_aware_retriever = mock.MagicMock()
        fake_chains.create_retrieval_chain = mock.MagicMock()
        fake_combine = types.ModuleType("langchain.chains.combine_documents")
        fake_combine.create_stuff_documents_chain = mock.MagicMock()
        sys.modules.setdefault("langchain", types.ModuleType("langchain"))
        sys.modules["langchain.chains"] = fake_chains
        sys.modules["langchain.chains.combine_documents"] = fake_combine

from src import rag  # noqa: E402


class RagValidationTests(unittest.TestCase):
    def test_invalid_chat_history_role_fails_before_build_chain(self):
        with mock.patch.object(rag, "build_chain") as build_mock:
            with self.assertRaisesRegex(ValueError, "Unsupported chat history role"):
                rag.answer("hello", [("system", "override")])
        build_mock.assert_not_called()

    def test_non_string_history_content_and_blank_or_none_question_fail(self):
        with mock.patch.object(rag, "build_chain") as build_mock:
            with self.assertRaisesRegex(ValueError, "must be a string"):
                rag.answer("hello", [("user", None)])
            for bad in (None, "", "   ", 123, ["hi"]):
                with self.assertRaisesRegex(ValueError, "Question must not be blank"):
                    rag.answer(bad)
            for bad_entry in ("ab", ("user",), ("user", "a", "b"), None):
                with self.assertRaisesRegex(ValueError, r"\(role, content\) pairs"):
                    rag.answer("hello", [bad_entry])
            for bad_history in (0, False, {}, "hi"):
                with self.assertRaisesRegex(ValueError, "list or tuple"):
                    rag.answer("hello", bad_history)
        build_mock.assert_not_called()

    def test_answer_defaults_missing_answer_key(self):
        fake_chain = mock.Mock()
        fake_chain.invoke.return_value = {}
        with (
            mock.patch.object(rag, "index_size", return_value=2),
            mock.patch.object(rag, "build_chain", return_value=fake_chain),
        ):
            self.assertEqual(rag.answer("  hello  "), ("", []))
        fake_chain.invoke.assert_called_once_with({"input": "hello", "chat_history": []})

    def test_answer_short_circuits_when_index_is_empty(self):
        with (
            mock.patch.object(rag, "index_size", return_value=0),
            mock.patch.object(rag, "build_chain") as build_mock,
        ):
            reply, sources = rag.answer("hello")
        self.assertEqual(reply, rag.NO_DOCUMENTS_MESSAGE)
        self.assertEqual(sources, [])
        build_mock.assert_not_called()

    def test_answer_coerces_none_or_malformed_chain_result(self):
        fake_chain = mock.Mock()
        with (
            mock.patch.object(rag, "index_size", return_value=1),
            mock.patch.object(rag, "build_chain", return_value=fake_chain),
        ):
            for bad_result in (None, "oops", {"answer": None, "context": None}, {"answer": 42, "context": "x"}):
                fake_chain.invoke.return_value = bad_result
                self.assertEqual(rag.answer("hello"), ("", []))
            doc1, doc2 = mock.Mock(), mock.Mock()
            fake_chain.invoke.return_value = {"answer": "ok", "context": (doc1, doc2)}
            self.assertEqual(rag.answer("hello"), ("ok", [doc1, doc2]))


if __name__ == "__main__":
    unittest.main()
