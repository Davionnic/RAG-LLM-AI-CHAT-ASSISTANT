"""Offline tests for document ingestion.

Embeddings use a small deterministic fake, so these tests need no model
download, no network, and no Groq API key. The Chroma index is a temporary
directory.
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from langchain_core.embeddings import Embeddings

from src import config
from src import ingest


class FakeEmbeddings(Embeddings):
    def _vec(self, text: str) -> list[float]:
        return [float(len(text) % 7), float(text.count("a")), 1.0]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class IngestTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        patcher = mock.patch.object(config, "CHROMA_DIR", self.tmp / "chroma_db")
        patcher.start()
        self.addCleanup(patcher.stop)
        embed_patcher = mock.patch.object(ingest, "get_embeddings", FakeEmbeddings)
        embed_patcher.start()
        self.addCleanup(embed_patcher.stop)
        self.addCleanup(self._tmp.cleanup)
        # Chroma keeps persistent database handles open across client instances.
        # Release every client before deleting the temporary database on Windows.
        import chromadb

        clients = []
        persistent_client = chromadb.PersistentClient

        def tracked_client(*args, **kwargs):
            client = persistent_client(*args, **kwargs)
            clients.append(client)
            return client

        client_patcher = mock.patch.object(chromadb, "PersistentClient", tracked_client)
        client_patcher.start()
        self.addCleanup(client_patcher.stop)

        def close_clients():
            for client in reversed(clients):
                if hasattr(client, "close"):
                    client.close()
                else:
                    # Older supported Chroma versions lack a public close method.
                    client._system.stop()
            clients.clear()

        self.addCleanup(close_clients)

    def write(self, name: str, text: str) -> Path:
        path = self.tmp / name
        path.write_text(text, encoding="utf-8")
        return path

    def stored(self):
        data = ingest.get_vector_store().get()
        return sorted(zip(data["documents"], (m["source"] for m in data["metadatas"])))


class ReingestTests(IngestTestCase):
    def test_reingesting_the_same_file_does_not_duplicate_chunks(self):
        path = self.write("notes.txt", "Photosynthesis converts light into energy.")
        first = ingest.ingest_paths([path])
        second = ingest.ingest_paths([path])
        self.assertEqual(first, 1)
        self.assertEqual(second, 1)
        self.assertEqual(ingest.index_size(), 1)

    def test_reingesting_an_edited_file_replaces_its_old_chunks(self):
        path = self.write("notes.txt", "The old version of the notes.")
        ingest.ingest_paths([path])
        path.write_text("The new version of the notes.", encoding="utf-8")
        ingest.ingest_paths([path])
        self.assertEqual(
            self.stored(), [("The new version of the notes.", "notes.txt")]
        )

    def test_failed_reingest_keeps_existing_chunks(self):
        from langchain_chroma import Chroma

        path = self.write("notes.txt", "Original chunk that must survive.")
        ingest.ingest_paths([path])
        path.write_text("Replacement chunk that fails.", encoding="utf-8")
        with mock.patch.object(Chroma, "add_documents", side_effect=RuntimeError("write error")):
            with self.assertRaisesRegex(RuntimeError, "write error"):
                ingest.ingest_paths([path])
        self.assertEqual(
            self.stored(), [("Original chunk that must survive.", "notes.txt")]
        )

    def test_reingesting_one_file_keeps_other_files(self):
        a = self.write("a.txt", "Content of file A.")
        b = self.write("b.txt", "Content of file B.")
        ingest.ingest_paths([a, b])
        ingest.ingest_paths([a])
        self.assertEqual(
            self.stored(),
            [("Content of file A.", "a.txt"), ("Content of file B.", "b.txt")],
        )

    def test_same_file_listed_twice_is_stored_once(self):
        path = self.write("notes.txt", "Listed twice on the command line.")
        self.assertEqual(ingest.ingest_paths([path, path]), 1)
        self.assertEqual(ingest.index_size(), 1)

    def test_long_document_is_split_and_reingest_keeps_chunk_count(self):
        text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(12))
        path = self.write("long.md", text)
        count = ingest.ingest_paths([path])
        self.assertGreater(count, 1)
        ingest.ingest_paths([path])
        self.assertEqual(ingest.index_size(), count)

    def test_unsupported_files_are_skipped(self):
        path = self.write("data.csv", "a,b,c")
        self.assertEqual(ingest.ingest_paths([path]), 0)
        self.assertEqual(ingest.index_size(), 0)

    def test_index_size_does_not_load_embeddings(self):
        with mock.patch.object(
            ingest, "get_embeddings", side_effect=AssertionError("must not load embeddings")
        ):
            self.assertEqual(ingest.index_size(), 0)

    def test_index_size_closes_chroma_client(self):
        import chromadb

        path = self.write("notes.txt", "Close client after count.")
        self.assertEqual(ingest.ingest_paths([path]), 1)
        real_client = chromadb.PersistentClient
        opened = []

        def tracking_client(*args, **kwargs):
            client = real_client(*args, **kwargs)
            close_spy = mock.Mock(wraps=client.close)
            client.close = close_spy
            opened.append(close_spy)
            return client

        with mock.patch.object(chromadb, "PersistentClient", side_effect=tracking_client):
            self.assertEqual(ingest.index_size(), 1)
        self.assertEqual(len(opened), 1)
        opened[0].assert_called_once()

    def test_ingest_paths_rejects_duplicate_basenames_across_directories(self):
        d1 = self.tmp / "dir1"
        d2 = self.tmp / "dir2"
        d1.mkdir()
        d2.mkdir()
        f1 = d1 / "notes.txt"
        f2 = d2 / "notes.txt"
        f1.write_text("First document.", encoding="utf-8")
        f2.write_text("Second document.", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate filename"):
            ingest.ingest_paths([f1, f2])
        self.assertEqual(ingest.index_size(), 0)

    def test_empty_file_on_empty_index_does_not_load_embeddings(self):
        empty = self.write("empty.txt", "   \n")
        with mock.patch.object(
            ingest, "get_embeddings", side_effect=AssertionError("must not load embeddings")
        ):
            self.assertEqual(ingest.ingest_paths([empty]), 0)
        self.assertFalse((self.tmp / "chroma_db").exists())

    def test_reingesting_zero_doc_file_purges_stale_chunks_without_embeddings(self):
        pdf = self.tmp / "notes.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        doc_cls = ingest.Document
        first_loader = mock.Mock(return_value=mock.Mock(load=mock.Mock(return_value=[doc_cls(page_content="old text")])))
        empty_loader = mock.Mock(return_value=mock.Mock(load=mock.Mock(return_value=[])))
        with mock.patch.dict(ingest.LOADERS, {".pdf": first_loader}):
            self.assertEqual(ingest.ingest_paths([pdf]), 1)
        with (
            mock.patch.dict(ingest.LOADERS, {".pdf": empty_loader}),
            mock.patch.object(ingest, "get_embeddings", side_effect=AssertionError("must not load embeddings")),
        ):
            self.assertEqual(ingest.ingest_paths([pdf]), 0)
        self.assertEqual(ingest.index_size(), 0)
        self.assertEqual(self.stored(), [])


class DocumentManagementTests(IngestTestCase):
    def test_inventory_and_removal_do_not_load_embeddings_or_delete_files(self):
        a = self.write("a.txt", "A unique source for this test.")
        b = self.write("b.txt", "Another independent source.")
        long = self.write("long.md", "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(12)))
        ingest.ingest_paths([a, b])
        long_count = ingest.ingest_paths([long])
        self.assertGreater(long_count, 1)
        with mock.patch.object(ingest, "get_embeddings", side_effect=AssertionError("must not load embeddings")):
            self.assertEqual(ingest.list_indexed_sources(), {"a.txt": 1, "b.txt": 1, "long.md": long_count})
            self.assertEqual(ingest.remove_indexed_source("A.txt"), 0)
            self.assertEqual(ingest.remove_indexed_source("long.md"), long_count)
            self.assertEqual(ingest.remove_indexed_source("long.md"), 0)
            self.assertEqual(ingest.list_indexed_sources(), {"a.txt": 1, "b.txt": 1})
        self.assertTrue(long.is_file())
        self.assertEqual(self.stored(), [("A unique source for this test.", "a.txt"), ("Another independent source.", "b.txt")])
        ingest.ingest_paths([long])
        self.assertEqual(ingest.list_indexed_sources()["long.md"], long_count)

    def test_missing_index_is_not_created(self):
        with mock.patch.object(ingest, "get_embeddings", side_effect=AssertionError("must not load embeddings")):
            self.assertEqual(ingest.list_indexed_sources(), {})
            self.assertEqual(ingest.remove_indexed_source("missing.txt"), 0)
        self.assertFalse(config.CHROMA_DIR.exists())

    def test_existing_database_without_collection_is_not_modified(self):
        import chromadb

        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        client.create_collection("unrelated")
        self.assertEqual(ingest.list_indexed_sources(), {})
        self.assertEqual(ingest.remove_indexed_source("missing.txt"), 0)
        self.assertEqual([getattr(c, "name", c) for c in client.list_collections()], ["unrelated"])

    def test_sidebar_removal_updates_inventory_and_preserves_files(self):
        from streamlit.testing.v1 import AppTest

        a = self.write("a.txt", "A unique source.")
        b = self.write("b.txt", "Another independent source.")
        ingest.ingest_paths([a, b])
        app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"))
        app.run()
        self.assertFalse(app.exception)
        app.session_state["messages"] = [{"role": "assistant", "content": "Old answer"}]
        app.selectbox[0].select("a.txt")
        next(button for button in app.button if button.label == "Remove selected source").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["messages"], [])
        self.assertEqual(ingest.list_indexed_sources(), {"b.txt": 1})
        self.assertTrue(a.is_file())

    def test_sidebar_removal_still_works_after_an_unrestricted_chat_turn(self):
        from langchain_core.language_models.fake_chat_models import FakeListChatModel
        from streamlit.testing.v1 import AppTest
        from src import rag

        ingest.ingest_paths([self.write("a.txt", "Apple evidence."), self.write("b.txt", "Banana evidence.")])
        with (
            mock.patch.object(rag, "_chain", None),
            mock.patch.object(rag, "get_chat_model", return_value=FakeListChatModel(responses=["synthetic answer"])),
        ):
            app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py")).run()
            app.chat_input[0].set_value("What is documented?").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.session_state["messages"]), 2)
            # This rerun previously invoked the formatter with an overwritten
            # inventory mapping, failing before the removal action could execute.
            app.run()
            app.selectbox[0].select("a.txt")
            next(button for button in app.button if button.label == "Remove selected source").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["messages"], [])
            self.assertEqual(ingest.list_indexed_sources(), {"b.txt": 1})


class ScopedRetrievalTests(IngestTestCase):
    def test_retrieval_scope_applies_per_invocation_to_cached_chain(self):
        from langchain_core.language_models.fake_chat_models import FakeListChatModel
        from src import rag

        a = self.write("a.txt", "Unique apples evidence.")
        b = self.write("b.txt", "Unique bananas evidence.")
        c = self.write("c.txt", "Unique cherries evidence.")
        ingest.ingest_paths([a, b, c])
        model = FakeListChatModel(responses=["synthetic answer"])
        with (
            mock.patch.object(rag, "_chain", None),
            mock.patch.object(rag, "get_chat_model", return_value=model),
        ):
            reply, docs = rag.answer("What is documented?", source_names=["a.txt"])
            self.assertEqual(reply, "synthetic answer")
            self.assertEqual([doc.metadata["source"] for doc in docs], ["a.txt"])
            cached_chain = rag._chain
            # A follow-up also uses the selected filter after question rephrasing.
            _, docs = rag.answer("And the second part?", [("user", "Earlier question")], source_names=["b.txt"])
            self.assertEqual([doc.metadata["source"] for doc in docs], ["b.txt"])
            self.assertIs(rag._chain, cached_chain)
            _, docs = rag.answer("Compare sources", source_names=["a.txt", "c.txt", "missing.txt"])
            self.assertEqual({doc.metadata["source"] for doc in docs}, {"a.txt", "c.txt"})
            _, docs = rag.answer("What is documented?")
            self.assertEqual({doc.metadata["source"] for doc in docs}, {"a.txt", "b.txt", "c.txt"})
            self.assertIs(rag._chain, cached_chain)

    def test_empty_or_missing_scope_never_falls_back_to_all_documents(self):
        from src import rag

        ingest.ingest_paths([self.write("a.txt", "Indexed evidence.")])
        with mock.patch.object(rag, "build_chain", side_effect=AssertionError("model must not be used")):
            for selected in ([], ["missing.txt"], ["A.txt"]):
                self.assertEqual(rag.answer("question", source_names=selected), (rag.NO_SELECTED_DOCUMENTS_MESSAGE, []))

    def test_streamlit_scope_selection_changes_retrieval_and_clears_history(self):
        from langchain_core.language_models.fake_chat_models import FakeListChatModel
        from streamlit.testing.v1 import AppTest
        from src import rag

        ingest.ingest_paths([self.write("a.txt", "Unique apples evidence."), self.write("b.txt", "Unique bananas evidence.")])
        with (
            mock.patch.object(rag, "_chain", None),
            mock.patch.object(rag, "get_chat_model", return_value=FakeListChatModel(responses=["synthetic answer"])),
        ):
            app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py")).run()
            self.assertFalse(app.exception)
            app.checkbox[0].set_value(True).run()
            self.assertTrue(app.chat_input[0].disabled)
            app.multiselect[0].set_value(["a.txt"]).run()
            self.assertFalse(app.chat_input[0].disabled)
            app.chat_input[0].set_value("What is documented?").run()
            self.assertFalse(app.exception)
            self.assertEqual([src["source"] for src in app.session_state["messages"][-1]["sources"]], ["a.txt"])
            app.multiselect[0].set_value(["b.txt"]).run()
            self.assertEqual(app.session_state["messages"], [])
            app.chat_input[0].set_value("Another question").run()
            self.assertFalse(app.exception)
            self.assertEqual([src["source"] for src in app.session_state["messages"][-1]["sources"]], ["b.txt"])
            app.checkbox[0].set_value(False).run()
            self.assertEqual(app.session_state["messages"], [])
            app.chat_input[0].set_value("Search everything").run()
            self.assertFalse(app.exception)
            self.assertEqual({src["source"] for src in app.session_state["messages"][-1]["sources"]}, {"a.txt", "b.txt"})


class CliTests(IngestTestCase):
    def run_cli(self, *args):
        with mock.patch.object(sys, "argv", ["src.ingest", *map(str, args)]):
            return ingest.main()

    def test_list_and_remove_cli(self):
        path = self.write("with spaces.txt", "A document to remove.")
        ingest.ingest_paths([path])
        with mock.patch("builtins.print") as printed:
            self.assertEqual(self.run_cli("--list"), 0)
            printed.assert_called_with("with spaces.txt\t1 chunk(s)")
            self.assertEqual(self.run_cli("--remove", "with spaces.txt"), 0)
            self.assertEqual(self.run_cli("--remove", "with spaces.txt"), 1)
            self.assertEqual(self.run_cli("--remove"), 1)
        self.assertEqual(ingest.index_size(), 0)
        self.assertTrue(path.is_file())

    def test_missing_file_is_reported_and_returns_error(self):
        with mock.patch("builtins.print") as printed:
            code = self.run_cli(self.tmp / "missing.txt")
        self.assertEqual(code, 1)
        messages = " ".join(str(c.args[0]) for c in printed.call_args_list)
        self.assertIn("File not found", messages)

    def test_directory_argument_is_reported(self):
        self.assertEqual(self.run_cli(self.tmp), 1)

    def test_unreadable_file_does_not_stop_the_other_files(self):
        bad = self.tmp / "broken.pdf"
        bad.write_bytes(b"this is not a pdf")
        good = self.write("good.txt", "A readable document.")
        with mock.patch("builtins.print"):
            code = self.run_cli(bad, good)
        self.assertEqual(code, 1)
        self.assertEqual(self.stored(), [("A readable document.", "good.txt")])

    def test_successful_cli_run_returns_zero(self):
        good = self.write("good.txt", "A readable document.")
        with mock.patch("builtins.print"):
            self.assertEqual(self.run_cli(good), 0)

    def test_duplicate_basename_across_directories_is_rejected(self):
        d1 = self.tmp / "dir1"
        d2 = self.tmp / "dir2"
        d1.mkdir()
        d2.mkdir()
        f1 = d1 / "notes.txt"
        f2 = d2 / "notes.txt"
        f1.write_text("First document.", encoding="utf-8")
        f2.write_text("Second document.", encoding="utf-8")
        with mock.patch("builtins.print") as printed:
            code = self.run_cli(f1, f2)
        self.assertEqual(code, 1)
        messages = " ".join(str(c.args[0]) for c in printed.call_args_list)
        self.assertIn("duplicate filename", messages.lower())
        self.assertEqual(self.stored(), [("First document.", "notes.txt")])

    def test_same_resolved_file_twice_on_cli_succeeds(self):
        good = self.write("good.txt", "Same file twice.")
        alias = good.parent / "." / good.name
        with mock.patch("builtins.print"):
            self.assertEqual(self.run_cli(good, good, alias), 0)
        self.assertEqual(ingest.index_size(), 1)


if __name__ == "__main__":
    unittest.main()
