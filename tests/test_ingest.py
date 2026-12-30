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


class CliTests(IngestTestCase):
    def run_cli(self, *args):
        with mock.patch.object(sys, "argv", ["src.ingest", *map(str, args)]):
            return ingest.main()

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


if __name__ == "__main__":
    unittest.main()
