"""Tests for environment-backed config defaults and key stripping."""

import importlib
import os
import unittest
from unittest import mock

from src import config


class ConfigTests(unittest.TestCase):
    def tearDown(self):
        importlib.reload(config)

    def test_blank_env_vars_fall_back_to_defaults(self):
        env = {
            "GROQ_API_KEY": "  gsk_test  ",
            "CHAT_MODEL": "   ",
            "EMBED_MODEL": "",
            "CHROMA_DIR": "  ",
            "DATA_DIR": "",
        }
        with mock.patch("dotenv.load_dotenv"), mock.patch.dict(os.environ, env, clear=True):
            reloaded = importlib.reload(config)
        self.assertEqual(reloaded.GROQ_API_KEY, "gsk_test")
        self.assertEqual(reloaded.CHAT_MODEL, "openai/gpt-oss-20b")
        self.assertEqual(reloaded.EMBED_MODEL, "sentence-transformers/all-MiniLM-L6-v2")
        self.assertEqual(reloaded.CHROMA_DIR, reloaded.PROJECT_ROOT / "chroma_db")
        self.assertEqual(reloaded.DATA_DIR, reloaded.PROJECT_ROOT / "data")

    def test_chroma_and_data_dirs_expand_tilde(self):
        from pathlib import Path

        env = {"CHROMA_DIR": "~/rag_chroma_test", "DATA_DIR": "~/rag_data_test"}
        with mock.patch("dotenv.load_dotenv"), mock.patch.dict(os.environ, env, clear=False):
            reloaded = importlib.reload(config)
        self.assertEqual(reloaded.CHROMA_DIR, Path("~/rag_chroma_test").expanduser())
        self.assertEqual(reloaded.DATA_DIR, Path("~/rag_data_test").expanduser())
        self.assertNotIn("~", reloaded.CHROMA_DIR.parts)
        self.assertNotIn("~", reloaded.DATA_DIR.parts)


if __name__ == "__main__":
    unittest.main()
