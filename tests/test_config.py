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


if __name__ == "__main__":
    unittest.main()
