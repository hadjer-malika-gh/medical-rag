"""Tests for the configurable ChromaDB path (no real database is opened)."""

import importlib
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from src.retrieval.database import vector_store


def _reload_with_env(value):
    env = {k: v for k, v in os.environ.items() if k != "STETHOSCOPE_CHROMA_PATH"}
    if value is not None:
        env["STETHOSCOPE_CHROMA_PATH"] = value
    with patch.dict(os.environ, env, clear=True):
        return importlib.reload(vector_store)


class DatabasePathTests(unittest.TestCase):
    def tearDown(self):
        # Restore the module as configured by the real environment.
        importlib.reload(vector_store)

    def test_default_is_the_original_database(self):
        module = _reload_with_env(None)
        self.assertEqual(module.DATABASE_PATH, module.ORIGINAL_DATABASE_PATH)
        self.assertEqual(module.ORIGINAL_DATABASE_PATH.parts[-2:], ("data", "chroma_db"))

    def test_environment_variable_selects_a_working_copy(self):
        module = _reload_with_env("C:/somewhere/chroma_db_work")
        self.assertEqual(module.DATABASE_PATH, Path("C:/somewhere/chroma_db_work"))

    def test_opening_the_original_logs_a_warning(self):
        module = _reload_with_env(None)
        with patch.object(module, "DATABASE_PATH", Path("does-not-matter")), \
                patch.object(module, "ORIGINAL_DATABASE_PATH", Path("does-not-matter")), \
                patch.object(module.Path, "is_dir", return_value=True), \
                patch.object(module.Path, "is_file", return_value=True), \
                patch.object(module.chromadb, "PersistentClient") as client:
            with self.assertLogs(module.logger, level="WARNING") as logs:
                module.get_collection()
        client.assert_called_once()
        self.assertIn("STETHOSCOPE_CHROMA_PATH", logs.output[0])


if __name__ == "__main__":
    unittest.main()
