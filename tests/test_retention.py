import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import stat

from stream_caption.retention import prune_logs


class RetentionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def log(self, name, days, size=10):
        path = self.folder / name
        with path.open("wb") as stream:
            stream.truncate(size)
        past = time.time() - days * 86400
        os.utime(path, (past, past))
        return path

    def test_age_and_opt_in(self):
        old = self.log("20261201_010101_000001.log", 9)
        unrelated = self.log("other.log", 30)
        prune_logs(self.folder, 0, 0)
        self.assertTrue(old.exists())
        prune_logs(self.folder, 7, 0)
        self.assertFalse(old.exists())
        self.assertTrue(unrelated.exists())

    def test_capacity_preserves_recent_session_pair(self):
        old = self.log("20261201_010101_000001.log", 8, 2**20)
        plain = self.log("20261202_010101_000001.log", 4)
        diagnostic = self.log("20261202_010101_000001.diagnostics.jsonl", 0, 2**21)
        prune_logs(self.folder, 0, 1)
        self.assertFalse(old.exists())
        self.assertTrue(plain.exists() and diagnostic.exists())

    def test_junction_is_not_followed(self):
        old = self.log("20261201_010101_000001.log", 9)
        junction = SimpleNamespace(st_mode=stat.S_IFDIR,
                                   st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        with patch.object(Path, 'lstat', return_value=junction):
            prune_logs(self.folder, 7, 0)
        self.assertTrue(old.exists())
