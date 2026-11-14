import threading
import unittest
from unittest.mock import Mock

from stream_caption.translation_tasks import TranslationRunner


class TranslationRunnerTests(unittest.TestCase):
    def test_timeout_does_not_queue_more_work_and_late_result_is_ignored(self):
        runner = TranslationRunner()
        release = threading.Event()
        finished = threading.Event()
        calls = []
        def blocked():
            calls.append(True)
            release.wait(2)
            finished.set()
            return 'late result'
        try:
            self.assertEqual(runner.run(blocked, timeout_seconds=0.02,
                is_obsolete=lambda: False).status, 'timeout')
            next_call = Mock(return_value='new result')
            self.assertEqual(runner.run(next_call, timeout_seconds=0.02,
                is_obsolete=lambda: False).status, 'busy')
            next_call.assert_not_called()
            self.assertEqual(calls, [True])
        finally:
            release.set()
            self.assertTrue(finished.wait(1))
        # Synchronize with the worker's finally block without arbitrary sleeps.
        with runner._lock:
            active = runner._active
        if active:
            for thread in threading.enumerate():
                if thread.name == 'caption-translation':
                    thread.join(1)
        self.assertEqual(runner.run(lambda: 'fresh result', timeout_seconds=1,
            is_obsolete=lambda: False), 'fresh result')

    def test_pause_or_stop_cancels_wait_without_publishing_late_result(self):
        runner = TranslationRunner()
        cancelled = threading.Event()
        release = threading.Event()
        def blocked():
            cancelled.set()
            release.wait(2)
            return 'stale result'
        try:
            self.assertEqual(runner.run(blocked, timeout_seconds=1,
                is_obsolete=cancelled.is_set).status, 'obsolete')
        finally:
            release.set()

    def test_failure_reports_type_only_and_does_not_poison_next_job(self):
        runner = TranslationRunner()
        def fail():
            raise RuntimeError('private response body')
        result = runner.run(fail, timeout_seconds=1, is_obsolete=lambda: False)
        self.assertEqual(result.status, 'error')
        self.assertEqual(result.errors, ('RuntimeError',))
        self.assertEqual(runner.run(lambda: 'recovered', timeout_seconds=1,
            is_obsolete=lambda: False), 'recovered')
