import threading
import time
from queue import Queue
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from stream_caption.translation_tasks import TranslationRunner, TranslationQueue, TranslationJob
from stream_caption.captions import CaptionUpdate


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
            active = bool(runner._deadlines)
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


class TranslationQueueTests(unittest.TestCase):
    def setUp(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.outputs = Queue()
        self.called = []
        self.sources = []

        def translate(text):
            self.called.append(text)
            if text == 'blocked':
                self.entered.set()
                self.release.wait(3)
            return SimpleNamespace(text='TL ' + text, status='ok')

        def deliver(job, result, started, reused):
            self.outputs.put((job.update.caption_id, result.status, result.text))

        self.queue = TranslationQueue(TranslationRunner(), translate, lambda j: {}, deliver,
                                      lambda j: True, timeout=2, capacity=3)
        self.addCleanup(self.queue.close)
        self.addCleanup(self.release.set)
        self.submit('a', 'blocked', False)
        self.assertTrue(self.entered.wait(1))

    def submit(self, cid, text, final=True, revision=1):
        update = CaptionUpdate(cid, text, 'ja', final, revision, 'test')
        job = TranslationJob(update, 0, 0, 1, 1, '', 0, time.monotonic())
        self.queue.submit(job, lambda: self.sources.append(text))

    def take(self):
        return self.outputs.get(timeout=1)

    def test_two_overdue_requests_still_bound_concurrency(self):
        runner = TranslationRunner()
        first = runner.try_start(self.release.wait, args=(2,), recovery_deadline=time.monotonic()-1)
        second = runner.try_start(self.release.wait, args=(2,), recovery_deadline=time.monotonic()-1)
        self.assertIsNone(runner.try_start(lambda: None, recovery_deadline=time.monotonic()+1))
        self.release.set()
        self.assertTrue(first.result(timeout=1))
        self.assertTrue(second.result(timeout=1))

    def test_finals_pass_drafts_and_multiple_finals_recover_in_order(self):
        self.submit('b', 'draft', False)
        self.submit('c', 'one')
        self.submit('d', 'two')
        self.assertEqual(self.sources, ['blocked', 'draft', 'one', 'two'])
        self.release.set()
        self.assertEqual([self.take()[0] for _ in range(4)], ['a', 'c', 'd', 'b'])

    def test_superseded_inflight_and_queued_text_cannot_overwrite_final(self):
        self.submit('a', 'revision', False, 2)
        self.submit('a', 'final', True, 3)
        self.release.set()
        self.assertEqual(self.take(), ('a', 'ok', 'TL final'))
        self.assertEqual(self.called, ['blocked', 'final'])

    def test_matching_final_reuses_active_request(self):
        self.submit('a', 'blocked', True, 2)
        self.release.set()
        self.assertEqual(self.take(), ('a', 'ok', 'TL blocked'))
        self.assertEqual(self.called, ['blocked'])

    def test_overflow_drops_draft_before_oldest_final(self):
        self.submit('b', 'one')
        self.submit('c', 'draft', False)
        self.submit('d', 'two')
        self.submit('e', 'three')
        self.assertEqual(self.take(), ('c', 'overflow', ''))
        self.submit('f', 'four')
        self.assertEqual(self.take(), ('b', 'overflow', ''))
        self.release.set()
        self.assertEqual([self.take()[0] for _ in range(4)], ['a', 'd', 'e', 'f'])

    def test_reset_disposes_pending_and_late_request(self):
        self.submit('b', 'pending')
        self.queue.reset(lambda: None)
        self.submit('c', 'fresh')
        self.release.set()
        self.assertEqual(self.take(), ('c', 'ok', 'TL fresh'))
        self.assertEqual(self.called, ['blocked', 'fresh'])

    def test_gap_preserves_active_and_waiting_finals_and_discards_draft(self):
        self.submit('a', 'blocked', True, 2)
        self.submit('b', 'old draft', False)
        self.submit('c', 'old final')
        self.assertEqual(self.queue.audio_gap(), (2, 1))
        self.assertEqual(self.take(), ('b', 'reset', ''))
        self.submit('d', 'after')
        self.release.set()
        self.assertEqual([self.take() for _ in range(3)], [
            ('a', 'ok', 'TL blocked'), ('c', 'ok', 'TL old final'), ('d', 'ok', 'TL after')])

    def test_gap_discards_active_draft_and_pause_cancels_retained_final(self):
        self.submit('b', 'old final')
        self.assertEqual(self.queue.audio_gap(), (1, 1))
        self.assertEqual(self.take(), ('a', 'reset', ''))
        self.queue.reset(lambda: None)
        self.submit('c', 'fresh')
        self.release.set()
        self.assertEqual(self.take(), ('c', 'ok', 'TL fresh'))
        self.assertEqual(self.called, ['blocked', 'fresh'])
