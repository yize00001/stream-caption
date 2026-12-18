"""Bound caller waiting without accumulating requests or publishing late results."""

import threading
import time
from concurrent.futures import Future, TimeoutError
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stream_caption.captions import CaptionUpdate
    from stream_caption.quality import TranslationContext


@dataclass(frozen=True)
class TranslationFailure:
    status: str
    text: str = ''
    backend: str = 'none'
    errors: tuple[str, ...] = ()


class TranslationRunner:
    def __init__(self):
        self._lock = threading.Lock()
        self._deadlines = {}

    def try_start(self, function, *, args=(), recovery_deadline=None, **kwargs):
        # A timed-out SDK call can outlive its caption. Permit only one
        # replacement, even across resets and watchdog restarts.
        token = object()
        with self._lock:
            if self._deadlines:
                if (recovery_deadline is None or len(self._deadlines) >= 2
                        or any(d is None or d > time.monotonic() for d in self._deadlines.values())):
                    return None
            self._deadlines[token] = recovery_deadline
        future = Future()

        def work():
            try:
                result = function(*args, **kwargs)
            except Exception as exc:
                result = TranslationFailure('error', errors=(type(exc).__name__,))
            finally:
                with self._lock:
                    self._deadlines.pop(token, None)
            future.set_result(result)

        thread = threading.Thread(target=work, name='caption-translation', daemon=True)
        try:
            thread.start()
        except Exception:
            with self._lock:
                self._deadlines.pop(token, None)
            raise
        return future

    def run(self, function, *, timeout_seconds, is_obsolete, args=(), **kwargs):
        if is_obsolete():
            return TranslationFailure('obsolete')
        future = self.try_start(function, args=args, **kwargs)
        if future is None:
            return TranslationFailure('busy', errors=('translation: previous request still running',))
        deadline = time.monotonic() + timeout_seconds
        while True:
            if is_obsolete():
                return TranslationFailure('obsolete')
            remaining = deadline - time.monotonic()
            try:
                result = future.result(timeout=max(0, min(0.05, remaining)))
                return TranslationFailure('obsolete') if is_obsolete() else result
            except TimeoutError:
                if remaining <= 0:
                    return TranslationFailure('timeout', errors=('translation: wait deadline exceeded',))


# Shared across watchdog restarts: one live request and at most one overdue call.
translation_runner = TranslationRunner()


@dataclass(frozen=True)
class TranslationJob:
    update: "CaptionUpdate"
    captured_at: float
    window_start: int
    window_end: int
    stt_ms: float
    source_line: str
    generation: int
    submitted: float
    context: "TranslationContext | None" = None


class TranslationQueue:
    """One live translation at a time. Only the latest revision of each visible row waits."""

    def __init__(self, runner, translate, options, deliver, valid, timeout, capacity=8):
        self.runner = runner
        self.translate = translate
        self.options = options
        self.deliver = deliver
        self.valid = valid
        self.timeout = timeout
        self.capacity = capacity
        self.pending = {}
        self.active = None
        self.cache = {}
        self.cv = threading.Condition()
        self.closed = False
        self.worker = threading.Thread(target=self._loop, name='caption-dispatch', daemon=True)
        self.worker.start()

    @staticmethod
    def _key(job):
        return job.update.language, job.update.text

    def submit(self, job, show_source):
        with self.cv:
            if not self.valid(job):
                return
            cid = job.update.caption_id
            self.pending.pop(cid, None)
            if self.active and self.active[0].update.caption_id == cid:
                old, future, started = self.active
                if self._key(old) == self._key(job):
                    self.active = job, future, started
                    show_source()
                    return
                self.active = None  # runner retains the slot until the old call exits
            cached = self.cache.pop(cid, None)
            if cached and cached[0] == self._key(job):
                self._finish(job, cached[1], None, reused=True)
                return
            show_source()
            self.pending[cid] = job
            if len(self.pending) > self.capacity:
                victim = next((k for k, j in self.pending.items() if not j.update.final),
                              next(iter(self.pending)))
                self._finish(self.pending.pop(victim), TranslationFailure('overflow'), None)
            self.cv.notify()

    def _finish(self, job, result, started, reused=False):
        if not self.valid(job):
            return
        if result.text and not job.update.final:
            self.cache[job.update.caption_id] = self._key(job), result
            if len(self.cache) > self.capacity:
                self.cache.pop(next(iter(self.cache)))
        self.deliver(job, result, started, reused)

    def _tick(self):
        now = time.monotonic()
        if self.active:
            job, future, started = self.active
            if not self.valid(job):
                self.active = None
            elif future.done() or now - started >= self.timeout:
                self.active = None
                result = future.result() if future.done() else TranslationFailure('timeout')
                self._finish(job, result, started)
        for cid, job in list(self.pending.items()):
            if not self.valid(job):
                del self.pending[cid]
            elif now - job.submitted >= 2 * self.timeout:
                del self.pending[cid]
                self._finish(job, TranslationFailure('expired'), None)
        if self.active or not self.pending:
            return
        cid = next((k for k, j in self.pending.items() if j.update.final),
                   next(iter(self.pending)))
        job = self.pending[cid]
        options = self.options(job)
        started = time.monotonic()
        translate = self.translate
        deadline = started + self.timeout

        def request():
            result = translate(job.update.text, **options)
            return result if time.monotonic() <= deadline else TranslationFailure('timeout')

        future = self.runner.try_start(request, recovery_deadline=deadline)
        if future is not None:
            del self.pending[cid]
            self.active = job, future, started
            future.add_done_callback(self._wake)

    def _wake(self, _):
        with self.cv:
            self.cv.notify()

    def _loop(self):
        with self.cv:
            while not self.closed:
                self.cv.wait_for(lambda: self.closed or self.active or self.pending)
                if self.closed:
                    return
                self._tick()
                if self.active and self.active[1].done():
                    continue
                if self.active or self.pending:
                    self.cv.wait(0.025)

    def audio_gap(self):
        """Keep final requests and their deadlines. Only abandon unfinished drafts."""
        with self.cv:
            discarded = 0
            for cid, job in list(self.pending.items()):
                if not job.update.final:
                    del self.pending[cid]
                    self._finish(job, TranslationFailure('reset'), None)
                    discarded += 1
            if self.active and not self.active[0].update.final:
                job, _, started = self.active
                self.active = None
                self._finish(job, TranslationFailure('reset'), started)
                discarded += 1
            self.cache.clear()
            self.cv.notify()
            return len(self.pending) + int(self.active is not None), discarded

    def reset(self, clear_context):
        with self.cv:
            self.pending.clear()
            self.active = None
            self.cache.clear()
            clear_context()

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify()
        self.worker.join()
