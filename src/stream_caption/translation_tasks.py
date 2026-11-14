"""Bound caller waiting without accumulating requests or publishing late results."""

import threading
import time
from concurrent.futures import Future, TimeoutError
from dataclasses import dataclass


@dataclass(frozen=True)
class TranslationFailure:
    status: str
    text: str = ''
    backend: str = 'none'
    errors: tuple[str, ...] = ()


class TranslationRunner:
    def __init__(self):
        self._lock = threading.Lock()
        self._active = False

    def try_start(self, function, *, args=(), **kwargs):
        with self._lock:
            if self._active:
                return None
            self._active = True
        future = Future()

        def work():
            try:
                result = function(*args, **kwargs)
            except Exception as exc:
                result = TranslationFailure('error', errors=(type(exc).__name__,))
            finally:
                with self._lock:
                    self._active = False
            future.set_result(result)

        thread = threading.Thread(target=work, name='caption-translation', daemon=True)
        try:
            thread.start()
        except Exception:
            with self._lock:
                self._active = False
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


# Shared across watchdog restarts: at most one unfinished request, no work queue.
translation_runner = TranslationRunner()
