"""Segment quality, conservative overlap deduplication and bounded context."""

import math
import re
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from stream_caption.audio import SAMPLE_RATE


def sanitize_diagnostic(value):
    """Keep diagnostics valid JSON even when rejected model output has NaN scores."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: sanitize_diagnostic(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [sanitize_diagnostic(item) for item in value]
    return value


@dataclass(frozen=True)
class SpeechWord:
    word: str
    start: float
    end: float
    probability: float


@dataclass(frozen=True)
class SpeechSegment:
    text: str
    start: float
    end: float
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float
    words: tuple[SpeechWord, ...] = ()

    def audio_amplitude(self, audio):
        """Measure the original segment span, with 150 ms for alignment drift.

        Window-wide volume can hide a silent hallucination after real speech.
        This is an energy check, not a speech/music classifier.
        """
        if not math.isfinite(self.start) or not math.isfinite(self.end):
            return None
        start = max(0, math.floor((self.start - 0.15) * SAMPLE_RATE))
        end = min(len(audio), math.ceil((self.end + 0.15) * SAMPLE_RATE))
        if self.end <= self.start or self.end <= 0 or self.start >= len(audio) / SAMPLE_RATE:
            return None
        samples = audio[start:end]
        return float(np.abs(samples).mean()) if samples.size else None

    def _compressed_cjk_word(self):
        # Japanese alignment tokens can contain an entire phrase. Ignore ordinary
        # subwords and require another timing or confidence signal.
        for previous, word in zip(self.words, self.words[1:]):
            if not (self.start <= previous.start < previous.end <= word.start <= word.end
                    and word.end <= self.end + 0.02):
                continue
            characters = len(re.findall(r'[\u3040-\u30ff\u3400-\u9fff]', word.word))
            if characters < 8:
                continue
            duration = word.end - word.start
            if previous.end - previous.start >= 0.75 and duration <= 0.15:
                return True
            # A weak onset plus a whole clause squeezed into a short final
            # token is suspicious only together with the caller's no-speech gate.
            if (len(self.words) >= 3 and word is self.words[-1]
                    and 0 <= self.words[0].probability < 0.1
                    and duration * 18 < characters):
                return True
        return False

    def rejection_reason(self, settings, *, amplitude=None, silence_threshold=0.0,
                         speech_ratio=None):
        values = (self.start, self.end, self.avg_logprob,
                  self.no_speech_prob, self.compression_ratio)
        if not all(math.isfinite(value) for value in values) or self.end <= self.start:
            return "invalid_segment"
        if not settings.quality_filter:
            return ""
        if amplitude is not None:
            if not math.isfinite(amplitude):
                return "invalid_audio"
            if amplitude < silence_threshold:
                return "segment_below_volume"
        # Joint evidence, rather than a phrase blacklist or a confidence guarantee.
        low_probability = self.avg_logprob < settings.min_avg_logprob
        if low_probability and self.no_speech_prob > settings.max_no_speech_prob:
            return "low_probability_and_no_speech"
        # High no-speech scores can coexist with fluent, confident hallucinations.
        # VAD coverage is window-level evidence, not a per-segment confidence.
        if (speech_ratio is not None and math.isfinite(speech_ratio)
                and speech_ratio < settings.min_speech_ratio
                and self.no_speech_prob > settings.max_no_speech_prob):
            return "sparse_audio_and_no_speech"
        if (self.no_speech_prob > settings.max_no_speech_prob
                and self._compressed_cjk_word()):
            return "compressed_word_and_no_speech"
        if low_probability and self.compression_ratio > settings.max_compression_ratio:
            return "low_probability_and_repetition"
        return ""


@dataclass(frozen=True)
class Transcription:
    segments: tuple[SpeechSegment, ...]
    language: str
    language_probability: float
    speech_seconds: float

    def diagnostics(self):
        return sanitize_diagnostic(asdict(self))


class SegmentHistory:
    """Suppress identical text only when it covers the same overlapping audio."""

    def __init__(self):
        self._seen = deque()

    def clear(self):
        self._seen.clear()

    def select(self, segments, window_start_sample):
        window_start = window_start_sample / SAMPLE_RATE
        while self._seen and self._seen[0][2] < window_start - 1:
            self._seen.popleft()
        fresh = []
        for segment in segments:
            key = re.sub(r"\s+", " ", segment.text).strip().casefold().strip("。.!?！？")
            start, end = window_start + segment.start, window_start + segment.end
            if not key:
                continue
            duplicate = any(
                key == previous and min(end, old_end) - max(start, old_start)
                >= 0.5 * min(end - start, old_end - old_start)
                for previous, old_start, old_end in self._seen
            )
            if not duplicate:
                fresh.append(segment)
        return fresh

    def commit(self, segments, window_start_sample):
        offset = window_start_sample / SAMPLE_RATE
        for segment in segments:
            key = re.sub(r"\s+", " ", segment.text).strip().casefold().strip("。.!?！？")
            self._seen.append((key, offset + segment.start, offset + segment.end))


class TranslationContext:
    def __init__(self, settings):
        self._settings = settings
        self._items = deque(maxlen=settings.context_max_sentences)
        self._language = None
        self._last_time = None

    def clear(self):
        self._items.clear()
        self._language = None
        self._last_time = None

    def get(self, language, now):
        # Priority dispatch can serve a newer final before an older draft.
        # Never leak later dialogue backwards or evict it on a stale request.
        if self._last_time is not None and now < self._last_time:
            return "", ""
        if (language != self._language or self._last_time is None
                or now - self._last_time > self._settings.context_max_age_seconds):
            self.clear()
            return "", ""
        while self._items and now - self._items[0][2] > self._settings.context_max_age_seconds:
            self._items.popleft()
        return tuple("\n".join(item[index] for item in self._items) for index in (0, 1))

    def add(self, source, target, language, now):
        if self._last_time is not None and now < self._last_time:
            return
        self.get(language, now)
        limit = self._settings.context_max_characters
        # Keep complete pairs. A single oversized pair is not useful bounded context.
        if len(source) + len(target) > limit:
            self.clear()
            return
        self._items.append((source, target, now))
        while sum(len(src) + len(tgt) for src, tgt, _ in self._items) > limit:
            self._items.popleft()
        self._language, self._last_time = language, now
