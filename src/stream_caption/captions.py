"""Revise a bounded utterance hypothesis, then seal it on silence or a buffer limit."""

import math
import re
import uuid
from collections import deque
from dataclasses import dataclass

from stream_caption.audio import SAMPLE_RATE


@dataclass(frozen=True)
class CaptionUpdate:
    caption_id: str | None
    text: str
    language: str
    final: bool
    revision: int
    reason: str


@dataclass(frozen=True)
class _Piece:
    text: str
    start: float
    end: float


def _key(text):
    return re.sub(r'\s+', '', text).strip('。.!?！？').casefold()


def _same_audio(left, right):
    overlap = min(left.end, right.end) - max(left.start, right.start)
    return 0 < 0.5 * min(left.end - left.start, right.end - right.start) <= overlap


def _span(pieces):
    return _Piece(''.join(p.text for p in pieces), pieces[0].start, pieces[-1].end)


def _confirmed_gap(previous, pieces, silence):
    """Only split a repeated boundary, never a gap in a first hypothesis."""
    for i in range(1, len(pieces)):
        left, right = pieces[i-1], pieces[i]
        if right.start - left.end < silence:
            continue
        for j in range(1, len(previous)):
            old_left, old_right = previous[j-1], previous[j]
            if (old_right.start - old_left.end >= silence
                    and abs(old_left.end - left.end) <= 0.25
                    and abs(old_right.start - right.start) <= 0.25
                    and _key(_span(previous[:j]).text) == _key(_span(pieces[:i]).text)):
                return i
    return None


class CaptionAssembler:
    """Each observation must include the whole unsealed utterance's audio.

    Japanese/Chinese/Korean alignment entries may be subword pieces. Keep complete
    segments unless matching text and alignment confirm repeated context.
    """

    def __init__(self, *, max_buffer_seconds=8, silence_seconds=0.8,
                 stability_passes=2, min_text_length=4):
        self.max_buffer_seconds = max_buffer_seconds
        self.silence_seconds = silence_seconds
        self.stability_passes = stability_passes
        self.min_text_length = min_text_length
        self._prefix = uuid.uuid4().hex
        self._counter = 0
        self._sealed_until = 0.0
        self._pending = None
        self._sealed_language = None
        self._sealed_pieces = deque(maxlen=32)
        self.discarded_unconfirmed = 0
        self.discarded_rejected = 0
        self.trimmed_replays = 0
        self.confirmed_gaps = 0
        self.sparse_conflicts = 0

    @property
    def pending(self):
        return self._pending is not None

    def clear(self):
        # Preserve the ID counter so a pause cannot overwrite an older caption.
        self._pending = None
        self._sealed_until = 0.0
        self._sealed_pieces.clear()

    def retain_from_sample(self, overlap_seconds):
        return max(0, int((self._sealed_until - overlap_seconds) * SAMPLE_RATE))

    def _was_sealed(self, piece):
        return any(_key(piece.text) == _key(old.text) and _same_audio(piece, old)
                   for old in self._sealed_pieces)

    def _trim_replay(self, piece, words, offset):
        """Trim a replay only at a supported boundary in the same audio."""
        if not words or not self._sealed_pieces:
            return piece
        candidates = [old for old in reversed(self._sealed_pieces)
                      if old.start - 0.25 <= piece.start < old.end]
        if not candidates:
            return piece
        # A shifted window can replay just the last clause as a whole segment.
        key = _key(piece.text)
        if len(key) >= 5 and piece.end - piece.start >= 0.4 and any(
                abs(piece.end - old.end) <= 0.2 and _same_audio(old, piece)
                and _key(old.text).endswith(key) and _key(old.text) != key
                for old in candidates):
            self.trimmed_replays += 1
            return _Piece('', piece.end, piece.end)

        # Without punctuation, require a longer exact match across several
        # tokens and a tighter time boundary. Never split an alignment token.
        if (''.join(w.word for w in words).strip() == piece.text.strip()
                and all(0 <= w.start <= w.end and math.isfinite(w.end) for w in words)
                and all(a.end <= b.start for a, b in zip(words, words[1:]))):
            text = piece.text.strip()
            aligned = ''
            for i, word in enumerate(words[:-1]):
                aligned += word.word
                prefix = _key(aligned)
                boundary = offset + word.end
                next_start = offset + words[i+1].start
                if (i >= 2 and len(prefix) >= 7
                        and piece.start + 0.5 <= boundary <= next_start < piece.end
                        and any(abs(boundary - old.end) <= 0.1
                                and _key(old.text).endswith(prefix) for old in candidates)):
                    tail = text[len(aligned.lstrip()):].lstrip()
                    if tail and tail[0].isalnum():
                        self.trimmed_replays += 1
                        return _Piece(tail, next_start, piece.end)
        for match in re.finditer(r'[。！？!?、，,]+\s*', piece.text):
            tail = piece.text[match.end():]
            prefix = piece.text[:match.end()].rstrip(' 。！？!?、，,')
            if not tail or len(_key(prefix)) < 5:
                continue
            # Punctuation may be attached to either alignment token.
            for i, word in enumerate(words[:-1]):
                boundary = offset + word.end
                next_start = offset + words[i+1].start
                if not (piece.start + 0.4 <= boundary <= next_start < piece.end
                        and any(abs(boundary - old.end) <= 0.25
                                and next_start >= old.end - 0.1
                                and _key(old.text.rstrip(' 、，,')).endswith(_key(prefix))
                                for old in candidates)):
                    continue
                aligned = ''.join(w.word for w in words[:i+1]).rstrip(' 。！？!?、，,')
                rest = ''.join(w.word for w in words[i+1:]).lstrip(' 。！？!?、，,')
                if _key(aligned) == _key(prefix) and _key(rest) == _key(tail):
                    self.trimmed_replays += 1
                    return _Piece(tail, next_start, piece.end)
        return piece

    def reject_unpublished(self, segments, window_start_sample):
        """Invalidate an unpublished candidate explicitly rejected on the same audio.

        An empty transcription is not contradictory evidence. Different words or
        non-overlapping audio must not erase a genuine short utterance either.
        """
        if not self.pending or self._pending['published_text'] is not None:
            return False
        offset = window_start_sample / SAMPLE_RATE
        for piece in self._pending['pieces']:
            if not any(
                _key(piece.text) == _key(segment.text)
                and min(piece.end, offset + segment.end) - max(piece.start, offset + segment.start)
                >= 0.5 * min(piece.end - piece.start, segment.end - segment.start)
                and segment.end > segment.start
                for segment in segments
            ):
                return False
        self._sealed_until = max(self._sealed_until, self._pending['pieces'][-1].end)
        self._pending = None
        self.discarded_rejected += 1
        return True

    def counters(self):
        return dict(trimmed_replays=self.trimmed_replays, confirmed_gaps=self.confirmed_gaps,
                    sparse_conflicts=self.sparse_conflicts)

    def _pieces(self, segments, offset, language):
        pieces = []
        for segment in segments:
            if segment.words and language not in ('ja', 'zh', 'ko'):
                for word in segment.words:
                    start, end = offset + word.start, offset + word.end
                    if (not math.isfinite(start) or not math.isfinite(end)
                            or end < start or end <= self._sealed_until + 0.02):
                        continue
                    # Keep complete words, including words that straddle the seal.
                    pieces.append(_Piece(word.word, start, end))
            else:
                piece = _Piece(segment.text, offset + segment.start, offset + segment.end)
                if language in ('ja', 'zh', 'ko'):
                    piece = self._trim_replay(piece, segment.words, offset)
                if piece.text.strip() and not self._was_sealed(piece):
                    pieces.append(piece)
        return pieces

    def _emit(self, final, reason):
        pending = self._pending
        text = ''.join(piece.text for piece in pending['pieces']).strip()
        length = len(text)
        if not text:
            return []
        if pending['requires_confirmation'] and pending['passes'] < max(2, self.stability_passes):
            return []
        if not final and (pending['passes'] < self.stability_passes
                          or length < self.min_text_length):
            return []
        if final and length < 2 and pending['passes'] < self.stability_passes:
            return []
        if text == pending['published_text'] and not final:
            return []
        pending['revision'] += 1
        pending['published_text'] = text
        return [CaptionUpdate(pending['id'], text, pending['language'], final,
                              pending['revision'], reason)]

    def _seal(self, reason):
        if not self.pending:
            return []
        updates = self._emit(True, reason)
        if (not updates and self._pending['requires_confirmation']
                and self._pending['passes'] < max(2, self.stability_passes)):
            self.discarded_unconfirmed += 1
        self._sealed_until = max(self._sealed_until, self._pending['pieces'][-1].end)
        if updates:
            self._sealed_language = self._pending['language']
            self._sealed_pieces.extend(self._pending['pieces'])
        self._pending = None
        return updates

    def advance(self, audio_end_seconds):
        """A silent input window can seal a pending caption without another API call."""
        if self.pending and audio_end_seconds - self._pending['pieces'][-1].end >= self.silence_seconds:
            return self._seal('silence')
        return []

    def observe(self, segments, window_start_sample, window_end_sample, language,
                *, requires_confirmation=False):
        start, end = window_start_sample / SAMPLE_RATE, window_end_sample / SAMPLE_RATE
        updates = []
        if self.pending and language != self._pending['language']:
            updates.extend(self._seal('language_change'))
        if language != self._sealed_language:
            self._sealed_pieces.clear()
        # Do not silently erase old text when replaying a shifted/shorter window.
        if self.pending and start > self._pending['pieces'][0].start + 0.05:
            updates.extend(self._seal('window_shift'))
        pieces = self._pieces(segments, start, language)
        if not pieces:
            return updates + self.advance(end)

        split = None
        if (self.pending and self.stability_passes > 1 and not requires_confirmation
                and self._pending['published_text'] is None
                and not self._pending['requires_confirmation']
                and self._pending['passes'] + 1 >= self.stability_passes
                and end > self._pending['observed_end']):
            split = _confirmed_gap(self._pending['pieces'], pieces, self.silence_seconds)
            if split is not None:
                self.confirmed_gaps += 1

        groups = []
        for position, piece in enumerate(pieces):
            immediate_gap = (self.stability_passes == 1 and groups
                             and piece.start - groups[-1][-1].end >= self.silence_seconds)
            if not groups or position == split or immediate_gap:
                groups.append([])
            groups[-1].append(piece)

        for index, group in enumerate(groups):
            if self.pending and group[0].start - self._pending['pieces'][-1].end >= self.silence_seconds:
                updates.extend(self._seal('speech_gap'))
            if self.pending and requires_confirmation:
                prior, current = _span(self._pending['pieces']), _span(group)
                if not _same_audio(prior, current) or _key(prior.text) != _key(current.text):
                    self.sparse_conflicts += 1
                    # An unrelated sparse guess cannot inherit passes or replace a visible draft.
                    if self._pending['published_text'] is not None:
                        updates.extend(self._seal('sparse_conflict'))
                        if _same_audio(prior, current):
                            continue
                    else:
                        self._pending = None
            if not self.pending:
                self._counter += 1
                self._pending = {'id': f'{self._prefix}:{self._counter}', 'pieces': group,
                                 'language': language, 'passes': 1, 'observed_end': end,
                                 'requires_confirmation': requires_confirmation,
                                 'published_text': None, 'revision': 0}
            else:
                if end > self._pending['observed_end']:
                    self._pending['passes'] += 1
                # Re-recognition includes the full pending audio, so corrections replace
                # the whole hypothesis; no fuzzy text deletion or phrase substitution.
                self._pending['pieces'] = group
                self._pending['observed_end'] = end
                self._pending['requires_confirmation'] = requires_confirmation

            if index < len(groups) - 1:
                updates.extend(self._seal('speech_gap'))
            elif (end - group[-1].end >= self.silence_seconds
                  and self._pending['passes'] >= self.stability_passes):
                updates.extend(self._seal('silence'))
            elif end - start >= self.max_buffer_seconds:
                updates.extend(self._seal('buffer_limit'))
            else:
                updates.extend(self._emit(False, 'revision'))
        return updates
