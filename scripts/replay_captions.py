"""Replay stabilized STT diagnostics locally, without audio, models or providers."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from stream_caption.audio import SAMPLE_RATE
from stream_caption.captions import CaptionAssembler
from stream_caption.quality import SpeechSegment, SpeechWord
from stream_caption.language import needs_confirmation, route_caption, suspect_tail
from stream_caption.settings import Settings


def assemble(records, *, legacy_slow_reset=False, preferred_languages=None):
    settings = Settings()
    assembler = CaptionAssembler(
        max_buffer_seconds=settings.stt.caption_buffer_seconds,
        silence_seconds=settings.stt.caption_silence_seconds,
        stability_passes=settings.stt.caption_stability_passes,
        min_text_length=settings.audio.min_text_length,
    )
    routing = preferred_languages
    updates = []
    counts = Counter()
    for row in records:
        event = row['event']
        if event == 'audio_gap':
            assembler.clear()
        elif event == 'audio_window' and row.get('status', 'below_volume') == 'below_volume':
            updates.extend(assembler.advance(row['window_end_sample'] / SAMPLE_RATE))
        elif event == 'stt':
            if row.get('status') == 'obsolete':
                assembler.clear()
                continue
            if row.get('status') == 'too_long':
                continue
            slow = row.get('status') == 'slow_stt' or (row.get('stt_ms') or 0) > 5000
            if slow and legacy_slow_reset:
                assembler.clear()
                continue
            if routing is None:
                routing = row.get('preferred_languages', [])
            accepted, rejected = [], []
            segments = row.get('segments', [])
            counts['input_stt_windows'] += 1
            if any(seg.get('words') for seg in segments):
                counts['windows_with_word_timestamps'] += 1
            volumes = row.get('segment_amplitudes', [None] * len(segments))
            for data, volume in zip(segments, volumes, strict=True):
                words = tuple(SpeechWord(**word) for word in (data.get('words') or ()))
                seg = SpeechSegment(**{**data, 'words': words})
                reason = seg.rejection_reason(settings.stt, amplitude=volume,
                    silence_threshold=settings.audio.silence_threshold,
                    speech_ratio=row.get('speech_ratio'))
                if not reason and suspect_tail(routing, accepted, seg):
                    reason = 'uncertain_foreign_tail'
                if reason or ('segment_amplitudes' in row and volume is None):
                    counts[reason or 'invalid_audio_span'] += 1
                    rejected.append(seg)
                else:
                    accepted.append(seg)
            if len(''.join(seg.text for seg in accepted).strip()) > 200:
                continue
            start = row['window_start_sample']
            if rejected:
                assembler.reject_unpublished(rejected, start)
            language = row['language']
            confirm = row.get('requires_confirmation', False)
            if preferred_languages is not None or 'sparse_confirmation' in row:
                check = needs_confirmation(
                    routing, language, row.get('language_probability'), accepted)
                confirm = row.get('sparse_confirmation', confirm) or check
                counts['language_checks'] += int(check)
            batch = assembler.observe(accepted, start, row['window_end_sample'], language,
                                      requires_confirmation=confirm)
            if slow:
                counts['slow_finals'] += sum(u.final for u in batch)
            updates.extend(batch)
    counts.update(assembler.counters())
    return [route_caption(u, routing or []) for u in updates], counts


def overlaps(texts):
    keys = [re.sub(r'[\s。！？!?,、.…～]+', '', text) for text in texts]
    return sum(any(x[-n:] == y[:n] for n in range(4, min(len(x), len(y)) + 1))
               for x, y in zip(keys, keys[1:]))


def replay(records, *, legacy_slow_reset=False):
    updates, counts = assemble(records, legacy_slow_reset=legacy_slow_reset)
    windows = counts.pop('input_stt_windows', 0)
    word_windows = counts.pop('windows_with_word_timestamps', 0)
    finals = [u.text for u in updates if u.final]
    latest = {update.caption_id: update for update in updates}
    return {
        'input_stt_windows': windows,
        'windows_with_word_timestamps': word_windows,
        'segment_only_windows': windows - word_windows,
        'updates': len(updates),
        'unique_caption_ids': len(latest),
        'finalized_captions': sum(update.final for update in latest.values()),
        'revisions_to_existing_caption': len(updates) - len(latest),
        'update_reasons': dict(Counter(update.reason for update in updates)),
        'adjacent_overlaps': overlaps(finals),
        'decisions': dict(counts),
        'is_accuracy_evaluation': False,
        'notes': [
            'Old rolling windows do not contain the longer audio used by live stabilization.',
            'window_shift events seal text to avoid losing coverage during replay.',
            'Uses default settings and recorded timestamps. Adjacent text overlaps can be genuine repetitions.',
            'This validates state transitions, not recognition quality or API cost savings.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('diagnostics', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--legacy-slow-reset', action='store_true',
                        help='Simulate the former reset on recognition over five seconds.')
    args = parser.parse_args()
    with args.diagnostics.open(encoding='utf-8-sig') as file:
        summary = replay((json.loads(line) for line in file if line.strip()),
                         legacy_slow_reset=args.legacy_slow_reset)
    summary['input_file'] = str(args.diagnostics.resolve())
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
