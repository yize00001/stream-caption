"""Sample local WAV files through caption recognition, without translation or networking.

Script similarity flags review candidates; it is not ground-truth alignment or accuracy.
All recognized text stays in the explicitly supplied local output directory.
"""

import argparse
import json
import math
import os
import re
import time
import unicodedata
import wave
from collections import Counter, deque
from dataclasses import asdict
from difflib import SequenceMatcher
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import av
import numpy as np

from stream_caption.__main__ import _transcribe
from stream_caption.latency import DecodeTemperatures
from stream_caption.captions import CaptionAssembler
from stream_caption.quality import sanitize_diagnostic
from stream_caption.settings import load_settings
from faster_whisper import WhisperModel


def normalize(text):
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', text)).casefold()


def excerpt(path, start, seconds):
    """Seek/decode only the selected span; do not copy or alter source media."""
    with av.open(str(path), metadata_errors='replace') as container:
        stream = container.streams.audio[0]
        container.seek(int(start / stream.time_base), stream=stream)
        resampler = av.AudioResampler(format='fltp', layout='mono', rate=16000)
        result = []
        for frame in container.decode(stream):
            for mono in resampler.resample(frame):
                if mono.pts is None:
                    raise RuntimeError('Decoded audio lacks timestamps')
                t = float(mono.pts * mono.time_base)
                samples = mono.to_ndarray().reshape(-1)
                lo = max(0, round((start - t) * 16000))
                hi = min(len(samples), round((start + seconds - t) * 16000))
                if hi > lo:
                    result.append(samples[lo:hi])
                if t + len(samples) / 16000 >= start + seconds:
                    return np.concatenate(result).astype(np.float32) if result else np.empty(0)
        return np.concatenate(result).astype(np.float32) if result else np.empty(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--script', type=Path, required=True)
    parser.add_argument('--script-encoding', default='cp932')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=16)
    parser.add_argument('--fractions', type=float, nargs='+', default=[0, 0.5, 0.85])
    parser.add_argument('--tracks', nargs='+', help='Optional track filename prefixes, e.g. 0 4')
    args = parser.parse_args()
    settings = load_settings()
    if args.seconds < settings.audio.window_seconds:
        parser.error('--seconds must cover at least one audio window')
    if any(not 0 <= f <= 1 for f in args.fractions):
        parser.error('--fractions must be between 0 and 1')
    args.output.mkdir(parents=True, exist_ok=False)
    script = args.script.read_text(encoding=args.script_encoding)
    lines = [normalize(line) for line in script.splitlines() if normalize(line)]
    script_normalized = ''.join(lines)
    paths = {}
    for path in sorted(args.root.rglob('*.wav')):
        if args.tracks and path.name.split('.')[0] not in args.tracks:
            continue
        paths.setdefault((path.name, path.stat().st_size), path)
    if not paths:
        parser.error('No WAV files found')
    model_name = settings.stt.model if settings.stt.model != 'auto' else 'large-v3'
    print(f'Loading cached {model_name} on CUDA; network and translation disabled.', flush=True)
    model = WhisperModel(model_name, device='cuda', compute_type='float16', local_files_only=True)
    counts = Counter()
    observations = []
    timings = []
    step = settings.audio.step_seconds * 16000
    initial = settings.audio.window_seconds // settings.audio.step_seconds
    capacity = math.ceil(max(settings.audio.window_seconds, settings.stt.caption_buffer_seconds)
                         / settings.audio.step_seconds)
    with (args.output / 'windows.jsonl').open('w', encoding='utf-8') as windows:
        for path in paths.values():
            track = path.name.split('.')[0]
            with wave.open(str(path), 'rb') as source:
                duration = source.getnframes() / source.getframerate()
            for fraction in args.fractions:
                start = min(duration - args.seconds, max(0, duration * fraction))
                audio = excerpt(path, start, args.seconds)
                assembler = CaptionAssembler(max_buffer_seconds=capacity * settings.audio.step_seconds,
                    silence_seconds=settings.stt.caption_silence_seconds,
                    stability_passes=settings.stt.caption_stability_passes,
                    min_text_length=settings.audio.min_text_length)
                chunks = deque(maxlen=capacity)
                clip_updates = []
                for end in range(step, len(audio) + 1, step):
                    chunks.append((end - step, audio[end - step:end]))
                    if not assembler.pending:
                        while len(chunks) > initial:
                            chunks.popleft()
                    if len(chunks) < initial:
                        continue
                    window_start = chunks[0][0]
                    window = np.concatenate([chunk for _, chunk in chunks])
                    if float(np.abs(window).mean()) < settings.audio.silence_threshold:
                        clip_updates.extend(assembler.advance(end / 16000))
                        counts['below_volume_windows'] += 1
                    else:
                        before = time.perf_counter()
                        schedule = (DecodeTemperatures(settings.audio.step_seconds, False)
                                    if settings.stt.adaptive_catch_up else None)
                        result = _transcribe(model, window, temperatures=schedule, source_lang='ja',
                            vocab=settings.stt.vocab, beam_size=settings.stt.beam_size,
                            word_timestamps=True,
                            hallucination_silence_seconds=(settings.stt.hallucination_silence_seconds
                                                          if settings.stt.quality_filter else 0))
                        elapsed = (time.perf_counter() - before) * 1000
                        timings.append(elapsed)
                        if schedule:
                            counts['decode_retries'] += schedule.retries
                            counts['retry_deadline_hits'] += schedule.skipped
                        ratio = result.speech_seconds / (len(window) / 16000)
                        requires_confirmation = settings.stt.quality_filter and ratio < settings.stt.min_speech_ratio
                        accepted, decisions = [], []
                        for segment in result.segments:
                            volume = segment.audio_amplitude(window)
                            reason = segment.rejection_reason(settings.stt, amplitude=volume,
                                silence_threshold=settings.audio.silence_threshold, speech_ratio=ratio)
                            if not reason and volume is None:
                                reason = 'invalid_audio_span'
                            decisions.append({'text': segment.text, 'reason': reason or 'passed_quality',
                                              'amplitude': volume})
                            if reason:
                                counts['filtered_' + reason] += 1
                            else:
                                accepted.append(segment)
                        windows.write(json.dumps(sanitize_diagnostic({'track': track,
                            'clip_start_seconds': start, 'window_start_seconds': window_start / 16000,
                            'window_end_seconds': end / 16000, 'stt_ms': elapsed, 'speech_ratio': ratio,
                            'decisions': decisions, **result.diagnostics()}), ensure_ascii=False) + '\n')
                        windows.flush()
                        rejected = [seg for seg in result.segments if seg not in accepted]
                        if rejected:
                            assembler.reject_unpublished(rejected, window_start)
                        clip_updates.extend(assembler.observe(accepted, window_start, end, 'ja',
                                                              requires_confirmation=requires_confirmation))
                        counts['stt_windows'] += 1
                    retain = assembler.retain_from_sample(settings.audio.step_seconds)
                    while len(chunks) > 1 and chunks[0][0] + step <= retain:
                        chunks.popleft()
                # Clip boundaries are synthetic. Do not force-finalize pending content here.
                counts.update(assembler.counters())
                counts['unconfirmed_sparse_discards'] += assembler.discarded_unconfirmed
                counts['rejected_pending_discards'] += assembler.discarded_rejected
                counts['updates'] += len(clip_updates)
                counts['clips'] += 1
                for update in clip_updates:
                    if not update.final:
                        continue
                    text = normalize(update.text)
                    similarity = max((SequenceMatcher(None, text, line, autojunk=False).ratio()
                                      for line in lines), default=0)
                    observations.append({'track': track, 'clip_start_seconds': round(start, 3),
                        **asdict(update), 'script_exact_substring': bool(text and text in script_normalized),
                        'best_script_line_similarity': round(similarity, 3),
                        'review_candidate': bool(text and text not in script_normalized and similarity < 0.5)})
                (args.output / 'captions.json').write_text(
                    json.dumps(observations, ensure_ascii=False, indent=2), encoding='utf-8')
                print(f'track={track} start={start:.1f}s decoded={len(audio)/16000:.1f}s '
                      f'updates={len(clip_updates)} sparse_discards={assembler.discarded_unconfirmed}', flush=True)
    summary = {'mode': 'local_sampled_stt_no_translation', 'model': model_name,
        'counts': dict(counts), 'final_captions': len(observations),
        'review_candidates': sum(x['review_candidate'] for x in observations),
        'stt_mean_ms': round(float(np.mean(timings)), 1) if timings else None,
        'settings': asdict(settings), 'raw_audio_saved': False,
        'accuracy_percentage': None,
        'limitations': ['Script has no timestamp alignment; similarity only prioritizes manual review.',
            'Audio uses FFmpeg mono downmix, which may differ in level from capture channel averaging.',
            'Synthetic clip boundaries and no translation/capture queue differ from live playback.',
            'Repeated recognition is not independent proof that words were spoken.']}
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k != 'settings'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
