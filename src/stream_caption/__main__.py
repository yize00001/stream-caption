"""
stream-caption entry point.
Captures system audio via WASAPI Loopback, transcribes Japanese speech with
faster-whisper, translates to Traditional Chinese with SakuraLLM, and
displays results in a floating tkinter overlay.

Usage: uv run stream-caption
"""

import contextlib
import json
import math
import os
import queue
import threading
import time
import uuid
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import numpy as np
from pynput import keyboard as _kb


def _find_cuda_bin() -> str | None:
    for env_var in ("CUDA_PATH", "CUDA_HOME"):
        p = os.environ.get(env_var)
        if p:
            bin_dir = Path(p) / "bin"
            if bin_dir.exists():
                return str(bin_dir)

    toolkit_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if toolkit_root.exists():
        for v in sorted(toolkit_root.iterdir(), reverse=True):
            bin_dir = v / "bin"
            if bin_dir.exists():
                return str(bin_dir)

    return None


_cuda_bin = _find_cuda_bin()
if _cuda_bin:
    os.add_dll_directory(_cuda_bin)

import soundcard as sc
from faster_whisper import WhisperModel
from PIL import Image, ImageDraw
import pystray

from stream_caption.language import needs_confirmation, route_caption, suspect_tail
from stream_caption.retention import prune_logs
from stream_caption.settings import SettingsError, load_settings
from stream_caption.audio import SAMPLE_RATE, PauseState, drain_audio, recording
from stream_caption.latency import DecodeTemperatures, GpuSampler
from stream_caption.overlay import PENDING_TEXT, SubtitleOverlay
from stream_caption.quality import (
    SpeechSegment, SpeechWord, Transcription, SegmentHistory, TranslationContext, sanitize_diagnostic,
)
from stream_caption.captions import CaptionAssembler, CaptionUpdate
from stream_caption.translation_tasks import TranslationJob, TranslationQueue, translation_runner

def _is_model_cached(model_name: str) -> bool:
    safe = model_name.replace("/", "--")
    cache = Path.home() / ".cache" / "huggingface" / "hub" / f"models--Systran--faster-whisper-{safe}"
    return cache.exists()


_MODEL_SIZES = {
    "large-v3": "~3GB", "large-v2": "~3GB",
    "medium": "~1.5GB", "small": "~500MB", "base": "~150MB", "tiny": "~75MB",
}


def _detect_best_model() -> str:
    """Pick model based on available GPU VRAM. Falls back to medium for CPU."""
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            vram_mb = int(result.stdout.strip().splitlines()[0])
            if vram_mb >= 4000:
                return "large-v3"
            elif vram_mb >= 2000:
                return "medium"
            else:
                return "small"
    except Exception:
        pass
    return "medium"  # no GPU or nvidia-smi not found


def _load_model(model_name: str = "large-v3", tray_ref: list | None = None) -> WhisperModel:
    first_run = not _is_model_cached(model_name)
    size_hint = _MODEL_SIZES.get(model_name, "")
    if first_run:
        print("=" * 55)
        print(f"  First run: downloading {model_name} ({size_hint})")
        print("  This may take several minutes — please wait...")
        print("=" * 55)
        if tray_ref and tray_ref[0]:
            tray_ref[0].title = "stream-caption (downloading model...)"
    for device, compute in [("cuda", "float16"), ("cpu", "int8")]:
        try:
            print(f"Loading faster-whisper {model_name} ({device.upper()})...")
            start = time.time()
            model = WhisperModel(model_name, device=device, compute_type=compute)
            elapsed = time.time() - start
            print(f"")
            print(f"  ✓ Model loaded ({device.upper()}, {elapsed:.1f}s)")
            print(f"")
            if tray_ref and tray_ref[0]:
                tray_ref[0].title = "stream-caption"
            return model
        except Exception as e:
            if device == "cpu":
                raise
            print(f"CUDA unavailable ({e}), falling back to CPU...")
            print("")
            print("  ⚠️  WARNING: No compatible GPU found — running in CPU mode")
            print("      STT will take 20–30s per segment, not suitable for live use.")
            print("      For real-time use, an NVIDIA GPU with ≥4GB VRAM is required.")
            print("")


def _warm_up_model(model, beam_size):
    """Exercise lazy inference before opening capture; ignore synthetic output.

    VAD must be disabled: otherwise silence bypasses the decoder and CUDA's
    first-inference cost is still paid by the first real utterance.
    """
    start = time.perf_counter()
    segments, _ = model.transcribe(
        np.zeros(SAMPLE_RATE * 4, dtype=np.float32), language='ja',
        beam_size=beam_size, vad_filter=False, word_timestamps=True,
        condition_on_previous_text=False, temperature=0.0, max_new_tokens=8,
    )
    for _ in segments:
        pass  # faster-whisper executes inference while consuming this generator.
    return (time.perf_counter() - start) * 1000


def _effective_beam_size(configured, catch_up):
    return min(configured, 2) if catch_up else configured


def _transcribe(
    model: WhisperModel,
    audio: np.ndarray,
    source_lang: str = "auto",
    prev_text: str = "",
    vocab: list[str] | None = None,
    beam_size: int = 5,
    use_previous_text: bool = False,
    word_timestamps: bool = False,
    hallucination_silence_seconds: float = 1.0,
    catch_up: bool = False,
    temperatures: DecodeTemperatures | None = None,
) -> Transcription:
    """Retain segment timestamps and quality signals for filtering and diagnosis."""
    whisper_lang = None if source_lang == "auto" else source_lang.lower().split("-")[0]
    # Hotwords are hints, not a guarantee against hallucinations.
    hotwords = " ".join(vocab) if vocab else None
    prompt = (prev_text or None) if use_previous_text else None
    decode_options = {}
    if temperatures is not None:
        decode_options['temperature'] = temperatures
    elif catch_up:
        decode_options['temperature'] = 0.0
    segments, info = model.transcribe(
        audio,
        language=whisper_lang,
        beam_size=_effective_beam_size(beam_size, catch_up),
        **decode_options,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        initial_prompt=prompt,
        condition_on_previous_text=use_previous_text,
        word_timestamps=word_timestamps,
        hallucination_silence_threshold=(hallucination_silence_seconds
                                        if word_timestamps and hallucination_silence_seconds > 0
                                        else None),
        hotwords=hotwords,
        no_repeat_ngram_size=3,
        compression_ratio_threshold=1.8,
        log_prob_threshold=-0.8,
        no_speech_threshold=0.7,
    )
    return Transcription(
        tuple(SpeechSegment(seg.text, seg.start, seg.end, seg.avg_logprob,
                            seg.no_speech_prob, seg.compression_ratio,
                            tuple(SpeechWord(word.word, word.start, word.end, word.probability)
                                  for word in (getattr(seg, 'words', None) or ()))) for seg in segments),
        info.language, info.language_probability, info.duration_after_vad,
    )


_diagnostic_lock = threading.Lock()


def _diagnose(file, **record):
    if file is None:
        return
    with _diagnostic_lock:
        file.write(json.dumps(sanitize_diagnostic({"time": datetime.now().isoformat(), **record}),
                              ensure_ascii=False, allow_nan=False) + "\n")
        file.flush()


def _pipeline(settings, overlay, stop_evt: threading.Event, pause_evt: PauseState, tray_ref: list | None = None) -> None:
    from stream_caption.translator import translate_detailed

    audio_cfg = settings.audio
    sample_rate = 16000
    max_chunks = audio_cfg.window_seconds // audio_cfg.step_seconds
    stabilize = settings.stt.stabilize_captions
    buffer_chunks = (math.ceil(max(audio_cfg.window_seconds, settings.stt.caption_buffer_seconds)
                               / audio_cfg.step_seconds) if stabilize else max_chunks)

    speaker = sc.default_speaker()
    if audio_cfg.device:
        match = next(
            (s for s in sc.all_speakers() if audio_cfg.device.lower() in s.name.lower()),
            None,
        )
        if match:
            speaker = match
        else:
            print(f"[WARN] Audio device '{audio_cfg.device}' not found, using system default: {speaker.name}")
    print(f"Using speaker loopback: {speaker.name}")
    if _cuda_bin:
        print(f"CUDA bin: {_cuda_bin}")

    log_path = None
    diagnostics_path = None
    if settings.log.enabled or settings.log.diagnostics_enabled:
        log_dir = Path(__file__).parent.parent.parent / "logs"
        log_dir.mkdir(exist_ok=True)
        prune_logs(log_dir, settings.log.retention_days, settings.log.archive_mib)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        if settings.log.enabled:
            log_path = log_dir / f"{stamp}.log"
        if settings.log.diagnostics_enabled:
            diagnostics_path = log_dir / f"{stamp}.diagnostics.jsonl"

    # One extra window of headroom for transient decoding spikes. No prefill.
    audio_q = queue.Queue(maxsize=max_chunks * 3)

    # Open capture only once the model is ready, so startup cannot queue old audio.
    model_name = settings.stt.model
    if model_name == "auto":
        model_name = _detect_best_model()
        print(f"[INFO] Auto-detected model: {model_name}")
    model = _load_model(model_name=model_name, tray_ref=tray_ref)
    if stop_evt.is_set():
        return
    print("[INFO] Warming up recognizer before audio capture...")
    warmup_ms = _warm_up_model(model, settings.stt.beam_size)
    if stop_evt.is_set():
        return
    print(f"[INFO] Recognizer ready (warm-up {warmup_ms:.0f}ms)")

    with contextlib.ExitStack() as resources:
        log_file = resources.enter_context(open(log_path, "w", encoding="utf-8")) if log_path else None
        diagnostics_file = (resources.enter_context(open(diagnostics_path, "w", encoding="utf-8"))
                            if diagnostics_path else None)
        gpu = None
        if diagnostics_file is not None and getattr(getattr(model, 'model', None), 'device', None) == 'cuda':
            gpu = GpuSampler()
            resources.callback(gpu.close)
        mic = resources.enter_context(sc.get_microphone(speaker.id, include_loopback=True).recorder(
            samplerate=sample_rate))
        with recording(mic, audio_q, pause_evt, audio_cfg.step_seconds) as rec_thread:
            src = settings.translation.source_lang
            tgt = settings.translation.target_lang
            print(f"Translation: {src} → {tgt}")
            if log_path:
                print(f"Logging to: {log_path}")
            else:
                print("Logging disabled")
            if diagnostics_path:
                print(f"Diagnostics: {diagnostics_path}")
            print("Listening... Right-click tray icon to Pause or Quit.\n")

            generation = pause_evt.snapshot()[1]
            prev_src = ""
            context = TranslationContext(settings.translation)
            history = SegmentHistory()
            last_audio_end = None
            audio_chunks = deque(maxlen=buffer_chunks)
            assembler = CaptionAssembler(
                max_buffer_seconds=buffer_chunks * audio_cfg.step_seconds,
                silence_seconds=settings.stt.caption_silence_seconds,
                stability_passes=settings.stt.caption_stability_passes,
                min_text_length=audio_cfg.min_text_length,
            )
            first_caption_shown = False
            waiting_counts = Counter()
            last_caption_end = 0
            totals = Counter()

            def valid(job):
                return not stop_evt.is_set() and pause_evt.accepts(job.generation)

            def options(job):
                language = job.update.language
                source, target = job.context.get(language, job.captured_at)
                return dict(source_lang=language, target_lang=tgt,
                            context_source=source, context_target=target,
                            model_type=settings.translation.model_type,
                            glossary_id=settings.translation.glossary_id,
                            topic_context=settings.translation.topic_context)

            def deliver(job, translation, started, reused):
                update = job.update
                now = time.monotonic()
                queue_ms = max(0, (started or now) - job.submitted) * 1000
                tl_ms = (now - started) * 1000 if started else 0
                if update.final:
                    totals['final'] += 1
                    if translation.text:
                        job.context.add(update.text, translation.text, update.language, job.captured_at)
                    else:
                        totals['missing'] += 1
                totals[translation.status] += 1
                _diagnose(diagnostics_file, event="translation", status=translation.status,
                          source_text=update.text, translated_text=translation.text,
                          source_lang=update.language, target_lang=tgt,
                          window_start_sample=job.window_start, window_end_sample=job.window_end,
                          caption_id=update.caption_id, revision=update.revision,
                          final=update.final, caption_reason=update.reason, cache_reused=reused,
                          backend=translation.backend, errors=translation.errors,
                          stt_ms=job.stt_ms, translation_ms=tl_ms, queue_ms=queue_ms,
                          latest_chunk_age_ms=(now - job.captured_at) * 1000, totals=dict(totals))
                if not valid(job):
                    return
                target = translation.text or "[翻譯暫時不可用]"
                overlay.upsert(update.caption_id, update.text, target, final=update.final)
                line = (f"[TL {tl_ms:.0f}ms queue={queue_ms:.0f}ms][{translation.backend}]"
                        f"[{translation.status}][caption {update.caption_id}] {target}")
                print(line)
                if log_file:
                    log_file.write(f"{job.source_line}\n{line}\n\n")
                    log_file.flush()
                if update.final and (not translation.text or totals['final'] % 20 == 0):
                    print(f"[TL stats] final={totals['final']} missing={totals['missing']}")

            translations = TranslationQueue(translation_runner, translate_detailed, options,
                                            deliver, valid, settings.translation.timeout_seconds)
            resources.callback(overlay.cancel_pending)
            resources.callback(translations.close)

            def report_waiting(reason, amplitude):
                waiting_counts[reason] += 1
                count = sum(waiting_counts.values())
                if first_caption_shown and chunk.end_sample - last_caption_end < sample_rate * 10:
                    return
                if count == 1 or count % 5 == 0:
                    counts = ', '.join(f"{key}={value}" for key, value in waiting_counts.items())
                    label = 'No new caption' if first_caption_shown else 'Waiting for first caption'
                    print(f"[LISTEN] {label}: captured={chunk.end_sample / sample_rate:.0f}s "
                          f"volume={amplitude:.4f} threshold={audio_cfg.silence_threshold:.4f} "
                          f"last={reason} ({counts})")

            def report_unconfirmed_discard(previous_count):
                count = assembler.discarded_unconfirmed - previous_count
                if count:
                    print(f"[FILTER] unconfirmed_hypothesis count={count}")
                    _diagnose(diagnostics_file, event="caption_discard",
                              reason="unconfirmed_hypothesis", count=count)

            preferred = settings.translation.preferred_languages if src == "auto" else []

            def publish(updates, chunk, window_start, stt_ms):
                nonlocal prev_src, first_caption_shown, last_caption_end
                for update in updates:
                    update = route_caption(update, preferred)
                    if stop_evt.is_set() or not pause_evt.accepts(generation):
                        return
                    label = f"[caption {update.caption_id} rev={update.revision} final={update.final}]"
                    line = f"[STT {stt_ms:.0f}ms][{update.language}]{label} {update.text}"
                    print(line)
                    job = TranslationJob(update, chunk.captured_at, window_start, chunk.end_sample,
                                         stt_ms, line, generation, time.monotonic(), context)
                    translations.submit(job, lambda u=update: overlay.upsert(
                        u.caption_id, u.text, PENDING_TEXT, final=u.final))
                    prev_src = update.text
                    first_caption_shown = True
                    last_caption_end = chunk.end_sample

            def trim_sealed_audio():
                retain_from = assembler.retain_from_sample(audio_cfg.step_seconds)
                while len(audio_chunks) > 1 and audio_chunks[0].end_sample <= retain_from:
                    audio_chunks.popleft()

            while not stop_evt.is_set():
                if not translations.worker.is_alive():
                    raise RuntimeError("Translation dispatcher stopped")
                if not rec_thread.is_alive():
                    raise RuntimeError("Audio record thread died, triggering watchdog restart")

                paused, current_generation = pause_evt.snapshot()
                if current_generation != generation:
                    generation = current_generation
                    audio_chunks.clear()
                    drain_audio(audio_q)
                    prev_src = ""
                    translations.reset(context.clear)
                    overlay.cancel_pending()
                    history.clear()
                    assembler.clear()
                    last_audio_end = None
                if paused:
                    stop_evt.wait(0.1)
                    continue

                try:
                    chunk = audio_q.get(timeout=0.2)
                except queue.Empty:
                    continue

                if stop_evt.is_set():
                    break
                if chunk.generation != generation or not pause_evt.accepts(generation):
                    continue
                if last_audio_end is not None and chunk.start_sample != last_audio_end:
                    gap_seconds = (chunk.start_sample - last_audio_end) / sample_rate
                    print(f"[WARN] Audio gap {gap_seconds:.1f}s; starting fresh audio context")
                    audio_chunks.clear()
                    kept, discarded = translations.audio_gap()
                    # Pre-gap finals retain their own context until they complete.
                    context = TranslationContext(settings.translation)
                    history.clear()
                    assembler.clear()
                    prev_src = ""
                    _diagnose(diagnostics_file, event="audio_gap",
                              previous_end=last_audio_end, next_start=chunk.start_sample,
                              retained_finals=kept, cancelled_drafts=discarded,
                              gap_seconds=gap_seconds)
                last_audio_end = chunk.end_sample
                audio_chunks.append(chunk)
                if stabilize and not assembler.pending:
                    while len(audio_chunks) > max_chunks:
                        audio_chunks.popleft()
                if len(audio_chunks) < max_chunks:
                    continue

                window = np.concatenate([item.audio for item in audio_chunks])
                amplitude = float(np.abs(window).mean())
                if amplitude < audio_cfg.silence_threshold:
                    _diagnose(diagnostics_file, event="audio_window", status="below_volume",
                              amplitude=amplitude, window_start_sample=audio_chunks[0].start_sample,
                              window_end_sample=chunk.end_sample)
                    if stabilize:
                        discarded_before = assembler.discarded_unconfirmed
                        publish(assembler.advance(chunk.end_sample / sample_rate), chunk,
                                audio_chunks[0].start_sample, 0)
                        report_unconfirmed_discard(discarded_before)
                        trim_sealed_audio()
                    report_waiting("below_volume", amplitude)
                    continue

                queued_chunks = audio_q.qsize()
                adaptive = settings.stt.adaptive_catch_up
                catch_up = adaptive and queued_chunks >= 1
                temperatures = DecodeTemperatures(audio_cfg.step_seconds, catch_up) if adaptive else None
                capture_age_ms = max(0, (time.monotonic() - chunk.captured_at) * 1000)
                t0 = time.perf_counter()
                transcription = _transcribe(
                    model, window,
                    source_lang=src,
                    prev_text=prev_src if settings.stt.use_previous_text else "",
                    vocab=settings.stt.vocab,
                    beam_size=settings.stt.beam_size, catch_up=catch_up, temperatures=temperatures,
                    use_previous_text=settings.stt.use_previous_text,
                    word_timestamps=stabilize or (settings.stt.quality_filter
                                                  and settings.stt.hallucination_silence_seconds > 0),
                    hallucination_silence_seconds=(settings.stt.hallucination_silence_seconds
                                                  if settings.stt.quality_filter else 0),
                )
                stt_ms = (time.perf_counter() - t0) * 1000
                window_start = audio_chunks[0].start_sample
                speech_ratio = transcription.speech_seconds / (len(window) / sample_rate)
                requires_confirmation = (settings.stt.quality_filter
                                         and speech_ratio < settings.stt.min_speech_ratio)
                quality_segments = []
                rejected_segments = []
                decisions = []
                segment_amplitudes = []
                for segment in transcription.segments:
                    segment_amplitude = segment.audio_amplitude(window)
                    segment_amplitudes.append(segment_amplitude)
                    reason = segment.rejection_reason(
                        settings.stt, amplitude=segment_amplitude,
                        silence_threshold=audio_cfg.silence_threshold,
                        speech_ratio=speech_ratio)
                    if not reason and segment_amplitude is None:
                        reason = "invalid_audio_span"
                    if not reason and suspect_tail(preferred, quality_segments, segment):
                        reason = "uncertain_foreign_tail"
                    decisions.append(reason or "passed_quality")
                    if not reason:
                        quality_segments.append(segment)
                    else:
                        rejected_segments.append(segment)
                        print(f"[FILTER] {reason} logprob={segment.avg_logprob:.4f} "
                              f"no_speech={segment.no_speech_prob:.4f} "
                              f"amplitude={segment_amplitude} speech_ratio={speech_ratio:.4f} "
                              f"text={segment.text!r}")
                fresh = (quality_segments if stabilize
                         else history.select(quality_segments, window_start))
                src_text = "".join(segment.text for segment in fresh).strip()
                effective_src = transcription.language if src == "auto" else src
                language_check = needs_confirmation(
                    preferred, effective_src, transcription.language_probability, fresh)
                sparse_check = requires_confirmation
                requires_confirmation = sparse_check or language_check
                status = "accepted"
                if stop_evt.is_set() or not pause_evt.accepts(generation):
                    status = "obsolete"
                elif not quality_segments:
                    status = "no_accepted_speech"
                elif not fresh:
                    status = "overlapping_duplicate"
                elif not stabilize and len(src_text) < audio_cfg.min_text_length:
                    status = "too_short"
                elif len(src_text) > 200:
                    status = "too_long"
                if transcription.segments:
                    scores = ', '.join(
                        f"{index}:lp={segment.avg_logprob:.4f}/ns={segment.no_speech_prob:.4f}"
                        f"/vol={volume:.4f}/{decision}"
                        if volume is not None else f"{index}:{decision}"
                        for index, (segment, volume, decision) in enumerate(
                            zip(transcription.segments, segment_amplitudes, decisions)))
                    print(f"[STT-Q] window={window_start}:{chunk.end_sample} "
                          f"speech_ratio={speech_ratio:.4f} confirm={requires_confirmation and stabilize} {scores}")
                _diagnose(diagnostics_file, event="stt", status=status,
                          window_start_sample=window_start, window_end_sample=chunk.end_sample,
                          stt_ms=stt_ms, slow_stt=stt_ms > 5000,
                          queued_chunks=queued_chunks, queue_capacity=audio_q.maxsize,
                          capture_age_ms=capture_age_ms, catch_up=catch_up,
                          decode_groups=temperatures.groups if temperatures else None,
                          decode_retries=temperatures.retries if temperatures else None,
                          retry_deadline_hits=temperatures.skipped if temperatures else None,
                          gpu=gpu.snapshot() if gpu else None,
                          effective_beam_size=_effective_beam_size(settings.stt.beam_size, catch_up),
                          decisions=decisions, selected_text=src_text,
                          amplitude=amplitude,
                          segment_amplitudes=segment_amplitudes,
                          speech_ratio=speech_ratio,
                          requires_confirmation=requires_confirmation and stabilize,
                          preferred_languages=preferred,
                          sparse_confirmation=sparse_check and stabilize,
                          language_confirmation=language_check and stabilize,
                          **transcription.diagnostics())
                report_waiting(status, amplitude)
                if stt_ms > 5000 and status != "obsolete":
                    # The capture queue is bounded and already drops its oldest chunk
                    # on overflow. Reset only on actual discontinuities, not latency.
                    print(f"[WARN] STT took {stt_ms:.0f}ms; processing buffered audio")
                if status not in ("accepted", "no_accepted_speech"):
                    continue
                if stabilize:
                    if rejected_segments and assembler.reject_unpublished(rejected_segments, window_start):
                        print("[FILTER] rejected_pending_hypothesis")
                        _diagnose(diagnostics_file, event="caption_discard",
                                  reason="rejected_pending_hypothesis", count=1)
                    discarded_before = assembler.discarded_unconfirmed
                    updates = assembler.observe(quality_segments, window_start,
                                                chunk.end_sample, effective_src,
                                                requires_confirmation=requires_confirmation)
                    report_unconfirmed_discard(discarded_before)
                    _diagnose(diagnostics_file, event="caption_assembly",
                              pending=assembler.pending, update_count=len(updates),
                              counters=assembler.counters(),
                              window_start_sample=window_start, window_end_sample=chunk.end_sample)
                    publish(updates, chunk, window_start, stt_ms)
                    trim_sealed_audio()
                elif status == "accepted":
                    publish([CaptionUpdate(uuid.uuid4().hex, src_text, effective_src, True, 1, "legacy")],
                            chunk, window_start, stt_ms)
                    if not stop_evt.is_set() and pause_evt.accepts(generation):
                        history.commit(fresh, window_start)


def _create_tray_icon(state: str = "active") -> Image.Image:
    colors = {
        "active": ("#FFD700", "#87CEEB"),
        "paused": ("#555555", "#555555"),
        "error":  ("#FF4444", "#FF4444"),
    }
    c1, c2 = colors.get(state, colors["active"])
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([2, 2, 62, 62], radius=12, fill="#1a1a1a")
    draw.rounded_rectangle([10, 18, 54, 28], radius=3, fill=c1)
    draw.rounded_rectangle([10, 34, 44, 44], radius=3, fill=c2)
    return img


def _pipeline_watchdog(settings, overlay, stop_evt: threading.Event, pause_evt: PauseState, tray_ref: list) -> None:
    """Restart pipeline thread if it crashes, update tray tooltip to reflect state."""
    while not stop_evt.is_set():
        t = threading.Thread(
            target=_pipeline,
            args=(settings, overlay, stop_evt, pause_evt, tray_ref),
            daemon=True,
        )
        t.start()
        t.join()  # wait until pipeline exits (normal or crash)

        if stop_evt.is_set():
            break

        print("[WARN] Pipeline stopped unexpectedly, restarting in 3s...")
        if tray_ref[0]:
            tray_ref[0].icon = _create_tray_icon("error")
            tray_ref[0].title = "stream-caption (restarting...)"
        if stop_evt.wait(3):
            break
        if tray_ref[0] and not pause_evt.is_set():
            tray_ref[0].icon = _create_tray_icon("active")
            tray_ref[0].title = "stream-caption"


def main():
    try:
        settings = load_settings()
    except SettingsError as exc:
        raise SystemExit(f"Settings error: {exc}") from exc
    overlay = SubtitleOverlay(settings.overlay)
    overlay.start()

    stop_evt = threading.Event()
    pause_evt = PauseState()
    tray_ref: list = [None]

    watchdog = threading.Thread(
        target=_pipeline_watchdog,
        args=(settings, overlay, stop_evt, pause_evt, tray_ref),
        daemon=True,
    )
    watchdog.start()

    def on_quit(icon, item):
        stop_evt.set()
        icon.stop()

    def on_toggle_pause(icon, item):
        if pause_evt.is_set():
            pause_evt.clear()
            icon.icon = _create_tray_icon("active")
            icon.title = "stream-caption"
        else:
            pause_evt.set()
            icon.icon = _create_tray_icon("paused")
            icon.title = "stream-caption (paused)"

    def pause_label(item):
        return "Resume" if pause_evt.is_set() else "Pause"

    menu = pystray.Menu(
        pystray.MenuItem(pause_label, on_toggle_pause),
        pystray.MenuItem(
            "Auto-hide subtitles",
            lambda icon, item: overlay.toggle_auto_hide(),
            checked=lambda item: overlay.auto_hide_enabled,
        ),
        pystray.MenuItem("Quit", on_quit),
    )

    hotkey_str = settings.hotkey.toggle
    listener = None
    try:
        hotkey = _kb.HotKey(
            _kb.HotKey.parse(hotkey_str),
            overlay.toggle,
        )

        def _on_press(key):
            try:
                hotkey.press(listener.canonical(key))
            except Exception:
                pass

        def _on_release(key):
            try:
                hotkey.release(listener.canonical(key))
            except Exception:
                pass

        listener = _kb.Listener(on_press=_on_press, on_release=_on_release)
        listener.daemon = True
        listener.start()
        print(f"Hotkey: {hotkey_str} — toggle overlay visibility")
    except Exception as e:
        print(f"[WARN] Could not register hotkey '{hotkey_str}': {e}")

    tray = pystray.Icon("stream-caption", _create_tray_icon(), "stream-caption", menu)
    tray_ref[0] = tray
    print("Subtitle overlay started. Right-click the tray icon to Pause or Quit.\n")
    try:
        tray.run()
    finally:
        stop_evt.set()
        if listener is not None:
            listener.stop()
        # Let the pipeline join its reader and close the recorder before exit.
        watchdog.join()


if __name__ == "__main__":
    main()
