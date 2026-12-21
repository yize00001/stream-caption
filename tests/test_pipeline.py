"""Exercise pipeline boundaries without opening devices, loading models or calling APIs."""

import sys
import json
import tempfile
import threading
import types
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from stream_caption import __main__ as app
from stream_caption.audio import AudioChunk, PauseState, SAMPLE_RATE
from stream_caption.settings import Settings, SettingsError
from stream_caption.quality import SpeechSegment, SpeechWord, Transcription
from stream_caption.translation_tasks import TranslationRunner


class FakeMic:
    def __init__(self):
        self.closed = False
        self.active = False
        self.closed_while_active = False
        self.tick = threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed_while_active = self.active
        self.closed = True

    def record(self, numframes):
        if self.closed:
            raise AssertionError('read after recorder closed')
        self.active = True
        try:
            self.tick.wait(0.025)
            return np.ones((numframes, 2), dtype=np.float32)
        finally:
            self.active = False


class PipelineTests(unittest.TestCase):
    def run_pipeline(self, transcribe, translate, overlay=None, pause=None, stop_after=1,
                     configure=None, recording_factory=None, warmup=None, stop_on_source=False):
        settings = Settings()
        settings.audio.window_seconds = 2
        settings.audio.step_seconds = 1
        settings.stt.model = 'small'
        settings.stt.stabilize_captions = False  # Existing lifecycle tests exercise legacy mode.
        if configure:
            configure(settings)
        stop = threading.Event()
        pause = pause or PauseState()
        mic = FakeMic()
        overlay = overlay or Mock()
        def on_upsert(cid, source, target, **kwargs):
            if target == '[翻譯中]':
                overlay.pending(cid, source, target, **kwargs)
                if stop_on_source and overlay.pending.call_count >= stop_after:
                    stop.set()
                return
            overlay.translated(cid, source, target, **kwargs)
            if not settings.stt.stabilize_captions:
                overlay.completed(source, target)
            if not stop_on_source and overlay.translated.call_count >= stop_after:
                stop.set()

        overlay.upsert.side_effect = on_upsert
        translator = types.ModuleType('stream_caption.translator')
        def detailed(*args, **kwargs):
            text = translate(*args, **kwargs)
            return types.SimpleNamespace(text=text, backend='fake',
                                         status='ok' if text else 'unavailable', errors=())

        def recognize(model, audio, **kwargs):
            result = transcribe(model, audio, **kwargs)
            if isinstance(result, Transcription):
                return result
            text, language = result
            return Transcription((SpeechSegment(text, 0, len(audio) / SAMPLE_RATE,
                                                 -0.1, 0.01, 1.0),), language, 0.99, 2.0)

        translator.translate_detailed = detailed
        timer = threading.Timer(3, stop.set)
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {'stream_caption.translator': translator}))
            stack.enter_context(patch.object(app.sc, 'default_speaker', return_value=types.SimpleNamespace(id='fake', name='fake')))
            stack.enter_context(patch.object(app.sc, 'get_microphone', return_value=types.SimpleNamespace(recorder=lambda **kwargs: mic)))
            stack.enter_context(patch.object(app, '_load_model', return_value=object()))
            stack.enter_context(patch.object(app, '_warm_up_model', side_effect=warmup, return_value=0))
            stack.enter_context(patch.object(app, 'translation_runner', TranslationRunner()))
            stack.enter_context(patch.object(app, '_transcribe', side_effect=recognize))
            if recording_factory:
                stack.enter_context(patch.object(app, 'recording', recording_factory))
            timer.start()
            try:
                app._pipeline(settings, overlay, stop, pause)
            finally:
                stop.set()
                timer.cancel()
                timer.join()
                self.assertTrue(mic.closed)
                self.assertFalse(mic.closed_while_active)
                self.assertFalse(any(t.name == 'audio-record' and t.is_alive() for t in threading.enumerate()))
        return overlay

    def test_slow_recognition_keeps_valid_result_and_already_queued_audio(self):
        @contextmanager
        def scripted(mic, audio_q, pause, step):
            for i in range(4):
                audio_q.put_nowait(AudioChunk(0, i * SAMPLE_RATE, np.ones(SAMPLE_RATE), float(i)))
            yield types.SimpleNamespace(is_alive=lambda: True)

        transcribe = Mock(side_effect=[('first part', 'en'), ('first part completed', 'en'),
                                       ('next sentence', 'en')])
        def configure(settings):
            settings.stt.stabilize_captions = True
            settings.stt.caption_buffer_seconds = 3
            settings.stt.caption_stability_passes = 1

        clock = types.SimpleNamespace(monotonic=app.time.monotonic,
                                      perf_counter=Mock(side_effect=[0, .4, 1, 7.1, 8, 8.5]))
        with patch.object(app, 'time', clock):
            overlay = self.run_pipeline(transcribe, lambda text, **kwargs: text,
                                        stop_after=3, configure=configure, recording_factory=scripted,
                                        stop_on_source=True)
        self.assertEqual(transcribe.call_count, 3)
        self.assertEqual([c.args[1] for c in overlay.pending.call_args_list],
                         ['first part', 'first part completed', 'next sentence'])
        self.assertTrue(overlay.pending.call_args_list[1].kwargs['final'])

    def test_two_second_window_reaches_stt(self):
        def transcribe(model, audio, **kwargs):
            self.assertEqual(len(audio), SAMPLE_RATE * 2)
            return 'fresh sentence', 'en'

        overlay = self.run_pipeline(transcribe, lambda *args, **kwargs: 'translation')
        overlay.completed.assert_called_once_with('fresh sentence', 'translation')

    def test_inflight_draft_promoted_without_duplicate_request(self):
        release = threading.Event()
        observations = 0
        audio_queue = None

        def enqueue(index):
            audio_queue.put_nowait(AudioChunk(0, index * SAMPLE_RATE,
                np.ones(SAMPLE_RATE, dtype=np.float32), float(index)))

        @contextmanager
        def scripted_recording(mic, queue, pause, step):
            nonlocal audio_queue
            audio_queue = queue
            for index in range(4):
                enqueue(index)
            yield types.SimpleNamespace(is_alive=lambda: True)

        def recognize(*args, **kwargs):
            nonlocal observations
            observations += 1
            if observations <= 2:
                return 'continuous dialogue', 'en'
            if observations == 3:
                enqueue(4)
            if observations == 4:
                release.set()
            return Transcription((), 'en', 0.99, 0)

        def delayed(*args, **kwargs):
            release.wait(2)
            return 'final translation'

        translate = Mock(side_effect=delayed)
        try:
            overlay = self.run_pipeline(recognize, translate,
                configure=lambda s: setattr(s.stt, 'stabilize_captions', True),
                recording_factory=scripted_recording)
        finally:
            release.set()
        updates = overlay.upsert.call_args_list
        self.assertEqual(len(updates), 3)
        self.assertEqual(len({call.args[0] for call in updates}), 1)
        self.assertEqual([call.kwargs['final'] for call in updates], [False, True, True])
        self.assertEqual([call.args[2] for call in updates],
                         ['[翻譯中]', '[翻譯中]', 'final translation'])
        translate.assert_called_once()

    def test_warmup_consumes_lazy_decoder_without_vad_or_captured_audio(self):
        consumed = []
        def segments():
            consumed.append(True)
            yield types.SimpleNamespace(text='ignored synthetic output')
        model = Mock()
        model.transcribe.return_value = (segments(), object())
        app._warm_up_model(model, 4)
        self.assertEqual(consumed, [True])
        samples = model.transcribe.call_args.args[0]
        self.assertEqual(len(samples), SAMPLE_RATE * 4)
        self.assertFalse(np.any(samples))
        self.assertFalse(model.transcribe.call_args.kwargs['vad_filter'])
        self.assertEqual(model.transcribe.call_args.kwargs['beam_size'], 4)
        self.assertFalse(model.transcribe.call_args.kwargs['condition_on_previous_text'])
        self.assertEqual(model.transcribe.call_args.kwargs['max_new_tokens'], 8)

    def test_warmup_finishes_before_capture_opens(self):
        events = []
        def warmup(model, beam_size):
            events.append('warmup')
            return 7000
        @contextmanager
        def scripted_recording(mic, audio_q, pause, step):
            self.assertEqual(events, ['warmup'])
            events.append('capture')
            for index in range(2):
                audio_q.put_nowait(AudioChunk(0, index * SAMPLE_RATE,
                    np.ones(SAMPLE_RATE, dtype=np.float32), float(index)))
            yield types.SimpleNamespace(is_alive=lambda: True)
        self.run_pipeline(lambda *args, **kwargs: ('real sentence', 'en'),
            lambda *args, **kwargs: 'translation', recording_factory=scripted_recording,
            warmup=warmup)
        self.assertEqual(events, ['warmup', 'capture'])

    def test_empty_recognition_is_reported_while_waiting_for_first_caption(self):
        results = iter([Transcription((), 'ja', 0.9, 0), ('real sentence', 'ja')])
        with patch('builtins.print') as output:
            self.run_pipeline(lambda *args, **kwargs: next(results),
                              lambda *args, **kwargs: 'translation')
        waiting = [call.args[0] for call in output.call_args_list
                   if call.args and str(call.args[0]).startswith('[LISTEN]')]
        self.assertEqual(len(waiting), 1)
        self.assertIn('no_accepted_speech=1', waiting[0])

    def test_next_recognition_continues_while_first_translation_waits(self):
        entered = threading.Event()
        release = threading.Event()
        order = []

        @contextmanager
        def scripted(mic, audio_q, pause, step):
            for i in range(3):
                audio_q.put_nowait(AudioChunk(0, i * SAMPLE_RATE, np.ones(SAMPLE_RATE), float(i)))
            yield types.SimpleNamespace(is_alive=lambda: True)

        def recognize(*args, **kwargs):
            if not order:
                order.append('first')
                return 'first', 'en'
            self.assertTrue(entered.wait(1))
            order.append('second')
            release.set()
            return 'second', 'en'

        def translate(text, **kwargs):
            if text == 'first':
                entered.set()
                release.wait(1)
                order.append('returned')
            return 'TL ' + text

        try:
            overlay = self.run_pipeline(recognize, translate, stop_after=2,
                                        recording_factory=scripted)
        finally:
            release.set()
        self.assertEqual(order, ['first', 'second', 'returned'])
        self.assertEqual([c.args[0] for c in overlay.pending.call_args_list],
                         [c.args[0] for c in overlay.translated.call_args_list])
        self.assertEqual([c.args[2] for c in overlay.translated.call_args_list],
                         ['TL first', 'TL second'])

    def test_stalled_translation_keeps_source_and_allows_next_recognition(self):
        release = threading.Event()
        finished = threading.Event()
        def blocked(text, **kwargs):
            if text == 'next sentence':
                return 'fresh translation'
            release.wait(2)
            finished.set()
            return 'late translation'
        transcribe = Mock(side_effect=[('first sentence', 'en'), ('next sentence', 'en')])
        @contextmanager
        def scripted(mic, audio_q, pause, step):
            for i in range(3):
                audio_q.put_nowait(AudioChunk(0, i * SAMPLE_RATE, np.ones(SAMPLE_RATE), float(i)))
            yield types.SimpleNamespace(is_alive=lambda: True)

        translate = Mock(side_effect=blocked)
        try:
            overlay = self.run_pipeline(transcribe, translate, stop_after=2,
                recording_factory=scripted, configure=lambda s: setattr(s.translation, 'timeout_seconds', 0.1))
            self.assertEqual(transcribe.call_count, 2)
            self.assertEqual(translate.call_count, 2)
            self.assertFalse(finished.is_set())
            self.assertEqual([call.args for call in overlay.completed.call_args_list], [
                ('first sentence', '[翻譯暫時不可用]'),
                ('next sentence', 'fresh translation')])
        finally:
            release.set()
            self.assertTrue(finished.wait(1))
        self.assertEqual(overlay.completed.call_count, 2)

    def test_pause_resume_during_stt_discards_result(self):
        pause = PauseState()
        calls = []
        translate = Mock(return_value='translation')

        def transcribe(model, audio, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                pause.set()
                pause.clear()
                return 'obsolete sentence', 'en'
            self.assertEqual(kwargs['prev_text'], '')
            return 'fresh sentence', 'en'

        overlay = self.run_pipeline(transcribe, translate, pause=pause)
        self.assertEqual(len(calls), 2)
        translate.assert_called_once()
        overlay.completed.assert_called_once_with('fresh sentence', 'translation')

    def test_pause_resume_during_translation_discards_result(self):
        pause = PauseState()
        calls = []

        def translate(text, **kwargs):
            calls.append(text)
            if len(calls) == 2:
                self.assertEqual(kwargs['context_source'], 'previous sentence')
                self.assertEqual(kwargs['context_target'], 'fresh translation')
                pause.set()
                pause.clear()
                return 'obsolete translation'
            self.assertEqual(kwargs['context_source'], '')
            self.assertEqual(kwargs['context_target'], '')
            return 'fresh translation'

        # The repeated first sentence after resume must not be treated as duplicate.
        transcribe = Mock(side_effect=[('previous sentence', 'ja'),
                                       ('obsolete sentence', 'ja'),
                                       ('previous sentence', 'ja')])
        overlay = self.run_pipeline(transcribe, translate, pause=pause, stop_after=2)
        self.assertEqual(len(calls), 3)
        self.assertEqual(transcribe.call_args.kwargs['prev_text'], '')
        self.assertEqual(overlay.completed.call_count, 2)
        for call in overlay.completed.call_args_list:
            self.assertEqual(call.args, ('previous sentence', 'fresh translation'))

    def test_pipeline_exception_cleans_reader_before_next_run(self):
        with self.assertRaisesRegex(RuntimeError, 'STT failed'):
            self.run_pipeline(Mock(side_effect=RuntimeError('STT failed')), Mock())
        overlay = self.run_pipeline(lambda *args, **kwargs: ('fresh sentence', 'en'),
                                    lambda *args, **kwargs: 'translation')
        overlay.completed.assert_called_once()

    def test_invalid_config_stops_before_ui_or_pipeline(self):
        with patch.object(app, 'load_settings', side_effect=SettingsError('audio.step_seconds: invalid')), \
                patch.object(app, 'SubtitleOverlay') as overlay:
            with self.assertRaisesRegex(SystemExit, 'audio.step_seconds'):
                app.main()
            overlay.assert_not_called()

    def test_tray_failure_stops_hotkey_and_waits_for_pipeline_cleanup(self):
        with patch.object(app, 'load_settings', return_value=Settings()), \
                patch.object(app, 'SubtitleOverlay'), \
                patch.object(app.threading, 'Thread') as worker, \
                patch.object(app._kb, 'Listener') as listener, \
                patch.object(app.pystray, 'Icon') as tray:
            tray.return_value.run.side_effect = RuntimeError('tray failed')
            with self.assertRaisesRegex(RuntimeError, 'tray failed'):
                app.main()
            worker.return_value.start.assert_called_once()
            worker.return_value.join.assert_called_once()
            self.assertTrue(worker.call_args.kwargs['args'][2].is_set())
            listener.return_value.stop.assert_called_once()

    def test_failed_translation_preserves_source_and_does_not_pollute_context(self):
        transcribe = Mock(side_effect=[('failed source', 'en'), ('fresh source', 'en')])
        calls = []

        def translate(text, **kwargs):
            calls.append(text)
            self.assertEqual(kwargs['context_source'], '')
            return '' if len(calls) == 1 else 'fresh translation'

        overlay = self.run_pipeline(transcribe, translate, stop_after=2)
        self.assertEqual(overlay.completed.call_args_list[0].args,
                         ('failed source', '[翻譯暫時不可用]'))
        self.assertEqual(overlay.completed.call_args_list[1].args,
                         ('fresh source', 'fresh translation'))

    def test_rejected_low_quality_speech_never_reaches_translation(self):
        transcribe = Mock(side_effect=[
            Transcription((SpeechSegment('invented greeting', 0, 1, -2, 0.9, 1),),
                          'ja', 0.9, 1),
            ('real sentence', 'ja')])
        translate = Mock(return_value='translation')
        overlay = self.run_pipeline(transcribe, translate)
        translate.assert_called_once()
        overlay.completed.assert_called_once_with('real sentence', 'translation')

    def test_silent_segment_never_reaches_translation_but_real_same_phrase_does(self):
        @contextmanager
        def scripted_recording(mic, audio_q, pause, step):
            for index, volume in enumerate((0.02, 0, 0.02, 0) if stabilize else (0.02, 0, 0.02)):
                audio_q.put_nowait(AudioChunk(0, index * SAMPLE_RATE,
                    np.full(SAMPLE_RATE, volume, dtype=np.float32), float(index)))
            yield types.SimpleNamespace(is_alive=lambda: True)

        for stabilize in (False, True):
            for text in ('ご視聴ありがとうございました', 'お疲れ様でした'):
                with self.subTest(stabilize=stabilize, text=text):
                    phrase = Transcription((SpeechSegment(text, 1.2, 1.8, -0.1, 0.01, 1),),
                                           'ja', 0.99, 0.6)
                    transcribe = Mock(side_effect=[phrase, phrase, Transcription((), 'ja', 0.99, 0)])
                    translate = Mock(return_value='translation')
                    overlay = self.run_pipeline(transcribe, translate,
                        configure=lambda s: setattr(s.stt, 'stabilize_captions', stabilize),
                        recording_factory=scripted_recording)
                    translate.assert_called_once()
                    self.assertEqual(transcribe.call_count, 3 if stabilize else 2)
                    if stabilize:
                        overlay.translated.assert_called_once()
                        self.assertEqual(overlay.translated.call_args.args[1], text)
                    else:
                        overlay.completed.assert_called_once_with(text, 'translation')

    def test_reported_sparse_hallucination_never_reaches_overlay_or_context(self):
        for stabilize in (False, True):
            with self.subTest(stabilize=stabilize):
                false_segment = SpeechSegment('ご視聴ありがとうございました', 0, 1, -0.55, 0.74, 1)
                real_segment = SpeechSegment('本当の発言です', 0, 1, -0.56, 0.64, 1)
                transcribe = Mock(side_effect=[
                    Transcription((false_segment,), 'ja', 0.99, 0.52),
                    Transcription((false_segment,), 'ja', 0.99, 0.34),
                    Transcription((real_segment,), 'ja', 0.99, 1.68),
                    Transcription((), 'ja', 0.99, 0),
                ])
                translate = Mock(return_value='translation')
                overlay = self.run_pipeline(transcribe, translate,
                    configure=lambda s: setattr(s.stt, 'stabilize_captions', stabilize))
                translate.assert_called_once()
                self.assertEqual(translate.call_args.args[0], '本当の発言です')
                self.assertEqual(translate.call_args.kwargs['context_source'], '')
                if stabilize:
                    overlay.translated.assert_called_once()
                    self.assertEqual(overlay.translated.call_args.args[1], '本当の発言です')
                else:
                    overlay.completed.assert_called_once_with('本当の発言です', 'translation')

    def test_sparse_hallucination_below_no_speech_threshold_is_not_silence_finalized(self):
        # Console rounded this score to 0.60; it still passes the strict >0.6 gate.
        false_segment = SpeechSegment('ご視聴ありがとうございました', 0, 1, -0.67, 0.5996, 1)
        real_segment = SpeechSegment('本当の発言です', 0, 1, -0.2, 0.1, 1)
        transcribe = Mock(side_effect=[
            Transcription((false_segment,), 'ja', 0.99, 0.52),
            Transcription((), 'ja', 0.99, 0),
            Transcription((real_segment,), 'ja', 0.99, 1.68),
            Transcription((), 'ja', 0.99, 0),
        ])
        translate = Mock(return_value='translation')
        overlay = self.run_pipeline(transcribe, translate,
            configure=lambda s: setattr(s.stt, 'stabilize_captions', True))
        translate.assert_called_once()
        self.assertEqual(translate.call_args.args[0], '本当の発言です')
        self.assertEqual(translate.call_args.kwargs['context_source'], '')
        overlay.translated.assert_called_once()
        self.assertEqual(overlay.translated.call_args.args[1], '本当の発言です')

    def test_rejected_candidate_and_real_speech_in_same_window(self):
        candidate = SpeechSegment('お疲れ様でした', 0, 0.7, -0.55, 0.5, 1)
        rejected = SpeechSegment('お疲れ様でした。', 0, 0.7, -1.5, 0.92, 1)
        real = SpeechSegment('次に進みます', 1.8, 2.9, -0.1, 0.1, 1)
        transcribe = Mock(side_effect=[
            Transcription((candidate,), 'ja', 0.99, 1),
            Transcription((rejected, real), 'ja', 0.99, 2),
            Transcription((), 'ja', 0.99, 0),
        ])
        translate = Mock(return_value='translation')
        overlay = self.run_pipeline(transcribe, translate,
            configure=lambda s: setattr(s.stt, 'stabilize_captions', True))
        translate.assert_called_once()
        self.assertEqual(translate.call_args.args[0], real.text)
        self.assertEqual(overlay.pending.call_args.args[1], real.text)
        self.assertEqual(translate.call_args.kwargs['context_source'], '')

    def test_real_recorded_later_rejection_cannot_finalize_previous_false_candidate(self):
        phrase = SpeechSegment('ご視聴ありがとうございました', 0.05, 1.03,
                               -0.57421875, 0.92822265625, 0.857142857)
        good = SpeechSegment('本当の発言です', 0, 1, -0.2, 0.1, 1)
        transcribe = Mock(side_effect=[
            Transcription((phrase,), 'ja', 0.99, 0.704),  # ratio .352: passes
            Transcription((phrase,), 'ja', 0.99, 0.704),  # ratio .235: rejected
            Transcription((good,), 'ja', 0.99, 1.68),
            Transcription((), 'ja', 0.99, 0),
        ])
        translate = Mock(return_value='translation')
        overlay = self.run_pipeline(transcribe, translate,
            configure=lambda s: setattr(s.stt, 'stabilize_captions', True))
        translate.assert_called_once()
        self.assertEqual(translate.call_args.args[0], '本当の発言です')
        self.assertEqual(translate.call_args.kwargs['context_source'], '')
        overlay.translated.assert_called_once()

    def test_catch_up_from_first_queued_chunk(self):
        @contextmanager
        def scripted(mic, audio_q, pause, step):
            self.assertEqual(audio_q.maxsize, 6)
            for i in range(5):
                audio_q.put_nowait(AudioChunk(0, i * SAMPLE_RATE, np.ones(SAMPLE_RATE), float(i)))
            yield types.SimpleNamespace(is_alive=lambda: True)

        for enabled in (True, False):
            modes = []
            def transcribe(*args, **kwargs):
                modes.append(kwargs['catch_up'])
                if enabled:
                    self.assertEqual(len(kwargs['temperatures']), 1 if kwargs['catch_up'] else 3)
                else:
                    self.assertIsNone(kwargs['temperatures'])
                return f'sentence {len(modes)}', 'en'

            self.run_pipeline(transcribe, lambda text, **kwargs: text, recording_factory=scripted,
                              configure=lambda s: setattr(s.stt, 'adaptive_catch_up', enabled),
                              stop_after=4, stop_on_source=True)
            self.assertEqual(modes, [enabled, enabled, enabled, False])

    def test_catch_up_restricts_decoder_only_during_backlog(self):
        model = Mock()
        for active, beam, expected in [(True, 5, 2), (True, 1, 1), (False, 5, 5)]:
            model.transcribe.return_value = (iter([]), types.SimpleNamespace(
                language='ja', language_probability=.9, duration_after_vad=1))
            app._transcribe(model, np.ones(SAMPLE_RATE), beam_size=beam, catch_up=active)
            opts = model.transcribe.call_args.kwargs
            self.assertEqual(opts['beam_size'], expected)
            if active:
                self.assertEqual(opts['temperature'], 0.0)
            else:
                self.assertNotIn('temperature', opts)

    def test_gap_keeps_inflight_final_and_isolates_post_gap_context(self):
        # The second window is fed only after the provider has started the first.
        # The first result returns only after the gap and new recognition.
        new_window = threading.Event()
        windows = []
        contexts = []

        def feed(index):
            audio_queue.put_nowait(AudioChunk(0, index * SAMPLE_RATE,
                                   np.ones(SAMPLE_RATE, dtype=np.float32), float(index)))

        audio_queue = None

        @contextmanager
        def scripted(mic, audio_q, pause, step):
            nonlocal audio_queue
            audio_queue = audio_q
            feed(0)
            feed(1)
            yield types.SimpleNamespace(is_alive=lambda: True)

        def transcribe(*args, **kwargs):
            windows.append(len(windows))
            if len(windows) == 2:
                new_window.set()
            return ('before gap' if len(windows) == 1 else 'after gap', 'en')

        def translate(text, **kwargs):
            contexts.append((kwargs['context_source'], kwargs['context_target']))
            if text == 'before gap':
                feed(4)
                feed(5)
                if not new_window.wait(1):
                    raise RuntimeError('recognition stalled')
            return 'TL ' + text

        def configure(settings):
            settings.stt.stabilize_captions = True
            settings.stt.caption_buffer_seconds = 2

        overlay = self.run_pipeline(transcribe, translate, recording_factory=scripted,
                                    configure=configure, stop_after=2)
        self.assertEqual([c.args[2] for c in overlay.translated.call_args_list],
                         ['TL before gap', 'TL after gap'])
        self.assertEqual(contexts, [('', ''), ('', '')])

    def test_gap_requires_fresh_full_window_and_clears_context(self):
        @contextmanager
        def scripted_recording(mic, audio_q, pause, step):
            for index in (0, 1, 4, 5):
                audio_q.put_nowait(AudioChunk(0, index * SAMPLE_RATE,
                                              np.full(SAMPLE_RATE, index + 1, dtype=np.float32),
                                              float(index)))
            yield types.SimpleNamespace(is_alive=lambda: True)

        windows = []

        def transcribe(model, audio, **kwargs):
            windows.append(audio.copy())
            return f'sentence {len(windows)}', 'en'

        def translate(text, **kwargs):
            self.assertEqual(kwargs['context_source'], '')
            return 'translation'

        self.run_pipeline(transcribe, translate, stop_after=2,
                          recording_factory=scripted_recording)
        self.assertEqual(len(windows), 2)
        np.testing.assert_array_equal(windows[0], np.repeat([1, 2], SAMPLE_RATE))
        np.testing.assert_array_equal(windows[1], np.repeat([5, 6], SAMPLE_RATE))

    def test_opt_in_diagnostics_include_segments_backend_and_outcome(self):
        with tempfile.TemporaryDirectory() as directory:
            module_path = str(Path(directory) / 'src' / 'stream_caption' / '__main__.py')
            with patch.object(app, '__file__', module_path):
                self.run_pipeline(lambda *args, **kwargs: ('source text', 'en'),
                                  lambda *args, **kwargs: 'translation',
                                  configure=lambda s: setattr(s.log, 'diagnostics_enabled', True))
            paths = list((Path(directory) / 'logs').glob('*.diagnostics.jsonl'))
            self.assertEqual(len(paths), 1)
            records = [json.loads(line) for line in paths[0].read_text(encoding='utf-8').splitlines()]
            self.assertEqual(records[0]['status'], 'accepted')
            self.assertGreaterEqual(records[0]['capture_age_ms'], 0)
            self.assertEqual(records[0]['queue_capacity'], 6)
            self.assertEqual(records[0]['decode_retries'], 0)
            self.assertIsNone(records[0]['gpu'])
            self.assertEqual(records[0]['effective_beam_size'], 2 if records[0]['catch_up'] else 5)
            self.assertEqual(records[0]['catch_up'], records[0]['queued_chunks'] >= 1)
            self.assertEqual(records[0]['segments'][0]['avg_logprob'], -0.1)
            self.assertGreaterEqual(records[1]['queue_ms'], 0)
            self.assertEqual(records[1]['totals']['final'], 1)
            self.assertEqual(records[1]['backend'], 'fake')
            self.assertEqual(records[1]['translated_text'], 'translation')

    def test_diagnostics_disabled_does_not_create_log(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(app, '__file__', str(Path(directory) / 'src' / 'pkg' / '__main__.py')):
                self.run_pipeline(lambda *args, **kwargs: ('source text', 'en'),
                                  lambda *args, **kwargs: 'translation')
            self.assertFalse((Path(directory) / 'logs').exists())

    def test_transcribe_keeps_scores_and_defaults_to_no_previous_text_prompt(self):
        model = Mock()
        model.transcribe.return_value = (
            iter([SpeechSegment('こんにちは', 0, 1, -0.2, 0.1, 1.2)]),
            types.SimpleNamespace(language='ja', language_probability=0.98, duration_after_vad=1))
        result = app._transcribe(model, np.ones(SAMPLE_RATE), prev_text='previous sentence')
        self.assertEqual(result.segments[0].avg_logprob, -0.2)
        self.assertEqual(result.language_probability, 0.98)
        self.assertIsNone(model.transcribe.call_args.kwargs['initial_prompt'])
        self.assertFalse(model.transcribe.call_args.kwargs['condition_on_previous_text'])

    def test_stabilized_caption_grows_buffer_and_revises_same_overlay_entry(self):
        lengths = []
        sentences = iter(['I can attend', 'I cannot attend', 'I cannot attend tomorrow'])

        def transcribe(model, audio, **kwargs):
            lengths.append(len(audio) / SAMPLE_RATE)
            self.assertTrue(kwargs['word_timestamps'])
            return next(sentences), 'en'

        def translate(text, **kwargs):
            self.assertEqual(kwargs['context_source'], '')
            return 'translated ' + text

        overlay = self.run_pipeline(transcribe, translate, stop_after=2,
                                    configure=lambda s: setattr(s.stt, 'stabilize_captions', True))
        self.assertEqual(lengths, [2, 3, 4])
        first, second = overlay.translated.call_args_list
        self.assertEqual(first.args[0], second.args[0])
        self.assertEqual(first.args[1], 'I cannot attend')
        self.assertEqual(second.args[1], 'I cannot attend tomorrow')
        overlay.push.assert_not_called()

    def test_identical_final_caption_reuses_translation(self):
        def configure(settings):
            settings.stt.stabilize_captions = True
            settings.stt.caption_buffer_seconds = 3
            settings.stt.caption_stability_passes = 1

        translate = Mock(return_value='translation')
        overlay = self.run_pipeline(lambda *args, **kwargs: ('unchanged sentence', 'en'),
                                    translate, stop_after=2, configure=configure)
        translate.assert_called_once()
        self.assertEqual(overlay.translated.call_args_list[0].args,
                         overlay.translated.call_args_list[1].args)

    def test_only_final_caption_becomes_context_for_next_utterance(self):
        def configure(settings):
            settings.stt.stabilize_captions = True
            settings.stt.caption_buffer_seconds = 3
            settings.stt.caption_stability_passes = 1

        responses = iter([
            ('draft sentence', 'en'),
            ('completed sentence', 'en'),
            Transcription((SpeechSegment('old new sentence', 0, 2, -0.1, 0.01, 1.0,
                           (SpeechWord('old', 0, 1, 0.9),
                            SpeechWord(' new sentence', 1, 2, 0.9))),), 'en', 0.99, 2),
        ])
        calls = []

        def translate(text, **kwargs):
            calls.append(kwargs['context_source'])
            return 'translation of ' + text

        overlay = self.run_pipeline(lambda *args, **kwargs: next(responses), translate,
                                    stop_after=3, configure=configure)
        self.assertEqual(calls, ['', '', 'completed sentence'])
        self.assertEqual(overlay.translated.call_args_list[-1].args[1], 'new sentence')

    def test_pause_discards_unpublished_stabilization_buffer(self):
        pause = PauseState()
        count = 0

        def transcribe(model, audio, **kwargs):
            nonlocal count
            count += 1
            if count == 2:
                pause.set()
                pause.clear()
            return ('old speech' if count <= 2 else 'new speech'), 'en'

        overlay = self.run_pipeline(transcribe, lambda *args, **kwargs: 'translation',
                                    pause=pause,
                                    configure=lambda s: setattr(s.stt, 'stabilize_captions', True))
        self.assertEqual(count, 4)
        overlay.translated.assert_called_once()
        self.assertEqual(overlay.translated.call_args.args[1], 'new speech')

    def test_no_speech_window_finalizes_pending_caption(self):
        responses = iter([('complete sentence', 'en'), Transcription((), 'en', 0.99, 0)])
        translate = Mock(return_value='translation')
        overlay = self.run_pipeline(lambda *args, **kwargs: next(responses), translate,
                                    configure=lambda s: setattr(s.stt, 'stabilize_captions', True))
        overlay.translated.assert_called_once()
        self.assertEqual(overlay.translated.call_args.args[1], 'complete sentence')
        translate.assert_called_once()

    def test_live_word_alignment_is_preserved_from_whisper(self):
        model = Mock()
        model.transcribe.return_value = (
            iter([types.SimpleNamespace(text=' speech', start=0.2, end=1.3,
                  avg_logprob=-0.2, no_speech_prob=0.1, compression_ratio=1.1,
                  words=[types.SimpleNamespace(word=' speech', start=0.2, end=1.3, probability=0.95)])]),
            types.SimpleNamespace(language='en', language_probability=0.99, duration_after_vad=1.3))
        result = app._transcribe(model, np.ones(SAMPLE_RATE * 2), word_timestamps=True)
        self.assertTrue(model.transcribe.call_args.kwargs['word_timestamps'])
        self.assertEqual(model.transcribe.call_args.kwargs['hallucination_silence_threshold'], 1.0)
        self.assertEqual(result.segments[0].words, (SpeechWord(' speech', 0.2, 1.3, 0.95),))

    def test_whisper_silence_heuristic_requires_word_timings_and_can_be_disabled(self):
        model = Mock()
        for timings, seconds in ((False, 1.0), (True, 0)):
            model.transcribe.return_value = (iter(()), types.SimpleNamespace(
                language='ja', language_probability=0.99, duration_after_vad=0))
            app._transcribe(model, np.ones(SAMPLE_RATE), word_timestamps=timings,
                            hallucination_silence_seconds=seconds)
            self.assertIsNone(model.transcribe.call_args.kwargs['hallucination_silence_threshold'])


if __name__ == '__main__':
    unittest.main()
