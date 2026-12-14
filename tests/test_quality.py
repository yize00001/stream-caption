import json
import unittest

import numpy as np

from stream_caption.audio import SAMPLE_RATE
from stream_caption.quality import SpeechSegment, SpeechWord, Transcription, SegmentHistory, TranslationContext
from stream_caption.settings import STTSettings, TranslationSettings


def speech(text, start=0, end=1, logprob=-0.1, no_speech=0.01, compression=1.0):
    return SpeechSegment(text, start, end, logprob, no_speech, compression)


class QualityTests(unittest.TestCase):
    def test_fast_final_token_requires_weak_onset_and_high_no_speech(self):
        for onset, ns, duration, reject in [
                (.06, .85, .58, True), (.8, .85, .58, False),
                (.06, .25, .58, False), (.06, .85, 1.2, False)]:
            with self.subTest(onset=onset, ns=ns, duration=duration):
                words = (SpeechWord('お', 0, .4, onset), SpeechWord('話', .4, .6, .98),
                         SpeechWord('ありがとうございました', .6, .6 + duration, .99))
                seg = SpeechSegment('お話ありがとうございました', 0, .6 + duration,
                                    -.6, ns, 1, words)
                self.assertEqual(bool(seg.rejection_reason(STTSettings(), speech_ratio=.8)), reject)

    def test_compressed_alignment_needs_both_high_no_speech_and_timing_anomaly(self):
        for ns, end, enabled, expected in [
                (.77, 1.12, True, 'compressed_word_and_no_speech'),
                (.77, 2.6, True, ''), (.1, 1.12, True, ''), (.77, 1.12, False, '')]:
            with self.subTest(ns=ns, end=end, enabled=enabled):
                words = (SpeechWord('聴', 0, 1, .99),
                         SpeechWord('ありがとうございました', 1, end, .99))
                segment = SpeechSegment('聴ありがとうございました', 0, end, -.4, ns, 1, words)
                self.assertEqual(segment.rejection_reason(STTSettings(quality_filter=enabled),
                                                          speech_ratio=.9), expected)

    def test_reported_fluent_hallucination_rejected_with_sparse_vad_audio(self):
        for ratio in (0.26, 0.17):
            segment = speech('ご視聴ありがとうございました', logprob=-0.55, no_speech=0.74)
            self.assertEqual(segment.rejection_reason(STTSettings(), amplitude=0.0105,
                silence_threshold=0.003, speech_ratio=ratio), 'sparse_audio_and_no_speech')

    def test_other_reported_score_patterns_and_short_speech_remain_eligible(self):
        for logprob, no_speech, ratio in (
            (-0.56, 0.64, 0.84), (-0.48, 0.65, 0.62),
            (-0.71, 0.42, 0.49), (-0.35, 0.32, 0.42),
            (-0.20, 0.05, 0.10),
        ):
            with self.subTest(logprob=logprob, no_speech=no_speech, ratio=ratio):
                self.assertEqual(speech('speech', logprob=logprob, no_speech=no_speech)
                    .rejection_reason(STTSettings(), speech_ratio=ratio), '')

    def test_sparse_vad_filter_can_be_disabled_without_disabling_other_checks(self):
        segment = speech('speech', logprob=-0.55, no_speech=0.74)
        for settings in (STTSettings(min_speech_ratio=0), STTSettings(quality_filter=False)):
            self.assertEqual(segment.rejection_reason(settings, speech_ratio=0.17), '')
        self.assertEqual(speech('bad', logprob=-2, no_speech=0.9).rejection_reason(
            STTSettings(min_speech_ratio=0), speech_ratio=0.17), 'low_probability_and_no_speech')

    def test_confident_text_in_silent_part_of_a_loud_window_is_rejected(self):
        audio = np.concatenate((np.full(SAMPLE_RATE, 0.02), np.zeros(SAMPLE_RATE)))
        for text in ('ご視聴ありがとうございました', 'お疲れ様でした'):
            with self.subTest(text=text):
                segment = speech(text, start=1.2, end=1.8)
                self.assertGreater(np.abs(audio).mean(), 0.003)
                amplitude = segment.audio_amplitude(audio)
                self.assertEqual(segment.rejection_reason(
                    STTSettings(), amplitude=amplitude, silence_threshold=0.003),
                    'segment_below_volume')

    def test_real_closing_phrases_and_alignment_drift_are_not_blacklisted(self):
        audio = np.zeros(SAMPLE_RATE * 2)
        audio[SAMPLE_RATE:round(SAMPLE_RATE * 1.8)] = 0.02
        for text in ('ご視聴ありがとうございました', 'お疲れ様でした'):
            segment = speech(text, start=0.9, end=1.8)
            self.assertEqual(segment.rejection_reason(
                STTSettings(), amplitude=segment.audio_amplitude(audio),
                silence_threshold=0.003), '')

    def test_segment_energy_filter_honors_disable_and_invalid_spans(self):
        segment = speech('quiet speech')
        self.assertEqual(segment.rejection_reason(
            STTSettings(quality_filter=False), amplitude=0, silence_threshold=0.003), '')
        self.assertIsNone(speech('outside', start=3, end=4).audio_amplitude(np.ones(SAMPLE_RATE)))
        self.assertIsNone(speech('invalid', start=float('nan')).audio_amplitude(np.ones(SAMPLE_RATE)))

    def test_joint_low_quality_evidence_rejected_without_banning_greetings(self):
        settings = STTSettings()
        self.assertEqual(speech('こんにちは').rejection_reason(settings), '')
        self.assertEqual(speech('こんばんは', logprob=-1.5, no_speech=0.8)
                         .rejection_reason(settings), 'low_probability_and_no_speech')
        self.assertEqual(speech('repeating', logprob=-1.5, compression=3)
                         .rejection_reason(settings), 'low_probability_and_repetition')
        self.assertEqual(speech('quiet speech', logprob=-1.1).rejection_reason(settings), '')

    def test_filter_can_be_disabled_but_invalid_timestamps_still_rejected(self):
        settings = STTSettings(quality_filter=False)
        self.assertEqual(speech('text', logprob=-2, no_speech=0.9).rejection_reason(settings), '')
        self.assertEqual(speech('text', end=0).rejection_reason(settings), 'invalid_segment')

    def test_nonfinite_metrics_are_rejected_and_diagnostics_are_valid_json(self):
        segment = speech('text', logprob=float('nan'))
        self.assertEqual(segment.rejection_reason(STTSettings()), 'invalid_segment')
        result = Transcription((segment,), 'ja', 0.9, 1)
        encoded = json.dumps(result.diagnostics(), allow_nan=False)
        self.assertIsNone(json.loads(encoded)['segments'][0]['avg_logprob'])

    def test_negation_and_number_corrections_survive_overlapping_audio(self):
        for previous, corrected in [
            ('今日は参加できます', '今日は参加できません'),
            ('I can attend the meeting.', 'I cannot attend the meeting.'),
            ('The price is 100 dollars.', 'The price is 900 dollars.'),
        ]:
            with self.subTest(corrected=corrected):
                history = SegmentHistory()
                history.commit([speech(previous, 1, 2)], 0)
                segments = [speech(corrected, 0, 1)]
                self.assertEqual(history.select(segments, SAMPLE_RATE), segments)

    def test_only_same_text_in_same_audio_is_suppressed(self):
        history = SegmentHistory()
        history.commit([speech('Hello!', 1, 2)], 0)
        self.assertEqual(history.select([speech('Hello!', 0, 1)], SAMPLE_RATE), [])
        repeated_later = [speech('Hello!', 1, 2)]
        self.assertEqual(history.select(repeated_later, SAMPLE_RATE), repeated_later)

    def test_new_segment_survives_partially_overlapping_window(self):
        history = SegmentHistory()
        history.commit([speech('old', 1, 2)], 0)
        fresh = speech('new', 1, 2)
        self.assertEqual(history.select([speech('old'), fresh], SAMPLE_RATE), [fresh])

    def test_late_request_does_not_read_or_replace_future_context(self):
        context = TranslationContext(TranslationSettings())
        context.add('later', 'translation', 'ja', 10)
        self.assertEqual(context.get('ja', 8), ('', ''))
        context.add('stale', 'obsolete', 'en', 9)
        self.assertEqual(context.get('ja', 11), ('later', 'translation'))

    def test_context_keeps_recent_pairs_with_limits(self):
        context = TranslationContext(TranslationSettings(context_max_sentences=2))
        for index in range(3):
            context.add(f'source {index}', f'target {index}', 'en', index)
        self.assertEqual(context.get('en', 3), ('source 1\nsource 2', 'target 1\ntarget 2'))

    def test_context_expires_each_pair_and_resets_on_language_change(self):
        context = TranslationContext(TranslationSettings(context_max_age_seconds=15))
        context.add('old', 'old target', 'ja', 0)
        context.add('recent', 'recent target', 'ja', 10)
        self.assertEqual(context.get('ja', 20), ('recent', 'recent target'))
        self.assertEqual(context.get('en', 21), ('', ''))
        self.assertEqual(context.get('ja', 22), ('', ''))
        context.add('new', 'target', 'ja', 23)
        self.assertEqual(context.get('ja', 40), ('', ''))

    def test_context_character_limit_keeps_complete_pairs(self):
        context = TranslationContext(TranslationSettings(context_max_characters=10))
        context.add('one', 'ONE', 'en', 0)
        context.add('two', 'TWO', 'en', 1)
        self.assertEqual(context.get('en', 2), ('two', 'TWO'))
        context.add('oversized source', 'oversized target', 'en', 3)
        self.assertEqual(context.get('en', 4), ('', ''))


if __name__ == '__main__':
    unittest.main()
