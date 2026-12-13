import unittest
from dataclasses import asdict

from scripts.replay_captions import replay
from stream_caption.audio import SAMPLE_RATE
from stream_caption.quality import SpeechSegment


class ReplayTests(unittest.TestCase):
    def test_slow_window_runs_normal_quality_checks_and_legacy_reset_is_optional(self):
        record = dict(event='stt', status='slow_stt', stt_ms=5200,
                      language='ja', window_start_sample=0, window_end_sample=8*SAMPLE_RATE,
                      segments=[asdict(SpeechSegment('次に行こう', 0, 2, -.1, .1, 1))],
                      segment_amplitudes=[.02], speech_ratio=.8)
        self.assertEqual(replay([record])['decisions']['slow_finals'], 1)
        self.assertEqual(replay([record], legacy_slow_reset=True)['finalized_captions'], 0)
        self.assertEqual(replay([dict(record, segment_amplitudes=[.001])])['finalized_captions'], 0)

    def test_older_diagnostics_without_word_or_amplitude_fields(self):
        seg = asdict(SpeechSegment('短い台詞', 0, 2, -.1, .1, 1))
        del seg['words']
        summary = replay([dict(event='stt', language='ja', segments=[seg],
                               window_start_sample=0, window_end_sample=8*SAMPLE_RATE)])
        self.assertEqual(summary['segment_only_windows'], 1)
        self.assertEqual(summary['finalized_captions'], 1)
