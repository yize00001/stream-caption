"""No network, GPU, microphone or actual model initialization."""

import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from faster_whisper import WhisperModel
from stream_caption.latency import DecodeTemperatures, GpuSampler, _read_gpu


class LatencyTests(unittest.TestCase):
    def test_deadline_skips_only_retries_even_with_multiple_decode_groups(self):
        with patch('stream_caption.latency.time') as clock:
            clock.monotonic.return_value = 1
            schedule = DecodeTemperatures(2, False)
            it = iter(schedule)
            self.assertEqual(next(it), 0)
            self.assertEqual(next(it), .2)
            clock.monotonic.return_value = 3
            self.assertEqual(list(it), [])
            self.assertEqual(list(schedule), [0])
            self.assertEqual((schedule.groups, schedule.retries, schedule.skipped), (2, 1, 2))

    def test_installed_fallback_loop_respects_retry_limits(self):
        # Use the installed faster-whisper loop with fake inference. Always
        # fail the log probability threshold to force all allowed attempts.
        for backlog, expected in [(True, 1), (False, 3)]:
            schedule = DecodeTemperatures(10, backlog)
            model = Mock(time_precision=.02, max_length=448)
            model.model.generate.return_value = [SimpleNamespace(
                sequences_ids=[[1]], scores=[-4.], no_speech_prob=.01)]
            tokenizer = Mock()
            tokenizer.decode.return_value = 'text'
            options = Mock(temperatures=schedule, max_initial_timestamp=1.,
                           max_new_tokens=None, length_penalty=1., compression_ratio_threshold=None,
                           log_prob_threshold=-.8, no_speech_threshold=.7)
            WhisperModel.generate_with_fallback(model, None, [], tokenizer, options)
            self.assertEqual(model.model.generate.call_count, expected)
            self.assertEqual(schedule.retries, expected - 1)

    def test_driver_output_only_contains_numeric_device_metrics(self):
        with patch('stream_caption.latency.subprocess.run') as run:
            run.return_value.stdout = '21, 1234, 16384\n'
            self.assertEqual(_read_gpu(), [dict(utilization_pct=21, used_mib=1234, total_mib=16384)])
            self.assertEqual(run.call_args.kwargs['timeout'], 2)

    def test_gpu_timeout_does_not_break_diagnostics(self):
        with patch('stream_caption.latency._read_gpu', side_effect=subprocess.TimeoutExpired('smi', 2)):
            sampler = GpuSampler()
            sampler.close()
            self.assertIsNone(sampler.snapshot())
            self.assertFalse(sampler._thread.is_alive())
