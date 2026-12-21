import unittest
from dataclasses import asdict, replace

from scripts.replay_captions import assemble
from stream_caption.audio import SAMPLE_RATE
from stream_caption.captions import CaptionUpdate
from stream_caption.language import needs_confirmation, route_caption, suspect_tail
from stream_caption.quality import SpeechSegment


class LanguageTests(unittest.TestCase):
    preferred = ['ja', 'en']
    caption = CaptionUpdate('id', '笑って。', 'ko', True, 2, 'silence')

    def test_weak_outro_requires_separate_japanese_prefix(self):
        prefix = SpeechSegment('うん。', 0, 1, -.2, .1, 1)
        tail = SpeechSegment('구독과 좋아요 부탁드립니다.', 1, 3, -.4, .93, 1)
        self.assertTrue(suspect_tail(self.preferred, [prefix], tail))
        self.assertFalse(suspect_tail(self.preferred, [], tail))
        self.assertFalse(suspect_tail(['ja', 'ko'], [prefix], tail))
        self.assertFalse(suspect_tail(self.preferred, [prefix], replace(tail, no_speech_prob=.2)))
        self.assertFalse(suspect_tail(self.preferred, [prefix], replace(tail, text='안녕하세요')))

    def test_weak_credit_not_other_foreign_replies(self):
        seg = SpeechSegment('Субтитры сделал Example', 0, 2, -.5, .53, 1)
        self.assertTrue(needs_confirmation(self.preferred, 'ru', .19, [seg]))
        self.assertFalse(needs_confirmation(['ru'], 'ru', .19, [seg]))
        self.assertFalse(needs_confirmation(self.preferred, 'es', .19, [replace(seg, text='Hola')]))

    def test_route_only_changes_language(self):
        self.assertEqual(route_caption(self.caption, self.preferred),
                         replace(self.caption, language='ja'))

    def test_no_preference_or_mixed_script(self):
        self.assertIs(route_caption(self.caption, []), self.caption)
        for text in ['笑って요', '안녕하세요', '茶', 'Okay!', '…ー']:
            item = replace(self.caption, text=text)
            self.assertIs(route_caption(item, self.preferred), item)

    def test_short_reply_needs_both_signals(self):
        seg = SpeechSegment('Okay!', 0, 2, -.1, .88, 1)
        check = needs_confirmation
        self.assertTrue(check(self.preferred, 'en', .31, [seg]))
        self.assertFalse(check(self.preferred, 'en', .7, [seg]))
        self.assertFalse(check(self.preferred, 'en', .2, [replace(seg, no_speech_prob=.4)]))
        self.assertFalse(check(self.preferred, 'ja', .2, [replace(seg, text='はい')]))
        self.assertFalse(check([], 'en', .2, [seg]))

    def test_replay_keeps_original_text_and_can_compare_raw_labels(self):
        row = dict(event='stt', language='ko', preferred_languages=self.preferred,
                   segments=[asdict(SpeechSegment('笑って。', 0, 2, -.1, .1, 1))],
                   window_start_sample=0, window_end_sample=8*SAMPLE_RATE)
        corrected, _ = assemble([row])
        baseline, _ = assemble([row], preferred_languages=[])
        self.assertEqual([(u.text, u.language) for u in corrected], [('笑って。', 'ja')])
        self.assertEqual(baseline[0].language, 'ko')
