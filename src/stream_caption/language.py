"""Conservative routing after recognition. Never force an unsupported language."""
import re
from dataclasses import replace

_KANA = re.compile(r'[ぁ-ゖァ-ヺｦ-ﾝ]')
_OTHER_SCRIPT = re.compile(r'[가-힣ᄀ-ᇿㄱ-ㆎЀ-ӿ]')


def route_caption(update, preferred):
    # Keep the original recognition language for segmentation and overlap checks.
    if ('ja' in preferred and update.language != 'ja' and _KANA.search(update.text)
            and not _OTHER_SCRIPT.search(update.text)):
        return replace(update, language='ja')
    return update


_KOREAN_OUTRO = re.compile(r'뉴스.{1,30}입니다|자막|구독.{0,12}좋아요|시청해주셔서')
_RUSSIAN_CREDIT = re.compile(r'субтитры\s+(?:сделал|создал|подготовил)\w*\s+\S+', re.I)


def suspect_tail(preferred, accepted, segment):
    # Require a distinct, very weak foreign segment after Japanese speech.
    return bool('ja' in preferred and 'ko' not in preferred and accepted
                and _KANA.search(accepted[-1].text)
                and not _OTHER_SCRIPT.search(accepted[-1].text)
                and segment.no_speech_prob >= 0.90
                and _KOREAN_OUTRO.search(segment.text) and not _KANA.search(segment.text))


def needs_confirmation(preferred, detected, probability, segments):
    # Short switches in preferred languages often have low confidence.
    if 'ja' in preferred and any(_KANA.search(s.text) for s in segments):
        return False
    if (preferred and detected == 'ru' and detected not in preferred
            and probability is not None and probability < 0.25 and len(segments) == 1
            and segments[0].no_speech_prob >= 0.50
            and _RUSSIAN_CREDIT.match(segments[0].text.strip())):
        return True
    threshold = 0.85 if detected in preferred else 0.80
    return bool(preferred and segments and probability is not None and probability < 0.35
                and all(s.no_speech_prob >= threshold for s in segments))
