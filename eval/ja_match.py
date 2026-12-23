"""Match romaji Reference Words to Japanese-script estimate Words (#21).

Root env (eval/words.py) and asr env (eval/ctc_align.py: word_romaji for MMS_FA, #23); needs cutlet,
fugashi and unidic-lite, pinned in both (uv.lock, setup/asr.requirements.txt).

The Japanese Reference charts are USDB-style romaji ("Mada kono sekai wa"), while Qwen3-ASR and
LRCLIB give kana/kanji, split into morphemes by qwen-asr ("まだ", "この", "世界", "は"). Token matching
(metrics.normalize_words + _match_words) then finds nothing. Here:

1. The estimate is romanized with cutlet (Hepburn, MeCab/UniDic readings, so the particle は is "wa";
   foreign spellings off, so キス stays "kisu"). The Words are romanized together, so readings keep
   their context; each MeCab token's morae are given back to the estimate Word its characters came from.
2. Both sides are compared as **morae**, after folding USDB's spelling variants: particle wo/o, long
   vowels (ou, oo, ō, uu, ei, ...) to one vowel, sokuon (doubled consonants) to one, m to n before b/p/m.
   Morae sidestep the different word splits: a USDB Word may be several morphemes ("kainarashitetai")
   or a part of one.
3. An optimal alignment (LCS, eval/seqmatch.py, #25) matches the two mora sequences. A Reference
   Word is paired if its first mora is matched; its onset estimate is the start of the estimate Word
   holding that mora, plus the mora's share of that Word's span (interpolated when the Reference
   Word starts inside an estimate Word).

Only onsets: Japanese truth comes from charts, which have no Word ends.
"""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from seqmatch import lcs_pairs  # noqa: E402

# Hiragana, katakana (incl. phonetic extensions, prolonged sound mark), CJK ideographs, iteration mark
_JA = re.compile(r"[぀-ヿㇰ-ㇿ㐀-䶿一-鿿々ｦ-ﾟ]")
_MORA = re.compile(r"n(?![aeiouy])|[^aeiou]*?y?[aeiou]|[^aeiou]+$")
_LONG = (("ou", "o"), ("oo", "o"), ("uu", "u"), ("aa", "a"), ("ii", "i"), ("ee", "e"), ("ei", "e"))


def has_japanese(texts: list[str]) -> bool:
    return any(_JA.search(t) for t in texts)


def _fold(romaji: str) -> list[str]:
    """Romaji -> lowercase a-z words with USDB's spelling variants folded."""
    s = unicodedata.normalize("NFKD", romaji.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))   # macrons: ō -> o
    s = re.sub(r"[^a-z]+", " ", s)
    s = re.sub(r"\bwo\b", "o", s)
    s = re.sub(r"([bcdfghjkmprstvwz])\1", r"\1", s)              # sokuon
    s = s.replace("tch", "ch")
    s = re.sub(r"m(?=[bpm])", "n", s)
    for a, b in _LONG:
        s = s.replace(a, b)
    return s.split()


def morae(romaji: str) -> list[str]:
    """Folded morae of a romaji string: CV / CyV / V, syllabic n, a trailing consonant cluster."""
    return [m for word in _fold(romaji) for m in _MORA.findall(word)]


class Romanizer:
    """cutlet (Hepburn) over the joined estimate Words, morae mapped back per Word."""

    def __init__(self):
        import cutlet
        from cutlet.cutlet import normalize_text
        self._cut = cutlet.Cutlet()
        self._cut.use_foreign_spelling = False
        self._normalize = normalize_text

    def _tokens(self, texts: list[str]):
        """(char -> Word index, [(first char, chars, romaji)] per MeCab token) of the joined Words."""
        norm = [self._normalize(t) for t in texts]
        owner = [k for k, t in enumerate(norm) for _ in t]
        joined = "".join(norm)
        if not joined:
            return owner, []
        nodes = self._cut.tagger(joined)
        out, pos = [], 0
        for node, tok in zip(nodes, self._cut.romaji_tokens(nodes, capitalize=False)):
            at = joined.find(node.surface, pos) if node.surface else -1
            if at < 0:   # MeCab changed the text: keep the cursor's Word
                at, span = min(pos, len(joined) - 1), 1
            else:
                span = len(node.surface)
                pos = at + span
            out.append((at, span, tok.surface))
        return owner, out

    def word_morae(self, texts: list[str]) -> list[list[str]]:
        owner, tokens = self._tokens(texts)
        out: list[list[str]] = [[] for _ in texts]
        for at, span, roma in tokens:
            ms = morae(roma)
            for i, m in enumerate(ms):   # spread a token's morae over its characters
                out[owner[min(at + i * span // len(ms), len(owner) - 1)]].append(m)
        return out

    def word_romaji(self, texts: list[str]) -> list[str]:
        """Plain Hepburn romaji per Word (for MMS_FA, #23): a token spanning several Words is cut
        at mora boundaries in proportion to its characters, so each Word keeps some letters."""
        owner, tokens = self._tokens(texts)
        out = ["" for _ in texts]
        for at, span, roma in tokens:
            roma = re.sub(r"[^A-Za-z']", "", roma)
            words_of = [owner[min(at + c, len(owner) - 1)] for c in range(span)]
            if len(set(words_of)) == 1:
                out[words_of[0]] += roma
                continue
            ms = _MORA.findall(roma.lower()) or [roma]
            for i, m in enumerate(ms):
                out[words_of[min(i * span // len(ms), span - 1)]] += m
        return out


def _onset(e: dict, p: int, n: int) -> float:
    """Onset estimate of mora p of n in estimate Word e: its share of the Word's span."""
    return e["start"] + (e["end"] - e["start"]) * p / n


def match_onsets(truth: list[str], est: list[dict], romanizer: Romanizer,
                 truth_t: list[float] | None = None) -> tuple[list[tuple[int, int, float]], int]:
    """(truth Word index, estimate Word index, onset estimate s) per paired truth Word, and the
    number of truth Words (the denominator of word_within_300ms). truth_t (truth Word onsets)
    breaks ties between equally long mora alignments by time; each mora carries its Word's onset."""
    t_seq, t_first = [], []
    t_time = [] if truth_t is not None else None
    for k, text in enumerate(truth):
        ms = morae(text)
        t_first.append(len(t_seq) if ms else None)
        t_seq += ms
        if t_time is not None:
            t_time += [truth_t[k]] * len(ms)
    e_seq, e_pos = [], []   # mora, (Word index, position in Word, morae in Word)
    for j, ms in enumerate(romanizer.word_morae([x["text"] for x in est])):
        for p, m in enumerate(ms):
            e_seq.append(m)
            e_pos.append((j, p, len(ms)))
    e_time = [_onset(est[j], p, n) for j, p, n in e_pos] if t_time is not None else None
    mapped = dict(lcs_pairs(t_seq, e_seq, t_time, e_time))
    pairs = []
    for k, first in enumerate(t_first):
        if first is None or first not in mapped:
            continue
        j, p, n = e_pos[mapped[first]]
        pairs.append((k, j, _onset(est[j], p, n)))
    return pairs, len(truth)
