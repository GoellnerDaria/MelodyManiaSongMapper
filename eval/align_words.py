"""Word harness runner (#13), env asr: Qwen3-ASR + Qwen3-ForcedAligner per window -> word lists.

    envs/asr/bin/python eval/align_words.py                        # clip + both _dev songs, 30 s
    envs/asr/bin/python eval/align_words.py --window 175 --inputs dry
    envs/asr/bin/python eval/align_words.py --songs clip coldplay-viva-la-vida <more dev ref ids>
    uv run python eval/words.py work/_dev/*/words/*.json          # score them (root env)

Songs: "clip" is the smoke clip (work/_smoke, stems from setup/sep.sh); any other id is a Reference
whose stems are in work/_dev/<id>/ (run the sep chain on it first).
Windows: cut on the Lead at low energy (qwen-asr's split_audio_into_chunks, max --window s); the
same cut points apply to every input, which all share the timeline of the mix. Text per window:
Qwen3-ASR on the Lead window (cached in words/asr_<window>s.json, so the inputs share it).
Each input gives two word lists in <song dir>/words/: <input>_<window>s_<decode>.json and the same
with "_respan" (setup/smoke/asr_checks.py spread_collapsed, provisional, issue #11).

The aligner call is one function, timestamp_logits(); the decode is a function of its output
(DECODES), so later #11 tickets can swap the decode or the windowing without touching the rest.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import date
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "setup" / "smoke"))
sys.path.insert(0, str(ROOT / "eval"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner  # noqa: E402
from qwen_asr.inference.utils import normalize_audios, split_audio_into_chunks  # noqa: E402

import asr as smoke  # noqa: E402  (setup/smoke/asr.py: model_pin, read_mono, LOAD_KW, release)
import asr_checks as ac  # noqa: E402
from peak import Peak  # noqa: E402  (setup/smoke/peak.py)
from vm import monotonic  # noqa: E402
from vm import ultrastar as us  # noqa: E402
from vm.config import load_config  # noqa: E402  (config.toml, or $VM_CONFIG)
from vm.models import read_pins  # noqa: E402

CLIP = "clip"
INPUTS = {"lead": "01_lead.wav", "dry": "01_lead_dry.wav"}
DEFAULT_SONGS = [CLIP, "kpop-demon-hunters-huntr-x-what-it-sounds-like", "coldplay-viva-la-vida"]


def song_dir(song: str) -> Path:
    return ROOT / "work" / ("_smoke" if song == CLIP else f"_dev/{song}")


# --- aligner ---------------------------------------------------------------------------------
@torch.inference_mode()
def timestamp_logits(aligner: Qwen3ForcedAligner, audio: np.ndarray, sr: int, text: str,
                     language: str) -> tuple[list[str], torch.Tensor]:
    """The aligner's forward pass for one window (copied from Qwen3ForcedAligner.align).

    Returns (word list, logits [2 * n_words, n_classes] at the <timestamp> slots, on the GPU).
    Slot 2k is Word k's start, 2k+1 its end; class c means c * timestamp_segment_time ms.
    """
    word_list, input_text = aligner.aligner_processor.encode_timestamp(text, language)
    inputs = aligner.processor(text=[input_text], audio=normalize_audios([(audio, sr)]),
                               return_tensors="pt", padding=True)
    inputs = inputs.to(aligner.model.device).to(aligner.model.dtype)
    logits = aligner.model.thinker(**inputs).logits[0]
    return word_list, logits[inputs["input_ids"][0] == aligner.timestamp_token_id]


# A decode: (aligner, slot logits, core (lo, hi) in s from the start of the audio it saw, options)
# -> (raw s, decoded s, per-Word confidence or None). Decoded times lie inside the core: the window
# without its padding (#16). Raw = the argmax per slot, kept for the zero-length cause in eval/words.py.
def _raw_s(aligner, logits) -> np.ndarray:
    return (logits.argmax(dim=-1) * aligner.timestamp_segment_time).cpu().numpy() / 1000.0


def decode_argmax_fix(aligner: Qwen3ForcedAligner, logits: torch.Tensor, core: tuple[float, float],
                      opts: dict):
    """qwen-asr's own decode: argmax per slot, then fix_timestamp; clamped to the core."""
    raw = _raw_s(aligner, logits)
    fixed_ms = np.array(aligner.aligner_processor.fix_timestamp(raw * 1000.0), dtype=float)
    # align() rounds to ms after fix_timestamp; same here
    return raw, np.clip(np.round(fixed_ms / 1000.0, 3), *core), None


def decode_monotonic(aligner: Qwen3ForcedAligner, logits: torch.Tensor, core: tuple[float, float],
                     opts: dict):
    """vm.monotonic.decode over the log-probs (#15): in order, min length, only classes in the core."""
    seg_ms = aligner.timestamp_segment_time
    lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
    res = monotonic.decode(lp, min_classes=max(1, math.ceil(opts["min_word_ms"] / seg_ms)),
                           first_valid=math.ceil(core[0] * 1000.0 / seg_ms),
                           n_valid=int(core[1] * 1000.0 // seg_ms) + 1, floor=opts.get("floor"))
    return _raw_s(aligner, logits), res.classes * seg_ms / 1000.0, res.confidence


DECODES = {"argmax_fix": decode_argmax_fix, "monotonic": decode_monotonic}


def mms_pin() -> dict:
    """Sidecar fields of the MMS_FA weights (setup/PINS.md, pinned by URL + SHA-256)."""
    pins = [p for p in read_pins(ROOT / "setup" / "PINS.md") if p.target == "torchaudio/mms_fa/model.pt"]
    if not pins:
        smoke.fail("MMS_FA has no row in the Downloads table of setup/PINS.md")
    return {"model": "torchaudio MMS_FA", "url": pins[0].repo, "path": pins[0].target,
            "checkpoint_sha256": {pins[0].file: pins[0].sha256}, "torchaudio": version("torchaudio")}


def ref_language(song: str) -> str:
    """The Reference chart's #LANGUAGE (first entry), as Qwen's language name; English for the clip.
    A note in parentheses is dropped: "Japanese (romanized)" is a romaji chart of a Japanese song."""
    if song == "clip":
        return "English"
    return us.chart_language(us.read(ROOT / "eval" / "refs" / song / "chart.txt"))


def word_splitter():
    """qwen-asr's text side (word split per language) without the model."""
    from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForceAlignProcessor
    return Qwen3ForceAlignProcessor()


# --- text sources ----------------------------------------------------------------------------
# --text sources read from words/ (everything but asr), and the script that writes them
FILE_TEXTS = {"lines": "eval/line_windows.py fetch/build", "chart": "eval/chart_windows.py",
              "chartlines": "eval/chart_windows.py", "chartfull": "eval/chart_windows.py",
              "chartfullchunks": "eval/chart_windows.py"}


def text_file_of(text: str, window: float) -> str:
    """words/<file> of a text source: chartfull has one window, so no length in its name."""
    return "chartfull.json" if text == "chartfull" else f"{text}_{window:g}s.json"


def window_base(text: str, window: float) -> str:
    """Start of the window name: 10s (asr), lines20s, chart10s, chartlines20s, chartfull, ..."""
    if text == "chartfull":
        return "chartfull"
    return ("" if text == "asr" else text) + f"{window:g}s"


# --- windows + ASR ---------------------------------------------------------------------------
def windows(lead: np.ndarray, sr: int, window_s: float) -> list[tuple[int, int]]:
    """(start, end) sample ranges cut at low energy on the Lead."""
    chunks = split_audio_into_chunks(lead, sr, max_chunk_sec=window_s)
    starts = [round(off * sr) for _, off in chunks]
    return list(zip(starts, starts[1:] + [len(lead)]))


# Shorter windows get empty text without ASR: Qwen3-ASR's feature extractor fails on inputs below
# its STFT padding (~25 ms at 16 kHz), and a 0.1 s window holds no Word anyway.
MIN_ASR_S = 0.1


def transcribe_windows(asr: Qwen3ASRModel, song: str, window_s: float) -> dict:
    """Qwen3-ASR on each Lead window; cached in <song dir>/words/asr_<window>s.json."""
    out_dir = song_dir(song) / "words"
    cache = out_dir / f"asr_{window_s:g}s.json"
    if cache.is_file():
        return json.loads(cache.read_text())
    lead, sr = smoke.read_mono(song_dir(song) / INPUTS["lead"])
    rows = []
    for a, b in windows(lead, sr, window_s):
        if b - a < MIN_ASR_S * sr:   # a sliver at a cut (conan-gray-yours: 11 ms at the end)
            rows.append({"start": a / sr, "end": b / sr, "language": "", "text": ""})
            continue
        r = asr.transcribe((lead[a:b], sr))[0]
        rows.append({"start": a / sr, "end": b / sr, "language": r.language, "text": r.text.strip()})
        print(f"  {song} {a / sr:7.2f}-{b / sr:7.2f} s ({r.language}): {r.text.strip()[:70]!r}")
    pin = smoke.model_pin(smoke.ASR_REPO)   # model, revision, weight SHA-256s (eval/refresh.py checks them)
    data = {"song": song, "input": INPUTS["lead"], "window_s": window_s, "sr": sr,
            **{k: pin[k] for k in ("model", "revision", "checkpoint_sha256")},
            "date": date.today().isoformat(), "windows": rows}
    out_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return data


# A window aligner: (audio, sr, text, language, core (lo, hi) s from the audio's start) ->
# list of Word dicts with "text", "start", "end", "confidence" and optional "raw_start"/"raw_end",
# times relative to the audio and inside the core.
def qwen_window_aligner(aligner: Qwen3ForcedAligner, decode: str, opts: dict):
    def align(audio, sr, text, language, core):
        word_list, logits = timestamp_logits(aligner, audio, sr, text, language)
        raw, dec, conf = DECODES[decode](aligner, logits, core, opts)
        del logits
        return [{"text": w, "confidence": None if conf is None else conf[i],
                 "start": dec[2 * i], "end": dec[2 * i + 1],
                 "raw_start": raw[2 * i], "raw_end": raw[2 * i + 1]} for i, w in enumerate(word_list)]
    return align


def mms_window_aligner(mms, word_split):
    """MMS_FA (eval/ctc_align.py) on the same Words as Qwen (qwen-asr's word split)."""
    def align(audio, sr, text, language, core):
        word_list, _ = word_split(text, language)
        return [{"text": w, "start": a, "end": b, "confidence": c}
                for w, (a, b, c) in zip(word_list, mms.align_window(audio, sr, word_list, core))]
    return align


def align_song(align_window, song: str, inp: str, text_data: dict, pad_s: float = 0.0) -> list[dict]:
    """Align each window's text on its audio, padded by pad_s of the neighbouring audio on each side;
    the aligner keeps the times inside the window itself (the padding is cut back off)."""
    audio, sr = smoke.read_mono(song_dir(song) / INPUTS[inp])
    words = []
    for k, win in enumerate(text_data["windows"]):
        if not win["text"] or not win["language"]:
            continue
        a = max(0, round((win["start"] - pad_s) * sr))
        b = min(len(audio), round((win["end"] + pad_s) * sr))
        if b <= a:
            continue   # empty window (nothing between two cuts)
        off = a / sr
        for w in align_window(audio[a:b], sr, win["text"], win["language"],
                              (win["start"] - off, win["end"] - off)):
            row = {"text": w["text"], "window": k,
                   "confidence": None if w["confidence"] is None else round(float(w["confidence"]), 4)}
            for key in ("start", "end", "raw_start", "raw_end"):
                if key in w:
                    row[key] = round(float(off + w[key]), 3)
            words.append(row)
    return words


def write_song(align_window, song: str, inp: str, text_data: dict, pad_s: float, min_s: float,
               setup: dict) -> None:
    """Align one song on one input; write the word list and its respanned twin to <song>/words/."""
    lead, sr = smoke.read_mono(song_dir(song) / INPUTS["lead"])
    t1 = time.time()
    words = align_song(align_window, song, inp, text_data, pad_s)
    runtime = round(time.time() - t1, 2)
    respanned, n_changed = ac.spread_collapsed(words, min_s=min_s, duration_s=len(lead) / sr)
    base = {"song": song, "input": INPUTS[inp], **setup, "windows": text_data["windows"],
            "runtime_s": runtime, "date": date.today().isoformat()}
    stem = f"{inp}_{setup['window']}_{setup['decode']}"
    for name, ws, rs in ((f"{stem}.json", words, False), (f"{stem}_respan.json", respanned, True)):
        (song_dir(song) / "words" / name).write_text(
            json.dumps({**base, "respan": rs, "words": ws}, indent=1, ensure_ascii=False) + "\n")
    zero = sum(w["end"] <= w["start"] for w in words)
    print(f"  {song} {inp}: {len(words)} Words, {zero} zero-length, {n_changed} respanned ({runtime} s)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--songs", nargs="+", default=DEFAULT_SONGS)
    ap.add_argument("--inputs", nargs="+", choices=list(INPUTS), default=list(INPUTS))
    ap.add_argument("--window", type=float, default=30.0, help="max window length, s")
    ap.add_argument("--text", choices=["asr", *FILE_TEXTS], default="asr",
                    help="asr: low-energy windows + Qwen3-ASR text; lines: LRCLIB line windows + "
                         "lyric text (words/lines_<window>s.json from eval/line_windows.py); "
                         "chart, chartlines, chartfull, chartfullchunks: oracle chart text (#31, "
                         "eval/chart_windows.py; chartfull ignores --window)")
    ap.add_argument("--pad", type=float, default=0.0, help="real neighbouring audio per side, s")
    ap.add_argument("--aligner", choices=["qwen", "mms_fa"], default="qwen",
                    help="mms_fa: torchaudio's CTC aligner (#17); --decode/--floor do not apply")
    ap.add_argument("--mms-core", choices=["mask", "clamp"], default="mask",
                    help="mms_fa: keep Words in the window core by masking the padding (#20) or by "
                         "clamping afterwards (#17)")
    ap.add_argument("--romanize", choices=["uroman", "cutlet"], default=None,
                    help="mms_fa: romanize non-Latin Words first (#23); cutlet is Japanese only")
    ap.add_argument("--language", default=None,
                    help="language for the aligner's word split instead of each window's ASR label "
                         "(Qwen3-ASR tags sung German/French/Japanese as English, #22); 'ref' = the "
                         "Reference chart's #LANGUAGE")
    ap.add_argument("--decode", choices=list(DECODES), default="argmax_fix")
    ap.add_argument("--floor", type=float, default=None,
                    help="monotonic decode: per-slot log-prob floor (cost cap); default none")
    args = ap.parse_args(argv)
    min_word_ms = float(load_config()["s03"]["min_word_ms"])
    min_s = min_word_ms / 1000.0
    opts = {"min_word_ms": min_word_ms, "floor": args.floor}
    decode_name = args.decode + (f"_floor{args.floor:g}" if args.floor is not None else "")
    if args.aligner == "mms_fa":
        decode_name = "mms_fa" + ("_clamp" if args.mms_core == "clamp" else "") + \
            (f"_{args.romanize}" if args.romanize else "")
    for song in args.songs:
        for inp in ["lead", *args.inputs]:
            if not (song_dir(song) / INPUTS[inp]).is_file():
                smoke.fail(f"{song_dir(song) / INPUTS[inp]} missing: run the sep chain on {song} first")

    text_file = text_file_of(args.text, args.window)
    aligner_pin = smoke.model_pin(smoke.ALIGNER_REPO) if args.aligner == "qwen" else \
        mms_pin()
    if args.text in FILE_TEXTS:
        texts = {}
        for s in args.songs:
            path = song_dir(s) / "words" / text_file
            if not path.is_file():
                smoke.fail(f"{path} missing: run {FILE_TEXTS[args.text]} on {s} first")
            texts[s] = json.loads(path.read_text())
    else:
        t0 = time.time()
        asr = Qwen3ASRModel.from_pretrained(smoke.model_pin(smoke.ASR_REPO)["path"], **smoke.LOAD_KW)
        try:
            with torch.inference_mode():
                texts = {s: transcribe_windows(asr, s, args.window) for s in args.songs}
        finally:
            del asr
            smoke.release()
        print(f"ASR: {time.time() - t0:.1f} s")
    if args.language:
        for s in args.songs:
            lang = ref_language(s) if args.language == "ref" else args.language
            texts[s] = {**texts[s], "language_override": lang, "windows": [
                {**w, "language": lang} if w["text"] else w for w in texts[s]["windows"]]}
    window_name = window_base(args.text, args.window) + \
        (f"_pad{args.pad:g}" if args.pad else "") + (f"_lang{args.language}" if args.language else "")

    t0 = time.time()
    with Peak() as pk:
        if args.aligner == "qwen":
            aligner = Qwen3ForcedAligner.from_pretrained(aligner_pin["path"], **smoke.LOAD_KW)
            align_window = qwen_window_aligner(aligner, args.decode, opts)
        else:
            import ctc_align
            aligner = ctc_align.MmsAligner(core=args.mms_core, romanize=args.romanize)
            align_window = mms_window_aligner(aligner, word_splitter().encode_timestamp)
        try:
            for song in args.songs:
                for inp in args.inputs:
                    write_song(align_window, song, inp, texts[song], args.pad, min_s, {
                        "window": window_name, "pad_s": args.pad, "decode": decode_name,
                        "decode_opts": opts, "text_from": f"words/{text_file}", "language": args.language, "romanize": args.romanize,
                        **aligner_pin,
                        "qwen_asr": version("qwen-asr"),
                        "dtype": "bfloat16" if args.aligner == "qwen" else "float32"})
        finally:
            if args.aligner == "mms_fa" and aligner.fallbacks:
                print(f"MMS_FA core mask fell back to clamping in {aligner.fallbacks} windows")
            del aligner, align_window
            smoke.release()
    print(f"Aligner ({aligner_pin['model']}): {time.time() - t0:.1f} s incl. loading; "
          f"torch peak {pk.torch_mib} MiB, nvidia-smi peak {pk.smi_mib} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
