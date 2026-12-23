"""eval/refresh.py: which dev artifacts are missing, stale or current (#30)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import refresh  # noqa: E402


def test_missing_output_is_missing():
    st = refresh.decide(sidecar=None, expected={"overlap": 2}, missing=["01_lead.wav"])
    assert st.state == "missing"
    assert "01_lead.wav" in st.reasons[0]


def test_changed_param_is_stale_and_names_old_and_new():
    st = refresh.decide(sidecar={"overlap": 2, "date": "2026-12-23"}, expected={"overlap": 4},
                        missing=[])
    assert st.state == "stale"
    assert st.reasons == ["overlap: 2 -> 4"]


def test_matching_sidecar_is_current_and_extra_fields_are_ignored():
    side = {"overlap": 2, "checkpoint_sha256": {"a.ckpt": "abc"}, "runtime_s": 3.1}
    st = refresh.decide(sidecar=side, expected={"overlap": 2, "checkpoint_sha256": {"a.ckpt": "abc"}},
                        missing=[])
    assert st.state == "current"


def test_field_missing_from_sidecar_is_stale():
    st = refresh.decide(sidecar={}, expected={"checkpoint_sha256": {"a.ckpt": "abc"}}, missing=[])
    assert st.state == "stale"


def test_input_newer_than_output_is_stale():
    st = refresh.decide(sidecar={"overlap": 2}, expected={"overlap": 2}, missing=[],
                        output_mtime=100.0, input_mtimes={"01_lead.wav": 200.0, "meta.json": 50.0})
    assert st.state == "stale"
    assert st.reasons == ["01_lead.wav is newer"]


def test_older_inputs_keep_it_current():
    st = refresh.decide(sidecar={}, expected={}, missing=[], output_mtime=100.0,
                        input_mtimes={"01_lead.wav": 99.0})
    assert st.state == "current"


from vm.models import Pin  # noqa: E402

PINS = [Pin("HyperACE v2 vocals", "r", "1", "v2_voc/x.ckpt", "sep/hyperace_v2_voc/x.ckpt", "h1", "-"),
        Pin("HyperACE v2 vocals", "r", "1", "v2_voc/config.yaml", "sep/hyperace_v2_voc/config.yaml",
            "c1", "-"),
        Pin("becruily deux", "r", "1", "d.ckpt", "sep/becruily_deux/d.ckpt", "h2", "-"),
        Pin("becruily karaoke", "r", "1", "k.ckpt", "sep/karaoke/k.ckpt", "h3", "-"),
        Pin("DeReverb", "r", "1", "r.ckpt", "sep/dereverb/r.ckpt", "h4", "-"),
        Pin("Qwen3-ASR-1.7B", "Qwen/Qwen3-ASR-1.7B", "rev", "model.safetensors",
            "hf/Qwen/Qwen3-ASR-1.7B/model.safetensors", "h5", "-")]
CFG = {"s01": {"vocal_models": ["hyperace_v2_voc", "becruily_deux"], "overlap": 2},
       "s03": {"min_word_ms": 40}}


def test_separation_expects_config_models_overlap_and_pinned_checkpoints():
    exp = refresh.expected_separate(CFG, PINS)
    assert exp == {"vocal_models": ["hyperace_v2_voc", "becruily_deux"], "overlap": 2,
                   "checkpoint_sha256": {"hyperace_v2_voc": "h1", "becruily_deux": "h2",
                                         "karaoke": "h3", "dereverb": "h4"}}


def test_changing_s01_overlap_makes_an_old_separation_stale():
    old = refresh.expected_separate(CFG, PINS)
    new_cfg = {**CFG, "s01": {**CFG["s01"], "overlap": 4}}
    st = refresh.decide(old, refresh.expected_separate(new_cfg, PINS), missing=[])
    assert st.state == "stale" and st.reasons == ["overlap: 2 -> 4"]


MMS = Pin("MMS_FA", "https://dl.example/model.pt", "-", "model.pt", "torchaudio/mms_fa/model.pt",
          "h6", "-")
ALIGNER = Pin("Qwen3-ForcedAligner-0.6B", "Qwen/Qwen3-ForcedAligner-0.6B", "arev",
              "model.safetensors", "hf/Qwen/Qwen3-ForcedAligner-0.6B/model.safetensors", "h7", "-")


def test_mms_word_list_expects_the_header_align_words_writes():
    # header fields of work/_dev/adele-someone-like-you/words/dry_10s_pad0.5_langref_mms_fa.json
    wc = refresh.WordConfig("asr10-mms", text="asr", window=10, aligner="mms_fa")
    assert refresh.expected_words(wc, CFG, [*PINS, MMS]) == {
        "window": "10s_pad0.5_langref", "pad_s": 0.5, "decode": "mms_fa",
        "decode_opts": {"min_word_ms": 40.0, "floor": None}, "text_from": "words/asr_10s.json",
        "language": "ref", "romanize": None, "model": "torchaudio MMS_FA",
        "checkpoint_sha256": {"model.pt": "h6"}, "dtype": "float32"}
    assert wc.stem("dry") == "dry_10s_pad0.5_langref_mms_fa"


def test_qwen_lines_word_list_expects_monotonic_header_with_revision():
    wc = refresh.WordConfig("lines20-qwen", text="lines", window=20, aligner="qwen",
                            decode="monotonic")
    exp = refresh.expected_words(wc, CFG, [*PINS, ALIGNER])
    assert exp["window"] == "lines20s_pad0.5_langref"
    assert exp["decode"] == "monotonic" and exp["dtype"] == "bfloat16"
    assert exp["text_from"] == "words/lines_20s.json"
    assert (exp["model"], exp["revision"]) == ("Qwen/Qwen3-ForcedAligner-0.6B", "arev")
    assert exp["checkpoint_sha256"] == {"model.safetensors": "h7"}
    assert wc.stem("lead") == "lead_lines20s_pad0.5_langref_monotonic"


def test_romanized_mms_names_the_romanizer_and_applies_to_japanese_only():
    wc = refresh.WordConfig("asr10-mms-cutlet", text="asr", window=10, aligner="mms_fa",
                            romanize="cutlet", languages=("Japanese",))
    assert refresh.expected_words(wc, CFG, [*PINS, MMS])["decode"] == "mms_fa_cutlet"
    assert wc.applies("Japanese") and not wc.applies("English")


def test_s03_min_word_ms_is_a_word_list_dependency():
    wc = refresh.WordConfig("asr10-mms", text="asr", window=10, aligner="mms_fa")
    cfg = {**CFG, "s03": {"min_word_ms": 60}}
    assert refresh.expected_words(wc, cfg, [MMS])["decode_opts"]["min_word_ms"] == 60.0


DEPS = {"separate": [], "asr": ["separate"], "lrclib": ["asr"], "lines": ["lrclib", "asr"],
        "align": ["separate", "lines"]}
S = refresh.Status


def test_stale_upstream_makes_current_downstream_stale_and_waiting():
    out = refresh.propagate({"separate": S("stale", ["overlap: 2 -> 4"]), "asr": S("current"),
                             "lrclib": S("current"), "lines": S("current"), "align": S("current")},
                            DEPS)
    assert out["asr"].state == "stale" and out["asr"].waits == ["separate"]
    assert out["align"].state == "stale" and out["align"].waits == ["separate", "lines"]
    assert out["separate"].waits == []


def test_unavailable_lyrics_make_their_downstream_not_applicable():
    out = refresh.propagate({"separate": S("current"), "asr": S("current"),
                             "lrclib": S("unavailable", ["404"]), "lines": S("missing"),
                             "align": S("missing")}, DEPS)
    assert out["lines"].state == "n/a" and out["align"].state == "n/a"


def test_missing_downstream_of_missing_upstream_stays_missing_and_waits():
    out = refresh.propagate({"separate": S("missing"), "asr": S("missing"), "lrclib": S("missing"),
                             "lines": S("missing"), "align": S("missing")}, DEPS)
    assert out["asr"].state == "missing" and out["asr"].waits == ["separate"]
    assert not refresh.runnable(out["asr"]) and refresh.runnable(out["separate"])


def test_absent_field_equals_an_expected_none():
    # older word lists predate the "romanize" field; absent meant no romanizer
    assert refresh.decide(sidecar={}, expected={"romanize": None}, missing=[]).state == "current"
