"""#14: what do the aligner's class distributions at the <timestamp> slots look like?

    envs/asr/bin/python eval/inspect_logits.py check                # asr env: copy == package align()
    envs/asr/bin/python eval/inspect_logits.py dump [--window 30]   # asr env: logits -> npz
    uv run python eval/inspect_logits.py report [--window 30]       # root env: statistics vs. truth

dump: for each harness song (eval/align_words.py DEFAULT_SONGS) and each window of
words/asr_<w>s.json, the log-softmax over the 80 ms classes at every slot on the Dry lead
-> <song dir>/words/logits_dry_<w>s.npz (one array per window, plus the word list).
report: per slot: peak probability, entropy, number of modes; rank and probability of the class that
holds the true time (truth from eval/words.py: hand labels for the clip, chart onsets for songs);
for slots that fix_timestamp drops (out of order), the best class inside the in-order range; and the
probability mass past the window's end.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

SEG_S = 0.08   # timestamp_segment_time of the checkpoint (config.json), 80 ms
SONGS = ["clip", "kpop-demon-hunters-huntr-x-what-it-sounds-like", "coldplay-viva-la-vida"]


def song_dir(song: str) -> Path:
    return ROOT / "work" / ("_smoke" if song == "clip" else f"_test/{song}")


def npz_path(song: str, window: float) -> Path:
    return song_dir(song) / "words" / f"logits_dry_{window:g}s.npz"


# --- dump (asr env) --------------------------------------------------------------------------
def dump(window: float) -> None:
    import torch
    from qwen_asr import Qwen3ForcedAligner

    import align_words as aw
    smoke = aw.smoke
    aligner = Qwen3ForcedAligner.from_pretrained(smoke.model_pin(smoke.ALIGNER_REPO)["path"], **smoke.LOAD_KW)
    try:
        for song in SONGS:
            asr = json.loads((song_dir(song) / "words" / f"asr_{window:g}s.json").read_text())
            audio, sr = smoke.read_mono(song_dir(song) / aw.INPUTS["dry"])
            arrays, meta = {}, []
            for k, win in enumerate(asr["windows"]):
                if not win["text"] or not win["language"]:
                    continue
                a, b = round(win["start"] * sr), round(win["end"] * sr)
                words, logits = aw.timestamp_logits(aligner, audio[a:b], sr, win["text"], win["language"])
                arrays[f"w{k}"] = torch.log_softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float32)
                meta.append({"key": f"w{k}", "start": win["start"], "end": win["end"], "words": words})
                del logits
            np.savez_compressed(npz_path(song, window), meta=json.dumps(meta), **arrays)
            print(f"{song}: {len(meta)} windows -> {npz_path(song, window).relative_to(ROOT)}")
    finally:
        del aligner
        smoke.release()


def check() -> int:
    """Regression check: the harness forward pass + argmax_fix gives exactly qwen-asr's align()
    times on the clip (Lead and Dry lead, text from work/_smoke/02_asr.json). Exit 1 if not."""
    import torch
    from qwen_asr import Qwen3ForcedAligner

    import align_words as aw
    smoke = aw.smoke
    asr = json.loads((song_dir("clip") / "02_asr.json").read_text())
    aligner = Qwen3ForcedAligner.from_pretrained(smoke.model_pin(smoke.ALIGNER_REPO)["path"], **smoke.LOAD_KW)
    bad = 0
    try:
        for inp in ("lead", "dry"):
            audio, sr = smoke.read_mono(song_dir("clip") / aw.INPUTS[inp])
            with torch.inference_mode():
                pkg = [(it.text, it.start_time, it.end_time)
                       for it in aligner.align((audio, sr), asr["text"], asr["language"])[0].items]
            words, logits = aw.timestamp_logits(aligner, audio, sr, asr["text"], asr["language"])
            _, dec, _ = aw.decode_argmax_fix(aligner, logits, (0.0, len(audio) / sr), {})
            ours = [(w, float(dec[2 * i]), float(dec[2 * i + 1])) for i, w in enumerate(words)]
            same = ours == pkg
            bad += not same
            print(f"{inp}: {len(ours)} Words, {'identical' if same else 'DIFFERENT'} to align()")
    finally:
        del aligner
        smoke.release()
    return 1 if bad else 0


# --- analysis (pure numpy) -------------------------------------------------------------------
def lis_kept(values: np.ndarray) -> np.ndarray:
    """Which slots fix_timestamp keeps: a longest non-decreasing subsequence (same tie rule)."""
    v = values.tolist()
    n = len(v)
    dp, parent = [1] * n, [-1] * n
    for i in range(1, n):
        for j in range(i):
            if v[j] <= v[i] and dp[j] + 1 > dp[i]:
                dp[i], parent[i] = dp[j] + 1, j
    kept = np.zeros(n, dtype=bool)
    idx = dp.index(max(dp)) if n else -1
    while idx != -1:
        kept[idx] = True
        idx = parent[idx]
    return kept


def n_modes(p: np.ndarray, rel: float = 0.1, min_sep: int = 3) -> int:
    """Number of separated peaks with probability >= rel * the top one."""
    cand = np.flatnonzero(p >= rel * p.max())
    if len(cand) == 0:
        return 0
    return 1 + int((np.diff(cand) > min_sep).sum())


def slot_stats(lp: np.ndarray, window_len_s: float) -> list[dict]:
    """Per slot statistics of one window's log-probs [slots, classes]."""
    p = np.exp(lp)
    am = lp.argmax(1)
    kept = lis_kept(am)
    last_class = int(np.floor(window_len_s / SEG_S))
    out = []
    for i in range(len(lp)):
        row = {"slot": i, "argmax": int(am[i]), "p_max": float(p[i].max()),
               "entropy": float(-(p[i] * lp[i]).sum()), "modes": n_modes(p[i]),
               "mass_past_end": float(p[i, last_class + 1:].sum()), "in_order": bool(kept[i])}
        if not kept[i]:
            lo = max([am[j] for j in range(i) if kept[j]], default=0)
            hi = min([am[j] for j in range(i + 1, len(lp)) if kept[j]], default=lp.shape[1] - 1)
            if lo <= hi:
                best = lo + int(p[i, lo:hi + 1].argmax())
                row["best_in_order"] = best
                row["p_best_in_order"] = float(p[i, best])
        out.append(row)
    return out


def truth_class_stats(lp: np.ndarray, t_rel_s: float) -> dict:
    """Rank (0 = argmax) and probability of the class that holds the true time; mass within ±2 classes."""
    p = np.exp(lp)
    c = int(round(t_rel_s / SEG_S))
    c = min(max(c, 0), len(p) - 1)
    rank = int((p > p[c]).sum())
    return {"true_class": c, "rank": rank, "p_true": float(p[c]),
            "p_true_pm2": float(p[max(0, c - 2):c + 3].sum())}


def report(window: float) -> None:
    import metrics
    import words as wh

    slots, truths = [], []
    for song in SONGS:
        path = npz_path(song, window)
        if not path.is_file():
            print(f"skip {song}: {path} missing (run dump first)")
            continue
        z = np.load(path)
        truth, lang = wh.truth_for(song)
        for m in json.loads(str(z["meta"])):
            lp = z[m["key"]]
            st = slot_stats(lp, m["end"] - m["start"])
            for r in st:
                r["song"], r["window"] = song, m["key"]
            slots += st
            # truth per slot: match this window's Words to the truth Words inside the window
            tw = [t for t in truth if m["start"] - 1.0 <= t[1] < m["end"] + 1.0]
            rt = [(tok, k) for k, t in enumerate(tw) for tok in metrics.normalize_words(t[0], lang)]
            et = [(tok, k) for k, w in enumerate(m["words"]) for tok in metrics.normalize_words(w, lang)]
            seen = set()
            for i, j in metrics._match_words([t for t, _ in rt], [t for t, _ in et]):
                ti, ei = rt[i][1], et[j][1]
                if ei in seen:
                    continue
                seen.add(ei)
                for side, t_abs in (("start", tw[ti][1]), ("end", tw[ti][2])):
                    if t_abs is None:
                        continue
                    s = 2 * ei + (side == "end")
                    r = truth_class_stats(lp[s], t_abs - m["start"])
                    r |= {"song": song, "side": side, "in_order": st[s]["in_order"], "p_max": st[s]["p_max"],
                          "argmax_err_s": abs(st[s]["argmax"] * SEG_S - (t_abs - m["start"]))}
                    if "best_in_order" in st[s]:
                        r["best_in_order_err_s"] = abs(st[s]["best_in_order"] * SEG_S - (t_abs - m["start"]))
                    truths.append(r)
    print_report(slots, truths)
    print_confidence(truths)
    out = ROOT / "work" / "_test" / f"logit_report_{window:g}s.json"
    out.write_text(json.dumps({"slots": slots, "truth": truths}, default=float) + "\n")
    print(f"\nper-slot rows -> {out.relative_to(ROOT)}")


def _q(x, qs=(10, 50, 90)) -> str:
    return " / ".join(f"{np.percentile(x, q):.2f}" for q in qs) if len(x) else "–"


def print_report(slots: list[dict], truths: list[dict]) -> None:
    for song in SONGS + ["all"]:
        ss = [s for s in slots if song in ("all", s["song"])]
        tt = [t for t in truths if song in ("all", t["song"])]
        if not ss:
            continue
        ok = [s for s in ss if s["in_order"]]
        bad = [s for s in ss if not s["in_order"]]
        print(f"\n## {song}: {len(ss)} slots, {len(bad)} out of order (dropped by fix_timestamp)")
        for name, grp in (("in order", ok), ("out of order", bad)):
            if grp:
                print(f"  {name:13s} p_max p10/50/90 {_q([s['p_max'] for s in grp])}, "
                      f"entropy {_q([s['entropy'] for s in grp])} nats, "
                      f"multimodal {np.mean([s['modes'] > 1 for s in grp]):.0%}, "
                      f"mass past end median {np.median([s['mass_past_end'] for s in grp]):.3f} "
                      f"(> 0.5: {sum(s['mass_past_end'] > 0.5 for s in grp)})")
        alt = [s for s in bad if "p_best_in_order" in s]
        if alt:
            ratio = np.array([s["p_best_in_order"] / s["p_max"] for s in alt])
            print(f"  out of order, best in-order class / argmax prob: p10/50/90 {_q(ratio)}; "
                  f">= 0.5: {np.mean(ratio >= 0.5):.0%}, >= 0.1: {np.mean(ratio >= 0.1):.0%} "
                  f"({len(alt)} slots with a non-empty in-order range)")
        for side in ("start", "end"):
            for name, sel in (("in order", True), ("out of order", False)):
                g = [t for t in tt if t["side"] == side and t["in_order"] == sel]
                if not g:
                    continue
                rank = np.array([t["rank"] for t in g])
                line = (f"  truth {side:5s} {name:13s} n={len(g):4d}: rank 0 {np.mean(rank == 0):.0%}, "
                        f"<= 2 {np.mean(rank <= 2):.0%}, <= 10 {np.mean(rank <= 10):.0%}; "
                        f"p_true median {np.median([t['p_true'] for t in g]):.3f}, "
                        f"p(±160 ms) median {np.median([t['p_true_pm2'] for t in g]):.3f}; "
                        f"argmax err median {np.median([t['argmax_err_s'] for t in g]) * 1000:.0f} ms")
                bo = [t["best_in_order_err_s"] for t in g if "best_in_order_err_s" in t]
                if bo:
                    line += (f", best in-order err median {np.median(bo) * 1000:.0f} ms, "
                             f"<= 300 ms {np.mean(np.array(bo) <= 0.3):.0%} "
                             f"(argmax <= 300 ms {np.mean([t['argmax_err_s'] <= 0.3 for t in g if 'best_in_order_err_s' in t]):.0%})")
                print(line)


def print_confidence(truths: list[dict]) -> None:
    """Is a peaked slot also a right slot? Argmax error of truth starts by peak probability."""
    print("\n## argmax error of truth starts by the slot's peak probability (all songs)")
    for lo, hi in ((0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 1.01)):
        g = [t for t in truths if t["side"] == "start" and lo <= t["p_max"] < hi]
        if g:
            err = np.array([t["argmax_err_s"] for t in g])
            print(f"  p_max {lo:.1f}-{min(hi, 1):.1f}: n={len(g):4d}, in order {np.mean([t['in_order'] for t in g]):.0%}, "
                  f"err median {np.median(err) * 1000:.0f} ms, <= 300 ms {np.mean(err <= 0.3):.0%}, "
                  f"> 1 s {np.mean(err > 1):.0%}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["check", "dump", "report"])
    ap.add_argument("--window", type=float, default=30.0)
    args = ap.parse_args(argv)
    if args.cmd == "check":
        return check()
    (dump if args.cmd == "dump" else report)(args.window)
    return 0


if __name__ == "__main__":
    sys.exit(main())
