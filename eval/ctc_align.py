"""#17: CTC forced alignment with torchaudio's MMS_FA bundle, as a comparison to Qwen3-ForcedAligner.

Used by eval/align_words.py --aligner mms_fa (env asr; torchaudio 2.8 still has
torchaudio.functional.forced_align and pipelines.MMS_FA). Weights: $VM_MODELS/torchaudio/mms_fa/model.pt,
pinned in setup/PINS.md (CC-BY-NC-4.0). CTC alignment is monotonic by construction, on 20 ms frames.

Text: MMS_FA's dictionary is lowercase a-z plus "'". Words are lowercased and accents stripped
(NFKD); MMS_FA expects uroman for non-Latin scripts, which is not installed, so this module only
serves Latin-script songs. A Word with no letter left (e.g. "2") is not aligned and gets a
zero-length span at the previous Word's end.

Core (#20): the window is padded with real neighbouring audio (#16), but Words must lie in the
window itself (the core). core="mask" (default) lets frames outside the core emit only blank
(vm/ctc_core.py), so the CTC path keeps every Word inside it; core="clamp" (the #17 behaviour)
aligns on the whole padded window and clamps afterwards, which collapses a Word placed in the
padding onto the core's edge. If the core has fewer frames than the text needs, mask falls back to
clamp for that window (counted in fallbacks).
"""
from __future__ import annotations

import unicodedata

import numpy as np
import torch
import torchaudio
from torchaudio.pipelines import MMS_FA

from vm.ctc_core import core_frames, mask_outside_core, min_frames
from vm.paths import models_dir

SR = MMS_FA.sample_rate   # 16 kHz
WEIGHTS = "torchaudio/mms_fa/model.pt"


class MmsAligner:
    def __init__(self, device: str = "cuda", core: str = "mask"):
        if core not in ("mask", "clamp"):
            raise ValueError(f"core must be mask or clamp, not {core!r}")
        self.core = core
        self.fallbacks = 0   # windows where mask fell back to clamp (core too short for the text)
        path = models_dir() / WEIGHTS
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: run setup/download_models.sh")
        # load_state_dict_from_url finds the pinned file in model_dir and downloads nothing
        self.model = MMS_FA.get_model(with_star=False, dl_kwargs={
            "model_dir": str(path.parent), "file_name": path.name}).to(device).eval()
        self.dictionary = MMS_FA.get_dict(star=None)
        self.tokenizer = MMS_FA.get_tokenizer()
        self.aligner = MMS_FA.get_aligner()
        self.device = device

    def normalize(self, word: str) -> str:
        s = unicodedata.normalize("NFKD", word.lower().replace("’", "'"))
        return "".join(ch for ch in s if ch in self.dictionary and ch != "-")

    @torch.inference_mode()
    def align_window(self, audio: np.ndarray, sr: int, word_list: list[str],
                     core: tuple[float, float]) -> list[tuple[float, float, float | None]]:
        """(start s, end s, confidence) per Word, relative to the audio, inside core."""
        wave = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
        wave = torchaudio.functional.resample(wave, sr, SR).to(self.device)
        emission, _ = self.model(wave)
        norm = [self.normalize(w) for w in word_list]
        keep = [i for i, w in enumerate(norm) if w]
        out: list[tuple[float, float, float | None]] = [(0.0, 0.0, None)] * len(word_list)
        if keep:
            tokens = self.tokenizer([norm[i] for i in keep])
            frame_s = wave.size(1) / emission.size(1) / SR
            em = emission[0]
            if self.core == "mask":
                first, last = core_frames(core, frame_s, em.size(0))
                if last - first >= min_frames(tokens):
                    em = torch.from_numpy(mask_outside_core(
                        em.float().cpu().numpy(), first, last, self.dictionary["-"])).to(em.device)
                else:
                    self.fallbacks += 1
            spans = self.aligner(em, tokens)
            for i, sp in zip(keep, spans):   # mask: inside the core already; clip only rounds
                a = float(np.clip(sp[0].start * frame_s, *core))
                b = float(np.clip(sp[-1].end * frame_s, *core))
                conf = float(np.mean([t.score for t in sp]))
                out[i] = (a, b, conf)
        prev = core[0]
        for i in range(len(out)):   # unaligned Words: zero-length at the previous Word's end
            if i not in keep:
                out[i] = (prev, prev, None)
            prev = out[i][1]
        del emission
        return out
