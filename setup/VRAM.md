# VRAM and runtime per model

Written by the smoke tests (`setup/smoke/<env>.py`) on `eval/fixtures/short.wav`, one row per model;
a rerun replaces the row. Peaks and runtime cover model build, checkpoint load and inference. *torch peak* = `torch.cuda.max_memory_allocated()`; *nvidia-smi peak* =
the highest `used_memory` of the smoke process sampled every 50 ms (includes the CUDA context and
the caching allocator's reserve; onnxruntime models only show up here). Rows naming an issue come
from eval runners on full songs instead: peak maxima, runtime and audio summed over the songs.

| Env | Model | torch peak MiB | nvidia-smi peak MiB | runtime s | audio s | date |
| --- | --- | --- | --- | --- | --- | --- |
| sep | HyperACE v2 vocals | 2400 | 3674 | 4.4 | 20.0 | 2026-12-23 |
| sep | becruily deux | 2096 | 2500 | 3.4 | 20.0 | 2026-12-23 |
| sep | becruily karaoke | 2148 | 3332 | 1.5 | 20.0 | 2026-12-23 |
| sep | DeReverb BS-RoFormer | 1291 | 2070 | 1.9 | 20.0 | 2026-12-23 |
| misc | RMVPE (onnxruntime CUDA) | 0 | 776 | 0.8 | 20.0 | 2026-12-18 |
| misc | PESTO | 367 | 766 | 0.3 | 20.0 | 2026-12-18 |
| misc | Beat This! final0 | 166 | 482 | 0.6 | 20.0 | 2026-12-18 |
| asr | Qwen3-ASR-1.7B | 4481 | 4824 | 1.9 | 20.0 | 2026-12-18 |
| asr | Qwen3-ForcedAligner-0.6B | 1917 | 3602 | 0.7 | 20.0 | 2026-12-18 |
| asr | MMS_FA (torchaudio 2.8, word harness #17) | 1672 | 3258 | 4.5 | 984.6 | 2026-12-22 |
| sep | HyperACE v2 vocals (full songs, #19) | 2850 | 4002 | 1137.3 | 20286.2 | 2026-12-23 |
| sep | becruily deux (full songs, #19) | 2558 | 3292 | 1236.0 | 20286.2 | 2026-12-23 |
| sep | becruily karaoke (full songs, #19) | 2557 | 3706 | 986.2 | 20286.2 | 2026-12-23 |
| sep | DeReverb BS-RoFormer (full songs, #19) | 1617 | 2340 | 888.2 | 20286.2 | 2026-12-23 |
