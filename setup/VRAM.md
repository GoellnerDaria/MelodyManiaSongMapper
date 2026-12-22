# VRAM and runtime per model

Written by the smoke tests (`setup/smoke/<env>.py`) on `eval/fixtures/short.wav`, one row per model;
a rerun replaces the row. Peaks and runtime cover model build, checkpoint load and inference. *torch peak* = `torch.cuda.max_memory_allocated()`; *nvidia-smi peak* =
the highest `used_memory` of the smoke process sampled every 50 ms (includes the CUDA context and
the caching allocator's reserve; onnxruntime models only show up here).

| Env | Model | torch peak MiB | nvidia-smi peak MiB | runtime s | audio s | date |
| --- | --- | --- | --- | --- | --- | --- |
| sep | HyperACE v2 vocals | 2400 | 3674 | 4.2 | 20.0 | 2026-12-18 |
| sep | becruily deux | 2096 | 2500 | 3.5 | 20.0 | 2026-12-18 |
| sep | becruily karaoke | 2148 | 3332 | 1.6 | 20.0 | 2026-12-18 |
| sep | DeReverb BS-RoFormer | 1291 | 2070 | 2.0 | 20.0 | 2026-12-18 |
| misc | RMVPE (onnxruntime CUDA) | 0 | 776 | 0.8 | 20.0 | 2026-12-18 |
| misc | PESTO | 367 | 766 | 0.3 | 20.0 | 2026-12-18 |
| misc | Beat This! final0 | 166 | 482 | 0.6 | 20.0 | 2026-12-18 |
| asr | Qwen3-ASR-1.7B | 4481 | 4824 | 1.9 | 20.0 | 2026-12-18 |
| asr | Qwen3-ForcedAligner-0.6B | 1917 | 3602 | 0.7 | 20.0 | 2026-12-18 |
| asr | MMS_FA (torchaudio 2.8, word harness #17) | 1672 | 3258 | 4.5 | 984.6 | 2026-12-22 |
