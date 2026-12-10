# Running MuseTalk v1.5 on Apple Silicon (MPS)

This document describes the macOS/Apple-Silicon compatibility patches and the inference
speed work that went into this branch, plus the measured results.

## Target environment

| Item | Value |
| --- | --- |
| Machine | MacBook Air, Apple M5, 32 GB unified memory |
| OS | macOS 26.6.2 (arm64) |
| Python | 3.12 |
| PyTorch | 2.15.0, MPS backend enabled |
| Model | MuseTalk v1.5 (`musetalkV15/unet.pth`, sd-vae, whisper) |

There is no CUDA on this machine, so everything runs on the MPS backend or on CPU.

## Compatibility patches

1. **Device selection (`scripts/inference.py`)** — CUDA → MPS → CPU fallback instead of
   CUDA-or-CPU only.
2. **`torch.load` weights (`weights_only=False`)** — PyTorch 2.6+ defaults to
   `weights_only=True`, which breaks loading the provided checkpoints (UNet, sd-vae,
   whisper, face-parsing, SFD). Affected files: `musetalk/models/unet.py`,
   `musetalk/whisper/whisper/__init__.py`, `musetalk/utils/face_parsing/__init__.py`,
   `musetalk/utils/face_parsing/resnet.py`,
   `musetalk/utils/face_detection/detection/sfd/sfd_detector.py`.
3. **Face parsing on MPS (`musetalk/utils/face_parsing/__init__.py`)** — the network and
   input tensor now follow the selected device, and non-RGB images are converted before
   inference.
4. **Preprocessing without DWPose (`musetalk/utils/preprocessing.py`)** — DWPose
   (mmpose/mmcv) does not build on arm64 macOS. The replacement uses the bundled SFD
   detector, expands the box upwards by 10% to include the forehead, and applies a
   temporal median filter. Note: the bundled SFD detector only accepts `cpu`/`cuda`,
   so detection itself stays on CPU while UNet/VAE run on MPS.
5. **Frame integrity (`scripts/inference.py`)** — a missed detection or a failed blend
   used to leave a hole in the output PNG sequence. `ffmpeg`'s image sequence reader
   stops at the first missing index, so the video track ended early while the audio kept
   playing (the "freeze after N seconds" symptom). Now:
   - every index is written; a failed blend falls back to the original frame;
   - missing indices are patched before encoding;
   - a `[frame check]` line reports `expected / written / fallback / filled_gap`;
   - encoding uses `-start_number 0`.

## Speed work

Reference measurements on the target machine (M5, 32 GB, macOS 26, torch 2.15 MPS).
Clip: 241 frames, 720x1280, 10 s, `--version v15`.

| Stage | Before this round | After | Speed-up |
| --- | --- | --- | --- |
| VAE latent encode, 241 crops | 44.2 s (fp32, one crop per call) | 23.6 s (fp16, chunked) | 1.9x |
| UNet + VAE decode, 241 frames | 109 s (fp32, batch 8) | 37.1 s (fp16, batch 8) | 2.9x |
| End-to-end, 241 frames | ~240 s | 122 s | ~2.0x |
| Face detection, 724 frames @ 720x1280 | 496 s (per-frame SFD, full resolution) | 47 s (half-resolution, every 3rd frame) | ~10.5x |

Details:

- `torch.inference_mode()` replaces `torch.no_grad()`; on MPS this alone accounts for a
  large part of the loop speed-up.
- fp16 for UNet, VAE and Whisper (default on MPS, `--precision` / `--vae_precision`
  override it). This roughly doubles throughput and halves the weight resident set.
- Face crops are encoded in chunks (`--encode_batch`, default 8) instead of one per call,
  with both the masked and the reference pass batched.
- `--batch_size` defaults to 0 (auto). On this machine 16 frames per batch is no faster
  than 8 while the MPS high-water mark grows by ~4 GiB, so auto picks 8 for >= 24 GB and
  4 below that.
- `torch.mps.empty_cache()` runs after every batch: without it the allocator high-water
  mark keeps climbing, the job starts paging and throughput collapses from ~0.3 s to
  ~9 s per frame.

## Memory footprint

`/usr/bin/time -l`, same 241-frame clip. "Peak footprint" includes MPS allocations,
`[mem]` lines printed by the script report the driver allocation directly.

| Run | Max RSS | Peak footprint | Driver alloc after load |
| --- | --- | --- | --- |
| fp32, batch 8 (before) | 5.0 GB | 12.6 GB | 7.2 GiB |
| fp16, batch 8 (now) | 8.1 GB | 8.3 GB | 4.2 GiB |

- The checkpoint is now loaded on the host (`map_location="cpu"`) and only then moved to
  MPS. Loading it straight onto the device used to leave a second full-size copy cached in
  the allocator, which is why the resident weights dropped from 7.2 to 4.2 GiB.
- Half precision halves the weight footprint again (UNet is 1.8 GiB instead of 3.6 GiB),
  and the fp16 VAE activations keep the latent stage at ~4.3 GiB instead of ~7.3 GiB.
- Long clips still hold every decoded frame in RAM (720x1280 RGB is ~2.6 MB per frame),
  which is the dominant resident cost for 30 s+ footage.

## Quality notes

- fp16 output was compared against the fp32 reference on the same 241 frames: mean PSNR
  45.7 dB, worst frame 44.3 dB, so the precision change is not visible.
- Fixed a regression in the batched latent encoder: the half mask must be applied in
  0..1 image space *before* normalisation. Applying it afterwards left the covered area at
  mid grey instead of black, and the U-Net simply kept that patch, so whole frames came
  out with a flat grey lower face.
- Blending now feathers the jaw mask with a short vertical ramp instead of cutting it with
  a hard horizontal edge, and matches the generated region to the source frame in LAB
  space before pasting. Both remove the visible patch border around the mouth.
- Bounding boxes are refined with dense detections around fast-motion frames (head turns)
  and the temporal median filter uses a shorter window while the head is moving, so the
  crop no longer trails the face during a turn. Static segments keep the long window.
- If the audio is a frame or two shorter than the video, the last audio chunk is repeated
  instead of leaving a duplicated image at the tail, so no frame is frozen at the end.

## Usage

```bash
python -m scripts.inference \
  --inference_config configs/inference/mac_example.yaml \
  --unet_model_path models/musetalkV15/unet.pth \
  --unet_config models/musetalkV15/musetalk.json \
  --version v15 \
  --result_dir ./results/demo \
  --batch_size 8
```

Config format (see `configs/inference/mac_example.yaml`):

```yaml
task_0:
  video_path: "./data/video/yongen.mp4"
  audio_path: "./data/audio/yongen.wav"
```

Output is written to `<result_dir>/<version>/<video_basename>_<audio_basename>.mp4`.
Expect roughly 0.15 s per output frame for the UNet/VAE stage (about 6.7 frames/s) and
about 0.5 s per frame end-to-end including detection, blending and encoding on an M5
with the default fp16 settings.

## Mouth stability and detail (v15 blending)

The v15 face is generated at 256x256 and pasted back into the full frame, so the mouth only
occupies a handful of latent cells. Two artefacts follow from that: the lip edge goes soft
(as if the mouth were deforming while it moves), and because MuseTalk has no temporal model
the raw mouth shape pops between neighbouring frames. The blending stage addresses both.

- `--temporal_smooth` (default `0.18`) blends the current generated crop with the previous
  one inside the parsing mask, weighting only the lower part of the crop so blinks and gaze
  in the upper face stay crisp. This damps frame-to-frame popping in the mouth without
  touching the source pixels outside the mask.
- `--sharpen` (default `0.45`) applies an unsharp mask (sigma 2.6) to the generated pixels
  that are actually pasted. The weight comes from the parsing mask in face-crop space, so
  the untouched source pixels keep their original noise and texture.
- The LAB colour match and the sharpening both read the mask in *face-crop* space now. The
  previous code compared it against the expanded paste mask, the size check never passed and
  the whole colour/sharpening stage silently did nothing on MPS runs.
- The LAB statistics are restored to 8-bit before `cvtColor(LAB2RGB)`: OpenCV expects 0..255
  encoded LAB for `uint8` and 0..100 / -127..127 for `float32`, so passing the float32 form
  produced a black patch whenever the stage did run.

Measured on the same 241-frame 720x1280 clip (24 fps, batch 8, fp16):

| Variant | lip Laplacian variance (mean / median) | jaw brightness | PSNR vs previous build |
| --- | --- | --- | --- |
| previous build | 65.5 / 27.2 | 92.7 | - |
| temporal 0.18 + sharpen 0.45 | 72.3 / 32.4 | 92.5 | 41.1 dB mean, 40.1 dB min |

Lip detail is about 10% crisper while the colour statistics stay unchanged and the frame
still differs only inside the mouth region. Speed is not affected (6.5-6.7 frames/s for the
UNet/VAE stage, peak footprint unchanged at ~8.3 GB).

A lip-only paste mode was prototyped and dropped: pasting the lip classes alone leaves the
jaw from the source frame, so the mouth shape no longer matches the chin and reads as a
sticker. Restricting the blend with an extra lower-face ellipse was also dropped, because
its edge showed up as a rectangle on the cheek during head turns.
