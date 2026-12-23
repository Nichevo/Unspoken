# Unspoken

On-device body language reader. Open a photo or video, or use the live camera, and it tracks
posture, hand gestures, facial expression, gaze and talking, then lists likely cues with
confidence levels and caveats. Nothing leaves the device.

| Where | What works |
|---|---|
| Windows app (`Unspoken-Windows-setup.exe`) | Photos, videos, live webcam, experimental lip reading |
| Android app (`Unspoken-Android.apk`) | Photos, videos, live camera (front or back) |
| Web page (`web/`) | Photos and videos |

Downloads: the **Latest build** release on this repo, rebuilt on every push to `main`.

## Lip reading (Windows, experimental)

1. Run the **Build lip reading model** workflow (Actions tab → Run workflow). It converts
   [Auto-AVSR](https://github.com/mpc001/auto_avsr) to ONNX and attaches `lipreader-model.zip`
   to a draft release that only repo collaborators can see.
2. In the Windows app, press **Install model…** and choose the zip.

English only. Even on clean, front-on test video the model gets about 1 word in 5 wrong;
on everyday footage it does much worse. The model is under a non-commercial research
licence and must not be redistributed.

## Caveats

Single cues are unreliable, readings are clusters and changes from a person's baseline,
and no body language cue detects lies. Get consent before analysing anyone.

## Layout

- `web/` page and tracking code (MediaPipe Tasks Vision, models bundled)
- `src-tauri/` Rust app (Tauri 2). `src/lipread.rs` runs the lip reading model with ONNX Runtime
  and a joint attention + CTC beam search.
- `tools/export_lipreader.py` ONNX export used by the model workflow.

## Build locally

```
npm install
npx tauri dev                       # desktop
npx tauri android init && npx tauri android dev   # Android (needs SDK + NDK)
```
