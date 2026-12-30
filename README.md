# KhmerDub Studio Mobile — Android APK Project

Standalone Kivy + Buildozer Android project mirroring the core **Transcribe → Translate with Google → Render** workflow of `Khmer_Dub_Studio.py`, designed to compile into an `.apk` automatically using **GitHub Actions** (no local Android SDK required).

## Features
1. **Transcribe (Google Gemini API):** Uploads/sends audio or video to Gemini (`gemini-2.5-flash` / `gemini-2.5-flash-lite` / `gemini-flash-latest`) and outputs `[start - end] [M]/[F] text` lines.
2. **Translate with Google:**
   - **Google Gemini AI** with Cambodian drama dubbing styles (`រឿងចិនបុរាណ & សម័យ`, `រឿងចិនបុរាណ`, `រឿងចិនសម័យ`, `និយាយធម្មជាតិ`, `ផ្លូវការ`, `ខ្លីងាយស្រួលបញ្ចូលសំឡេង`).
   - **Google Translate (Free)** without needing an API key.
3. **Render (Khmer TTS + Video Merge):**
   - Generates Khmer speech via `edge-tts` (`km-KH-PisethNeural` for `[M]`, `km-KH-SreymomNeural` for `[F]`).
   - Exports timestamped Khmer `.srt` subtitles to `/Download/KhmerDubStudio/`.
   - Merges dubbed audio into the MP4 (and optionally burns subtitles) when `ffmpeg` is available on the device.

## How to Build the `.apk` (via GitHub Actions)
1. Create a new repository on GitHub.
2. Upload all files from this folder (including `.github/workflows/build_apk.yml`).
3. Open the **Actions** tab on GitHub and wait for **Build Android APK** to finish (~10–15 minutes on the first run).
4. Download the **KhmerDubStudio-APK** artifact `.zip`, unzip it, and install the `.apk` on your Android phone.

## Important Note About FFmpeg & Khmer Fonts on Android
- To enable full **on-device MP4 audio/video merging** inside the APK without changing this Python setup, install **Termux** (`pkg install ffmpeg`) or bundle a static Android `arm64-v8a` `ffmpeg` binary. Without FFmpeg, the app still transcribes, translates, generates every Khmer MP3 clip, and saves the `.srt` file cleanly.
- To render Khmer characters cleanly in Kivy UI labels/buttons on Android, place a Khmer `.ttf` font (e.g. `NotoSansKhmer-Regular.ttf`) in the project folder and reference it via `font_name`.
