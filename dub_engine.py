"""
KhmerDub Studio Mobile — Core Backend Engine (Android / Cross-Platform)
Handles:
  1. Audio extraction (FFmpeg) & Transcribe via Google Gemini API (with [M]/[F] & timestamps)
  2. Translate via Google Gemini API (Cambodian dubbing style) OR Google Translate (free GTX)
  3. Khmer TTS via Edge-TTS (km-KH-PisethNeural & km-KH-SreymomNeural)
  4. SRT generation & timestamp-synced FFmpeg audio mixing / video muxing
"""

import array
import asyncio
import base64
import json
import os
import re
import shutil
import ssl
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave

try:
    import edge_tts
except ImportError:
    edge_tts = None

# Android gives Python no CA certificates, so load certifi's into every urlopen call
try:
    import certifi

    _ca_bundle = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", _ca_bundle)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", _ca_bundle)
    _ssl_context = ssl.create_default_context(cafile=_ca_bundle)
    urllib.request.install_opener(
        urllib.request.build_opener(urllib.request.HTTPSHandler(context=_ssl_context))
    )
except ImportError:
    pass

MALE_VOICE_ID = "km-KH-PisethNeural"
FEMALE_VOICE_ID = "km-KH-SreymomNeural"

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-flash-latest",
]

TRANSLATION_ENGINES = [
    "Google Gemini AI (Dubbing Quality)",
    "Google Translate (Free - No Key)",
]

TRANSLATION_STYLES = [
    "រឿងចិនបុរាណ & សម័យ",
    "រឿងចិនបុរាណ",
    "រឿងចិនសម័យ",
    "និយាយធម្មជាតិ",
    "ផ្លូវការ",
    "ខ្លីងាយស្រួលបញ្ចូលសំឡេង",
]

VOICE_MODES = [
    "Auto [M]/[F] (Piseth & Sreymom)",
    "Alternating (Male/Female)",
    "Piseth Only (Male)",
    "Sreymom Only (Female)",
]

TIMED_LINE_RE = re.compile(r"^\[([^\[\]-]+)\s*-\s*([^\[\]]+)\]\s*(.+)$")
SPEAKER_TAG_RE = re.compile(
    r"^(?:\s*\[(BORA|DARA|BOPHA|YM|YF|OM|OF|M|F)\]|\s*\((BORA|DARA|BOPHA|YM|YF|OM|OF|M|F)\)|\s*(BORA|DARA|BOPHA|YM|YF|OM|OF|M|F)\s*:)+\s*",
    re.IGNORECASE,
)
ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200D\uFEFF]")
SKIP_MARKER_RE = re.compile(r"^\[?\s*(?:SKIP|NO_TRANSLATE|SFX)\s*\]?$", re.IGNORECASE)


def parse_timestamp(ts_str):
    ts = (ts_str or "").strip().replace(",", ".")
    if ":" in ts:
        parts = [float(p) for p in ts.split(":")]
        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
        if len(parts) == 2:
            return parts[0] * 60 + parts[1]
    return max(0.0, float(ts))


def format_srt_time(seconds):
    total_ms = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def strip_speaker_tag(text):
    raw = ZERO_WIDTH_RE.sub("", text or "").strip()
    m = SPEAKER_TAG_RE.match(raw)
    tag = None
    if m:
        g = next((x.upper() for x in m.groups() if x), None)
        tag = f"[{g}]" if g else None
        raw = SPEAKER_TAG_RE.sub("", raw).strip()
    return tag, raw



def _clean_timed_line(line):
    s = (line or "").strip()
    if not s or s.startswith("```"):
        return ""
    # Strip markdown bullets, numbering, and bold markers around timestamps
    s = re.sub(r"^(?:[-*•]+\s+|\d+[.)]\s+)", "", s)
    s = s.replace("**", "").strip()
    return s


def parse_timed_lines(raw_text):
    entries = []
    for line in (raw_text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        m = TIMED_LINE_RE.match(s)
        if m:
            try:
                start_s = max(0.0, parse_timestamp(m.group(1)))
                end_s = max(start_s + 0.15, parse_timestamp(m.group(2)))
                body = m.group(3).strip()
                if body:
                    entries.append((start_s, end_s, body))
            except ValueError:
                continue
    return entries


def normalize_khmer_terms(text):
    if not text or not re.search(r"[\u1780-\u17FF]", text):
        return text
    text = re.sub(r"(?<![A-Za-z])SSS(?![A-Za-z])", "អេសអេសអេស", text)
    text = re.sub(r"(?<![A-Za-z])SS(?![A-Za-z])", "អេសអេស", text)
    text = re.sub(r"(?<![A-Za-z])S(?![A-Za-z])", "អេស", text)
    text = re.sub(r"(?<![A-Za-z])boss(?![A-Za-z])", "មេ", text, flags=re.IGNORECASE)
    return text.strip()


def style_instruction(style_name):
    if style_name == "រឿងចិនបុរាណ":
        return (
            "Translate like authentic Cambodian TV dubbing for Chinese historical/Wuxia/Xianxia dramas "
            "(ខ្ញុំម្ចាស់, ព្រះអង្គ, លោកម្ចាស់, ម្ចាស់បង, សិស្សប្អូន, ព្រឹទ្ធាចារ្យ, កម្លាំងផ្ទៃក្នុង, និកាយ)."
        )
    if style_name == "រឿងចិនសម័យ":
        return (
            "Translate like authentic Cambodian TV dubbing for modern Chinese dramas using everyday spoken Khmer "
            "(ខ្ញុំ, បង, អូន, ឯង, លោកប្រធាន, ចៅហ្វាយ, ហ្នឹងហើយ, អ៊ីចឹងមែនទេ)."
        )
    if style_name == "ផ្លូវការ":
        return "Use clear, polite, natural Khmer suitable for narration and documentaries."
    if style_name == "ខ្លីងាយស្រួលបញ្ចូលសំឡេង":
        return "Adapt into short, punchy spoken Khmer that fits tight dubbing time slots effortlessly."
    return (
        "Translate like authentic Cambodian voice-dubbing for Chinese dramas, matching historical or modern tone "
        "naturally with emotional flow—never stiff word-for-word translation."
    )


def _android_native_lib_dir():
    try:
        from jnius import autoclass
        PythonActivity = autoclass("org.kivy.android.PythonActivity")
        return str(PythonActivity.mActivity.getApplicationInfo().nativeLibraryDir)
    except Exception:
        return ""


def _find_bundled_binary(name):
    native_dir = _android_native_lib_dir()
    if native_dir:
        for fname in (f"lib{name}.so", name):
            p = os.path.join(native_dir, fname)
            if os.path.isfile(p):
                return p
    found = shutil.which(name)
    if found:
        return found
    for candidate in (
        f"/data/data/com.termux/files/usr/bin/{name}",
        f"/system/bin/{name}",
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def find_ffmpeg():
    """Find bundled Android libffmpeg.so first, then PATH/system fallbacks (no Termux required)."""
    return _find_bundled_binary("ffmpeg")


def find_ffprobe():
    """Find bundled Android libffprobe.so first, then PATH/system fallbacks."""
    return _find_bundled_binary("ffprobe")


class KhmerDubEngine:
    def __init__(self, log_cb=None, status_cb=None):
        self.log_cb = log_cb or (lambda msg: None)
        self.status_cb = status_cb or (lambda msg: None)
        self.cancel_flag = threading.Event()

    def reset_cancel(self):
        self.cancel_flag.clear()

    def cancel(self):
        self.cancel_flag.set()

    def _check_cancel(self):
        if self.cancel_flag.is_set():
            raise InterruptedError("Cancelled by user.")

    def _log(self, msg):
        self.log_cb(msg)

    def _status(self, msg):
        self.status_cb(msg)

    # ---------- Gemini REST Helpers ----------
    def _call_gemini_rest(self, api_key, model_name, contents, system_instruction="", timeout=120):
        clean_key = (api_key or "").strip()
        if not clean_key:
            raise ValueError("Gemini API Key is required.")
        model = (model_name or DEFAULT_GEMINI_MODEL).strip()
        if model.startswith("models/"):
            model = model[7:]

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(model, safe='')}:generateContent?key={urllib.parse.quote(clean_key, safe='')}"
        )
        payload = {
            "contents": contents,
            "generationConfig": {"temperature": 0.15},
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        models_to_try = [model]
        for fallback in ("gemini-2.5-flash-lite", "gemini-2.5-flash"):
            if fallback not in models_to_try:
                models_to_try.append(fallback)

        body = None
        last_err = None
        for m_idx, cur_model in enumerate(models_to_try):
            cur_url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{urllib.parse.quote(cur_model, safe='')}:generateContent?key={urllib.parse.quote(clean_key, safe='')}"
            )
            for attempt in range(3):
                self._check_cancel()
                cur_req = urllib.request.Request(
                    cur_url,
                    data=data,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(cur_req, timeout=timeout) as resp:
                        body = json.loads(resp.read().decode("utf-8", errors="replace"))
                    break
                except urllib.error.HTTPError as e:
                    err_text = e.read().decode("utf-8", errors="replace") if e.fp else str(e)
                    last_err = f"Gemini HTTP {e.code} ({cur_model}): {err_text[:280]}"
                    if e.code in (429, 503):
                        wait_s = 0.0
                        try:
                            ra = e.headers.get("Retry-After") if e.headers else None
                            if ra:
                                wait_s = min(30.0, float(ra))
                        except (TypeError, ValueError):
                            pass
                        if wait_s <= 0:
                            wait_s = 4.0 * (2 ** attempt)
                        if attempt < 2:
                            self._status(f"Rate limited (429). Retrying in {int(wait_s)}s...")
                            self._log(f"Gemini {e.code} on {cur_model}; retrying in {int(wait_s)}s ({attempt + 1}/3)...")
                            time.sleep(wait_s)
                            continue
                        if m_idx < len(models_to_try) - 1:
                            self._log(f"Quota/429 on {cur_model}; switching to {models_to_try[m_idx + 1]}...")
                            break
                    raise RuntimeError(last_err)
            if body is not None:
                break
        if body is None:
            raise RuntimeError(last_err or "Gemini request failed.")

        parts_out = []
        for cand in body.get("candidates") or []:
            content = cand.get("content") or {}
            for p in content.get("parts") or []:
                if not p.get("thought") and isinstance(p.get("text"), str):
                    parts_out.append(p["text"].strip())
            if parts_out:
                break
        return "\n".join(parts_out).strip()

    def _upload_gemini_file(self, api_key, file_path, mime_type):
        clean_key = (api_key or "").strip()
        file_size = os.path.getsize(file_path)
        start_url = (
            f"https://generativelanguage.googleapis.com/upload/v1beta/files"
            f"?key={urllib.parse.quote(clean_key, safe='')}"
        )
        meta = json.dumps({"file": {"display_name": os.path.basename(file_path)}}).encode("utf-8")
        req = urllib.request.Request(
            start_url,
            data=meta,
            headers={
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(file_size),
                "X-Goog-Upload-Header-Content-Type": mime_type,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            upload_url = resp.headers.get("X-Goog-Upload-URL")
        if not upload_url:
            raise RuntimeError("Failed to get Gemini upload URL.")

        with open(file_path, "rb") as f:
            up_req = urllib.request.Request(
                upload_url,
                data=f,
                headers={
                    "Content-Length": str(file_size),
                    "X-Goog-Upload-Offset": "0",
                    "X-Goog-Upload-Command": "upload, finalize",
                },
                method="POST",
            )
            with urllib.request.urlopen(up_req, timeout=180) as resp:
                info = json.loads(resp.read().decode("utf-8", errors="replace"))
        file_obj = info.get("file") or info
        file_uri = file_obj.get("uri")
        file_name = file_obj.get("name")
        if not file_uri:
            raise RuntimeError("Gemini File API returned no file URI.")

        # Poll until ACTIVE
        if file_name:
            state_url = f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={urllib.parse.quote(clean_key, safe='')}"
            for _ in range(30):
                self._check_cancel()
                try:
                    with urllib.request.urlopen(state_url, timeout=30) as sr:
                        st = json.loads(sr.read().decode("utf-8", errors="replace"))
                    if st.get("state") == "ACTIVE":
                        break
                    if st.get("state") == "FAILED":
                        raise RuntimeError("Gemini failed to process uploaded media.")
                except urllib.error.URLError:
                    pass
                time.sleep(2)
        return file_uri

    # ---------- Step 1: Transcribe via Google Gemini ----------
    def transcribe_video(self, video_path, api_key, model_name=DEFAULT_GEMINI_MODEL, temp_dir=None):
        self._check_cancel()
        if not video_path or not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        if not (api_key or "").strip():
            raise ValueError("Please enter your Google Gemini API Key to transcribe.")

        work_dir = temp_dir or tempfile.gettempdir()
        os.makedirs(work_dir, exist_ok=True)
        media_path = video_path
        mime_type = "video/mp4"
        extracted_mp3 = None

        ffmpeg_bin = find_ffmpeg()
        if ffmpeg_bin:
            extracted_mp3 = os.path.join(work_dir, f"transcribe_{uuid.uuid4().hex[:8]}.mp3")
            self._status("Extracting audio (FFmpeg)...")
            self._log("Extracting compact mono MP3 audio for fast transcription...")
            cmd = [
                ffmpeg_bin, "-y", "-i", video_path,
                "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k",
                extracted_mp3,
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if proc.returncode == 0 and os.path.exists(extracted_mp3) and os.path.getsize(extracted_mp3) > 500:
                media_path = extracted_mp3
                mime_type = "audio/mp3"
                self._log(f"Extracted audio: {os.path.getsize(media_path) / 1024:.0f} KB")
            else:
                self._log("FFmpeg audio extract failed; falling back to direct video upload.")
                extracted_mp3 = None

        try:
            file_size_mb = os.path.getsize(media_path) / (1024 * 1024)
            prompt = (
                "Transcribe all spoken dialogue in this media accurately with timestamps and speaker gender tags.\n"
                "Output STRICTLY one line per short dialogue phrase in this exact format:\n"
                "[0.00 - 2.50] [M] Spoken text here\n"
                "[2.50 - 5.10] [F] Next spoken text here\n"
                "Rules:\n"
                "- Use [M] for male voices (men/boys/elders) and [F] for female voices (women/girls).\n"
                "- Timestamps must be in seconds with 2 decimals, ascending, accurate to when speech starts/ends.\n"
                "- Do NOT include markdown, code fences, numbering, or commentary.\n"
                "- Skip background music, coughing, laughter, and non-verbal SFX."
            )

            if file_size_mb <= 14.0:
                self._status(f"Transcribing with Gemini ({file_size_mb:.1f} MB)...")
                self._log(f"Sending inline base64 media ({file_size_mb:.1f} MB) to {model_name}...")
                with open(media_path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("ascii")
                contents = [{
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": mime_type, "data": b64}},
                        {"text": prompt},
                    ],
                }]
            else:
                self._status(f"Uploading media ({file_size_mb:.1f} MB) to Gemini...")
                self._log(f"Uploading large media ({file_size_mb:.1f} MB) via Gemini File API...")
                file_uri = self._upload_gemini_file(api_key, media_path, mime_type)
                self._status("Transcribing with Gemini...")
                contents = [{
                    "role": "user",
                    "parts": [
                        {"fileData": {"mimeType": mime_type, "fileUri": file_uri}},
                        {"text": prompt},
                    ],
                }]

            result = self._call_gemini_rest(api_key, model_name, contents, timeout=240)
            cleaned_lines = []
            for ln in result.splitlines():
                s = _clean_timed_line(ln)
                if s and TIMED_LINE_RE.match(s):
                    cleaned_lines.append(s)
            output = "\n".join(cleaned_lines).strip()
            if not output:
                output = result.strip()
            if not output:
                raise RuntimeError("Gemini returned an empty transcription.")
            self._log(f"Transcription complete: {len(cleaned_lines)} timed lines.")
            return output
        finally:
            if extracted_mp3 and os.path.exists(extracted_mp3):
                try:
                    os.remove(extracted_mp3)
                except OSError:
                    pass

    # ---------- Step 2: Translate with Google (Gemini or Free Google Translate) ----------
    def _google_translate_free_line(self, text, source_lang="auto", target_lang="km"):
        query = urllib.parse.urlencode({
            "client": "gtx",
            "sl": source_lang,
            "tl": target_lang,
            "dt": "t",
            "q": text,
        })
        url = f"https://translate.googleapis.com/translate_a/single?{query}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        for attempt in range(4):
            self._check_cancel()
            try:
                with urllib.request.urlopen(req, timeout=25) as resp:
                    parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(parsed, list) and parsed and isinstance(parsed[0], list):
                    return "".join(p[0] for p in parsed[0] if isinstance(p, list) and p and isinstance(p[0], str)).strip()
                return text
            except urllib.error.HTTPError as e:
                if e.code in (429, 503) and attempt < 3:
                    wait_s = 2.5 * (2 ** attempt)
                    self._status(f"Google Translate 429 — retrying in {wait_s:.0f}s...")
                    self._log(f"Google Translate HTTP {e.code}; waiting {wait_s:.0f}s ({attempt + 1}/4)...")
                    time.sleep(wait_s)
                    continue
                raise

    def translate_with_google(
        self,
        source_text,
        engine_name=TRANSLATION_ENGINES[0],
        api_key="",
        model_name=DEFAULT_GEMINI_MODEL,
        style_name=TRANSLATION_STYLES[0],
    ):
        self._check_cancel()
        lines = [ln.strip() for ln in (source_text or "").splitlines() if ln.strip()]
        if not lines:
            raise ValueError("Source script is empty. Transcribe or paste text first.")

        # Ensure timestamps exist
        if not any(TIMED_LINE_RE.match(ln) for ln in lines):
            cursor = 0.0
            timed = []
            for ln in lines:
                dur = max(2.2, min(7.0, len(ln) * 0.09))
                timed.append(f"[{cursor:.2f} - {cursor + dur:.2f}] {ln}")
                cursor += dur + 0.15
            lines = timed

        use_free_gtx = "Free" in (engine_name or "")
        if use_free_gtx:
            self._status("Translating via Google Translate (Free)...")
            parsed_items = []
            for ln in lines:
                m = TIMED_LINE_RE.match(ln)
                if not m:
                    continue
                s_str, e_str, raw_body = m.group(1), m.group(2), m.group(3)
                tag, body = strip_speaker_tag(raw_body)
                if not body or SKIP_MARKER_RE.match(body):
                    continue
                parsed_items.append((s_str.strip(), e_str.strip(), tag, body))

            out_lines = []
            total = len(parsed_items)
            chunk_size = 15
            for start_i in range(0, total, chunk_size):
                self._check_cancel()
                chunk = parsed_items[start_i:start_i + chunk_size]
                end_i = start_i + len(chunk)
                self._status(f"Google Translate: {start_i + 1}-{end_i}/{total}...")
                joined = "\n".join(item[3] for item in chunk)
                translated_all = self._google_translate_free_line(joined, source_lang="auto", target_lang="km")
                parts = [x.strip() for x in translated_all.splitlines()]
                if len(parts) == len(chunk):
                    for (s_str, e_str, tag, _), km in zip(chunk, parts):
                        km = normalize_khmer_terms(km)
                        out_lines.append(f"[{s_str} - {e_str}] {tag + ' ' if tag else ''}{km}")
                else:
                    # Fallback to single lines with polite delay to avoid 429
                    for s_str, e_str, tag, body in chunk:
                        self._check_cancel()
                        km = normalize_khmer_terms(self._google_translate_free_line(body, source_lang="auto", target_lang="km"))
                        out_lines.append(f"[{s_str} - {e_str}] {tag + ' ' if tag else ''}{km}")
                        time.sleep(0.4)
                if end_i < total:
                    time.sleep(0.6)
            return "\n".join(out_lines)

        if not (api_key or "").strip():
            raise ValueError("Gemini API Key is required for Gemini AI translation (or switch to Google Translate Free).")

        style_rule = style_instruction(style_name)
        batch_size = 45
        all_out = []
        total = len(lines)
        for start_i in range(0, total, batch_size):
            self._check_cancel()
            batch = lines[start_i:start_i + batch_size]
            end_i = min(total, start_i + len(batch))
            self._status(f"Translating via Gemini ({start_i + 1}-{end_i}/{total})...")
            self._log(f"Gemini translating batch {start_i + 1}-{end_i}/{total} ({style_name})...")
            sys_inst = (
                "You are an expert Cambodian movie/drama dubbing scriptwriter translating into natural spoken Khmer. "
                f"Style: {style_rule} "
                "Output ONLY pure Khmer script (no Chinese/Thai/English words mixed in), "
                "preserving exact [start - end] timestamps and [M]/[F] speaker tags when present."
            )
            prompt = (
                f"Translate all {len(batch)} timed lines below into natural spoken Khmer for voice dubbing.\n"
                "Rules:\n"
                "- Preserve exact [start - end] timestamps and [M]/[F] tag if present on the input line.\n"
                "- Translate meaning and emotion naturally; never leave untranslated foreign words.\n"
                "- Keep character names consistent in Khmer.\n"
                "- Write S/SS/SSS as អេស / អេសអេស / អេសអេសអេស and Boss as មេ (shopkeeper = ថៅកែ).\n"
                "- Output ONLY the translated lines, no markdown or extra notes.\n\n"
                + "\n".join(batch)
            )
            contents = [{"role": "user", "parts": [{"text": prompt}]}]
            resp = self._call_gemini_rest(api_key, model_name, contents, system_instruction=sys_inst, timeout=120)
            matched_batch = []
            for ln in resp.splitlines():
                s = _clean_timed_line(ln)
                if s and TIMED_LINE_RE.match(s):
                    matched_batch.append(normalize_khmer_terms(s))
            if matched_batch:
                all_out.extend(matched_batch)
            else:
                # Fallback: keep raw lines paired with original timestamps if Gemini dropped formatting
                raw_lines = [_clean_timed_line(ln) for ln in resp.splitlines() if _clean_timed_line(ln)]
                if len(raw_lines) == len(batch):
                    for orig_ln, new_ln in zip(batch, raw_lines):
                        om = TIMED_LINE_RE.match(orig_ln)
                        if om:
                            tag, _ = strip_speaker_tag(om.group(3))
                            all_out.append(
                                f"[{om.group(1).strip()} - {om.group(2).strip()}] "
                                f"{tag + ' ' if tag else ''}{normalize_khmer_terms(new_ln)}"
                            )
                else:
                    self._log(f"Gemini batch {start_i + 1}-{end_i} returned unexpected format: {resp[:200]}")
        out_str = "\n".join(all_out).strip()
        if not out_str:
            raise RuntimeError("Translation returned empty output. Check API key, quota, or switch to Google Translate (Free).")
        return out_str

    # ---------- Step 3: Edge-TTS + FFmpeg Render ----------
    def _pick_voice(self, body, voice_mode, idx):
        tag, clean = strip_speaker_tag(body)
        if "Piseth Only" in voice_mode:
            return MALE_VOICE_ID, clean
        if "Sreymom Only" in voice_mode:
            return FEMALE_VOICE_ID, clean
        if "Alternating" in voice_mode:
            return (MALE_VOICE_ID if idx % 2 == 0 else FEMALE_VOICE_ID), clean
        if tag in ("[F]", "[YF]", "[OF]", "[BOPHA]"):
            return FEMALE_VOICE_ID, clean
        return MALE_VOICE_ID, clean

    async def _synth_edge_tts(self, text, voice, out_mp3, rate="+0%"):
        comm = edge_tts.Communicate(text, voice, rate=rate)
        await asyncio.wait_for(comm.save(out_mp3), timeout=25.0)

    def _get_media_duration(self, path):
        ffprobe = find_ffprobe()
        if not ffprobe:
            return 0.0
        try:
            res = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", path],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15,
            )
            return max(0.0, float((res.stdout or "0").strip()))
        except Exception:
            return 0.0

    def save_srt(self, khmer_text, out_srt_path):
        entries = parse_timed_lines(khmer_text)
        blocks = []
        for idx, (s_sec, e_sec, body) in enumerate(entries, start=1):
            _, clean = strip_speaker_tag(body)
            if not clean or SKIP_MARKER_RE.match(clean):
                continue
            blocks.append(f"{idx}\n{format_srt_time(s_sec)} --> {format_srt_time(e_sec)}\n{clean}")
        content = "\n\n".join(blocks) + ("\n" if blocks else "")
        with open(out_srt_path, "w", encoding="utf-8-sig") as f:
            f.write(content)
        return out_srt_path

    def render_dub(
        self,
        video_path,
        khmer_text,
        out_dir,
        voice_mode=VOICE_MODES[0],
        orig_volume=0.0,
        ai_volume=1.2,
        burn_subtitles=False,
    ):
        self._check_cancel()
        if edge_tts is None:
            raise RuntimeError("edge-tts package is not installed.")
        entries = parse_timed_lines(khmer_text)
        if not entries:
            raise ValueError("No valid [start - end] lines in Khmer Script.")

        os.makedirs(out_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(video_path))[0] if video_path else "khmer_dub"
        work_dir = os.path.join(out_dir, f".tmp_{uuid.uuid4().hex[:8]}")
        os.makedirs(work_dir, exist_ok=True)

        srt_path = os.path.join(out_dir, f"{base}_khmer.srt")
        self.save_srt(khmer_text, srt_path)
        self._log(f"Saved Khmer subtitles: {srt_path}")

        # Synthesize all Edge-TTS clips
        clips = []
        last_tts_err = None
        total = len(entries)
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            for idx, (s_sec, e_sec, body) in enumerate(entries, start=1):
                self._check_cancel()
                voice, clean_txt = self._pick_voice(body, voice_mode, idx - 1)
                if not clean_txt or SKIP_MARKER_RE.match(clean_txt):
                    continue
                mp3_p = os.path.join(work_dir, f"clip_{idx:04d}.mp3")
                self._status(f"Generating Khmer TTS ({idx}/{total})...")
                try:
                    loop.run_until_complete(self._synth_edge_tts(clean_txt, voice, mp3_p))
                    if os.path.exists(mp3_p) and os.path.getsize(mp3_p) > 200:
                        clips.append((mp3_p, s_sec, e_sec))
                except Exception as err:
                    last_tts_err = err
                    self._log(f"TTS line #{idx} warning: {err}")
        finally:
            loop.close()

        if not clips:
            shutil.rmtree(work_dir, ignore_errors=True)
            detail = f" ({last_tts_err})" if last_tts_err else ""
            raise RuntimeError(f"No TTS audio clips could be generated{detail}. Check internet connection.")

        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            # No FFmpeg binary on device: keep clips + SRT + explain clearly
            saved_audio_dir = os.path.join(out_dir, f"{base}_khmer_clips")
            shutil.copytree(work_dir, saved_audio_dir, dirs_exist_ok=True)
            shutil.rmtree(work_dir, ignore_errors=True)
            self._log("FFmpeg not found on device; saved TTS MP3 clips & .srt.")
            return {"srt": srt_path, "clips_dir": saved_audio_dir, "video": None}

        try:
            # Build single 24kHz mono WAV voice track aligned to timestamps
            self._status("Mixing Khmer voice track...")
            vid_dur = self._get_media_duration(video_path) if (video_path and os.path.exists(video_path)) else 0.0
            max_end = max(e for _, _, e in clips)
            total_dur = max(vid_dur, max_end + 1.0, 1.0)

            sr = 24000
            total_samples = int(round(total_dur * sr))
            voice_wav = os.path.join(work_dir, "voice_track.wav")
            buf = bytearray(total_samples * 2)

            for clip_p, s_sec, _ in clips:
                self._check_cancel()
                proc = subprocess.run(
                    [
                        ffmpeg_bin, "-v", "error", "-i", clip_p,
                        "-af", f"volume={ai_volume:.2f}",
                        "-f", "s16le", "-acodec", "pcm_s16le",
                        "-ar", str(sr), "-ac", "1", "pipe:1",
                    ],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                pcm = proc.stdout
                if not pcm:
                    continue
                start_byte = int(round(s_sec * sr)) * 2
                usable = min((len(pcm) // 2) * 2, len(buf) - start_byte)
                if usable <= 0:
                    continue
                a_new = array.array("h")
                a_new.frombytes(pcm[:usable])
                a_old = array.array("h")
                a_old.frombytes(buf[start_byte:start_byte + usable])
                mixed = array.array(
                    "h",
                    (-32768 if x + y < -32768 else (32767 if x + y > 32767 else x + y)
                     for x, y in zip(a_old, a_new)),
                )
                buf[start_byte:start_byte + usable] = mixed.tobytes()

            with wave.open(voice_wav, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(buf)

            out_m4a = os.path.join(out_dir, f"{base}_khmer.m4a")
            out_mp4 = os.path.join(out_dir, f"{base}_khmer.mp4")

            if orig_volume > 0.01 and video_path and os.path.exists(video_path):
                self._status("Encoding mixed audio (.m4a)...")
                fc = (
                    f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,volume={orig_volume:.2f}[a0];"
                    f"[1:a]aformat=sample_rates=44100:channel_layouts=stereo[a1];"
                    f"[a0][a1]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95[aout]"
                )
                res_a = subprocess.run(
                    [
                        ffmpeg_bin, "-y", "-i", video_path, "-i", voice_wav,
                        "-filter_complex", fc, "-map", "[aout]",
                        "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
                        out_m4a,
                    ],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                if res_a.returncode != 0 or not os.path.exists(out_m4a) or os.path.getsize(out_m4a) == 0:
                    raise RuntimeError(f"FFmpeg audio mix failed: {res_a.stderr.decode('utf-8', errors='replace')[-250:]}")
            else:
                self._status("Encoding Khmer audio (.m4a)...")
                res_a = subprocess.run(
                    [
                        ffmpeg_bin, "-y", "-i", voice_wav,
                        "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
                        out_m4a,
                    ],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                if res_a.returncode != 0 or not os.path.exists(out_m4a) or os.path.getsize(out_m4a) == 0:
                    raise RuntimeError(f"FFmpeg audio encode failed: {res_a.stderr.decode('utf-8', errors='replace')[-250:]}")

            if not (video_path and os.path.exists(video_path)):
                return {"srt": srt_path, "audio": out_m4a, "video": None}

            self._status("Merging dubbed audio into video...")
            if burn_subtitles:
                esc_srt = srt_path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
                fonts_dir = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
                cmd_v = [
                    ffmpeg_bin, "-y", "-i", video_path, "-i", out_m4a,
                    "-vf", f"subtitles='{esc_srt}':fontsdir='{fonts_dir}':force_style='FontName=Noto Sans Khmer,FontSize=20,PrimaryColour=&H0000FFFF,Outline=2'",
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                    "-c:a", "copy", "-shortest", "-movflags", "+faststart",
                    out_mp4,
                ]
            else:
                cmd_v = [
                    ffmpeg_bin, "-y", "-i", video_path, "-i", out_m4a,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "copy",
                    "-shortest", "-movflags", "+faststart",
                    out_mp4,
                ]
            res = subprocess.run(cmd_v, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode != 0:
                if burn_subtitles:
                    self._log("Subtitle burn failed; retrying fast stream-copy merge...")
                    res = subprocess.run(
                        [
                            ffmpeg_bin, "-y", "-i", video_path, "-i", out_m4a,
                            "-map", "0:v:0", "-map", "1:a:0",
                            "-c:v", "copy", "-c:a", "copy",
                            "-shortest", "-movflags", "+faststart",
                            out_mp4,
                        ],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    )
                if res.returncode != 0:
                    raise RuntimeError(f"FFmpeg merge failed: {res.stderr.decode('utf-8', errors='replace')[-250:]}")

            self._log(f"Rendered video saved: {out_mp4}")
            return {"srt": srt_path, "audio": out_m4a, "video": out_mp4}
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
