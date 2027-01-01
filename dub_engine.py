"""
KhmerDub Studio Mobile — Core Backend Engine (Android / Cross-Platform)
Aligned with Khmer_Dub_Studio.py v10.0:
1. Audio extraction (FFmpeg) & Transcribe via Google Gemini API (all models + gemini-auto + live discovery)
2. Translate via Google Gemini AI (all models + auto fallback on 404/429/503) OR Free Google Translate (gtx/dict-chrome-ex + MyMemory fallback)
3. Khmer TTS via Edge-TTS (km-KH-PisethNeural & km-KH-SreymomNeural) with 4-step fallback & retry
4. SRT generation & timestamp-synced FFmpeg audio mixing / video muxing (no Termux required)
"""

import array
import asyncio
import base64
import json
import os
import re
import shutil
import socket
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

# Android gives Python no CA certificates, so load certifi's for BOTH urllib and aiohttp/edge-tts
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


TRANSCRIBE_ENGINES = [
    "Offline Whisper.cpp (No API Key)",
    "Google Gemini AI (API Key)",
]

WHISPER_MODEL_OPTIONS = [
    "tiny (75 MB - Fast)",
    "base (142 MB - Balanced)",
    "small (466 MB - Accurate)",
]

WHISPER_MODEL_URLS = {
    "tiny": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
    "base": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
    "small": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
}

WHISPER_LANGS = ["zh", "auto", "en", "ja", "ko", "th", "km"]

SRT_TIME_RE = re.compile(r"(\d{1,2}:\d{2}:\d{2}[,\.]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,\.]\d{1,3})")

MALE_VOICE_ID = "km-KH-PisethNeural"
FEMALE_VOICE_ID = "km-KH-SreymomNeural"

DEFAULT_GEMINI_MODEL = "gemini-auto"
GEMINI_MODELS = [
    "gemini-auto",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-flash-lite",
    "gemini-flash-latest",
]

GEMINI_AUTO_ENGINE = "Google Gemini Auto"
GEMINI_38_FLASH_ENGINE = "Google Gemini 3.8 Flash"
GEMINI_36_FLASH_ENGINE = "Google Gemini 3.6 Flash"
GEMINI_35_LITE_ENGINE = "Google Gemini 3.5 Flash Lite"
GEMINI_31_LITE_ENGINE = "Google Gemini 3.1 Flash Lite"
GEMINI_3_FLASH_ENGINE = "Google Gemini 3 Flash Preview"
GEMINI_25_LITE_ENGINE = "Google Gemini 2.5 Flash Lite"
GEMINI_FLASH_LATEST_ENGINE = "Google Gemini Flash Latest"
GOOGLE_FREE_ENGINE = "Google Translate (Free - No Key)"

TRANSLATION_ENGINES = [
    GOOGLE_FREE_ENGINE,
    GEMINI_AUTO_ENGINE,
    GEMINI_38_FLASH_ENGINE,
    GEMINI_36_FLASH_ENGINE,
    GEMINI_35_LITE_ENGINE,
    GEMINI_31_LITE_ENGINE,
    GEMINI_3_FLASH_ENGINE,
    GEMINI_25_LITE_ENGINE,
    GEMINI_FLASH_LATEST_ENGINE,
]

ENGINE_GEMINI_MODEL_MAP = {
    GEMINI_AUTO_ENGINE: "gemini-auto",
    GEMINI_38_FLASH_ENGINE: "gemini-3.8-flash",
    GEMINI_36_FLASH_ENGINE: "gemini-3.6-flash",
    GEMINI_35_LITE_ENGINE: "gemini-3.5-flash-lite",
    GEMINI_31_LITE_ENGINE: "gemini-3.1-flash-lite",
    GEMINI_3_FLASH_ENGINE: "gemini-3-flash-preview",
    GEMINI_25_LITE_ENGINE: "gemini-2.5-flash-lite",
    GEMINI_FLASH_LATEST_ENGINE: "gemini-flash-latest",
}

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

SMART_RATE_MODES = [
    "Smart Rate (Auto Fit Slot)",
    "Fast (+15%)",
    "Normal (+0%)",
]

ORIG_DUCK_MODES = [
    "Original Audio: 40% (Mute +/-1s)",
    "Original Audio: 8% (Mute +/-1s)",
    "Original Audio: 9% (Mute +/-1s)",
    "Original Audio: 0% (Mute All)",
    "Original Audio: 40% (No Mute)",
]

SPLIT_VIDEO_MODES = [
    "No Split (Full Video)",
    "Split: 1 min",
    "Split: 3 min",
    "Split: 5 min",
    "Split: 10 min",
    "Split: 15 min",
    "Split: 20 min",
]


def parse_split_minutes(mode_text):
    """Return chunk length in minutes (0 = no split)."""
    m = re.search(r"(\d+)\s*min", str(mode_text or ""), re.IGNORECASE)
    return int(m.group(1)) if m else 0


DEFAULT_SUB_STYLE = {
    "font_size": 24,
    "pos_x": 0.50,
    "pos_y": 0.85,
    "color_hex": "#FFFF00",
    "outline": 2,
}


def _hex_to_ass_color(hex_color):
    s = (hex_color or "#FFFF00").strip().lstrip("#")
    if len(s) != 6:
        s = "FFFF00"
    try:
        r, g, b = s[0:2].upper(), s[2:4].upper(), s[4:6].upper()
        return f"&H00{b}{g}{r}"
    except Exception:
        return "&H0000FFFF"


def _format_ass_time(seconds):
    total_cs = max(0, int(round(seconds * 100)))
    hrs, rem = divmod(total_cs, 360000)
    mins, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def parse_orig_duck_mode(mode_text):
    """Return (orig_volume_float, duck_mute_pad_seconds) from ORIG_DUCK_MODES label."""
    s = (mode_text or "").strip()
    m_pct = re.search(r"(\d+)\s*%", s)
    vol = (int(m_pct.group(1)) / 100.0) if m_pct else 0.40
    if vol <= 0.0:
        return 0.0, 0.0
    pad = 0.0 if "No Mute" in s else 1.0
    return vol, pad


def _merge_intervals(intervals):
    if not intervals:
        return []
    ordered = sorted((max(0.0, float(a)), max(0.0, float(b))) for a, b in intervals if b > a)
    if not ordered:
        return []
    merged = [list(ordered[0])]
    for a, b in ordered[1:]:
        if a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]

TIMED_LINE_RE = re.compile(r"^\[([^\[\]-]+)\s*-\s*([^\[\]]+)\]\s*(.+)$")
SPEAKER_TAG_RE = re.compile(
    r"^(?:\s*\[(BORA|DARA|BOPHA|YM|YF|OM|OF|M|F)\]|\s*\((BORA|DARA|BOPHA|YM|YF|OM|OF|M|F)\)|\s*(BORA|DARA|BOPHA|YM|YF|OM|OF|M|F)\s*:)+\s*",
    re.IGNORECASE,
)
ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200D\uFEFF]")
SKIP_MARKER_RE = re.compile(r"^\[?\s*(?:SKIP|NO_TRANSLATE|SFX)\s*\]?$", re.IGNORECASE)
SKIP_INLINE_RE = re.compile(
    r"(?:\[\s*(?:SKIP|NO_TRANSLATE|SFX)\s*\]|\(\s*(?:SKIP|NO_TRANSLATE|SFX)\s*\)|\{\s*(?:SKIP|NO_TRANSLATE|SFX)\s*\})",
    re.IGNORECASE,
)
THAI_SCRIPT_RE = re.compile(r"[\u0E00-\u0E7F]+")
VIET_ACCENT_RE = re.compile(r"[\u00C0-\u024F\u1E00-\u1EFF]+")
ENGLISH_WORD_RE = re.compile(r"[A-Za-z]{2,}")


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
    s = re.sub(r"^(?:[-*•]+\s+|\d+[.)]\s+)", "", s)
    s = s.replace("**", "").strip()
    return s


def parse_timed_lines(raw_text):
    entries = []
    for line in (raw_text or "").splitlines():
        s = _clean_timed_line(line)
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
    return _dedupe_repeated_lines(entries, max_repeat=1)


def normalize_khmer_terms(text):
    if not text:
        return text
    text = text.replace("S卡", "កាតអេស")
    if not re.search(r"[\u1780-\u17FF]", text):
        return text
    text = re.sub(r"(?<![A-Za-z])SSS(?![A-Za-z])", "អេសអេសអេស", text)
    text = re.sub(r"(?<![A-Za-z])SS(?![A-Za-z])", "អេសអេស", text)
    text = re.sub(r"(?<![A-Za-z])S(?![A-Za-z])", "អេស", text)
    text = re.sub(r"(?<![A-Za-z])boss(?![A-Za-z])", "មេ", text, flags=re.IGNORECASE)
    text = text.replace("យូหมิง", "យូមីង")
    text = text.replace("ហ្វាងយាន", "ហ្វាងយូ")
    text = text.replace("តាសើ", "តើ")
    text = text.replace("មេមារ", "មេបីសាច")
    text = text.replace("ក្បាច់មារ", "ក្បាច់បីសាច")
    text = text.replace("លោកថុង", "លោកប្រព័ន្ធ")
    text = text.replace("ថុង", "ប្រព័ន្ធ")
    text = text.replace("ធ្វើតម្រាប់តាម", "ធ្វើត្រាប់តាម")
    text = text.replace("ធ្វើដម្រាប់តាម", "ធ្វើត្រាប់តាម")
    text = text.replace("មេដាធមនុស្ស", "មេបិសាច")
    text = text.replace("សិល្ប៍", "សីល")
    return text.strip()


def _collapse_repetition_loops(text):
    """Collapse 3+ consecutive repeated words/phrases within a single line (matches PC app)."""
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s:
        return s
    return re.sub(r"\b(\S+)(?:\s+\1){2,}\b", r"\1", s)


def _dedupe_repeated_lines(entries, max_repeat=1):
    """Drop consecutive duplicate Whisper/translation loop lines (e.g. 10x hallucination loop)."""
    if not entries:
        return []
    out = []
    prev_norm = ""
    run_len = 0
    for item in entries:
        # item is (s_sec, e_sec, body)
        s_sec, e_sec, body = item
        _, clean = strip_speaker_tag(body)
        norm = re.sub(r"[\s។៕៖,.?!'\"]+", "", (clean or "").lower())
        if not norm:
            continue
        if norm == prev_norm:
            run_len += 1
            if run_len > max_repeat:
                continue
        else:
            prev_norm = norm
            run_len = 1
        out.append((s_sec, e_sec, body))
    return out


def sanitize_tts_text(raw_text):
    _, clean_text = strip_speaker_tag(ZERO_WIDTH_RE.sub("", raw_text or ""))
    if not clean_text or SKIP_MARKER_RE.match(clean_text):
        return ""
    clean_text = SKIP_INLINE_RE.sub(" ", clean_text)
    clean_text = _collapse_repetition_loops(normalize_khmer_terms(clean_text))
    if THAI_SCRIPT_RE.search(clean_text) and re.search(r"[\u1780-\u17FF]", clean_text):
        clean_text = THAI_SCRIPT_RE.sub("", clean_text)
    if VIET_ACCENT_RE.search(clean_text) and re.search(r"[\u1780-\u17FF]", clean_text):
        clean_text = VIET_ACCENT_RE.sub("", clean_text)
    if ENGLISH_WORD_RE.search(clean_text) and re.search(r"[\u1780-\u17FF]", clean_text):
        clean_text = ENGLISH_WORD_RE.sub("", clean_text)
    clean_text = "".join(ch for ch in clean_text if ch.isprintable())
    clean_text = re.sub(r"[<>&*#_~`^|\\]+", " ", clean_text)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    if not re.search(r"[\u1780-\u17FFA-Za-z0-9]", clean_text):
        return ""
    return clean_text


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


def _bundled_env():
    env = os.environ.copy()
    native_dir = _android_native_lib_dir()
    if native_dir:
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{native_dir}:{prev}" if prev else native_dir
    return env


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


def find_whisper():
    """Find bundled Android libwhisper.so (whisper.cpp CLI) first, then PATH/system fallbacks."""
    return _find_bundled_binary("whisper")


def _whisper_model_key(option_text):
    low = (option_text or "tiny").strip().lower()
    if low.startswith("small"):
        return "small"
    if low.startswith("base"):
        return "base"
    return "tiny"


def _parse_srt_or_whisper_stdout(raw_text):
    """Convert SRT file content or whisper.cpp stdout lines into '[start - end] text' lines."""
    out = []
    # Try SRT block format first
    blocks = re.split(r"\r?\n\s*\r?\n", (raw_text or "").strip())
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines:
            continue
        t_idx = next((i for i, ln in enumerate(lines) if SRT_TIME_RE.search(ln)), -1)
        if t_idx == -1:
            continue
        tm = SRT_TIME_RE.search(lines[t_idx])
        body = " ".join(re.sub(r"<[^>]+>", "", ln).strip() for ln in lines[t_idx + 1:]).strip()
        if not body:
            continue
        try:
            s = parse_timestamp(tm.group(1))
            e = max(s + 0.15, parse_timestamp(tm.group(2)))
            out.append(f"[{s:.2f} - {e:.2f}] {body}")
        except ValueError:
            continue
    if out:
        deduped = []
        prev_k = ""
        for ln in out:
            m_ln = TIMED_LINE_RE.match(ln)
            key = re.sub(r"[\s។៕៖,.?!]+", "", (m_ln.group(3) if m_ln else ln).lower())
            if key and key == prev_k:
                continue
            prev_k = key
            deduped.append(ln)
        return "\n".join(deduped)

    # Fallback: whisper.cpp stdout format: [00:00:00.000 --> 00:00:02.500]  text
    for ln in (raw_text or "").splitlines():
        m = re.search(r"\[\s*(\d{1,2}:\d{2}:\d{2}[,\.]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,\.]\d{1,3})\s*\]\s*(.+)", ln)
        if m:
            try:
                s = parse_timestamp(m.group(1))
                e = max(s + 0.15, parse_timestamp(m.group(2)))
                body = m.group(3).strip()
                if body:
                    out.append(f"[{s:.2f} - {e:.2f}] {body}")
            except ValueError:
                continue
    return "\n".join(out)


class KhmerDubEngine:
    def __init__(self, log_cb=None, status_cb=None, progress_cb=None):
        self.log_cb = log_cb or (lambda msg: None)
        self.status_cb = status_cb or (lambda msg: None)
        self.progress_cb = progress_cb or (lambda pct, label="": None)
        self.cancel_flag = threading.Event()
        self._last_good_model = None
        self._cooldowns = {}
        self._perm_skip = set()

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

    def _progress(self, pct, label=""):
        try:
            clamped = max(0.0, min(100.0, float(pct)))
            self.progress_cb(clamped, str(label or ""))
        except Exception:
            pass

    # ---------- Gemini REST Helpers (All models + Auto + Live Discovery) ----------
    def _discover_gemini_models(self, api_key, timeout=10):
        clean_key = (api_key or "").strip().strip('"').strip("'")
        if not clean_key:
            return []
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={urllib.parse.quote(clean_key, safe='')}"
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            found = []
            for m in data.get("models") or []:
                methods = m.get("supportedGenerationMethods") or []
                if "generateContent" not in methods:
                    continue
                name = str(m.get("name") or "").strip()
                if name.startswith("models/"):
                    name = name[7:]
                low = name.lower()
                if "gemini" in low and "embedding" not in low and "tts" not in low and "image" not in low:
                    found.append(name)
            found.sort(key=lambda x: (0 if "flash" in x.lower() else 1, 0 if "3.8" in x or "3.5" in x else 1, x))
            return found
        except Exception:
            return []

    def _resolve_gemini_model_for_engine(self, engine_name, fallback_model=None):
        mapped = ENGINE_GEMINI_MODEL_MAP.get((engine_name or "").strip())
        if mapped:
            return mapped
        chosen = (fallback_model or "").strip()
        return chosen or DEFAULT_GEMINI_MODEL

    def _call_gemini_rest(self, api_key, model_name, contents, system_instruction="", timeout=120):
        clean_key = (api_key or "").strip().strip('"').strip("'")
        if not clean_key:
            raise ValueError("Gemini API Key is required.")

        real_models = [m for m in GEMINI_MODELS if m and m.lower() not in ("gemini-auto", "auto")]
        raw_model = (model_name or DEFAULT_GEMINI_MODEL).strip()
        if raw_model.startswith("models/"):
            raw_model = raw_model[7:]

        is_auto = raw_model.lower() in ("gemini-auto", "auto", "")
        now_mono = time.monotonic()
        if is_auto:
            def _rank(m):
                ready = self._cooldowns.get(m, 0.0) <= now_mono and m not in self._perm_skip
                is_last = (m == self._last_good_model)
                return (0 if ready else 1, 0 if is_last else 1, real_models.index(m) if m in real_models else 99)
            models_to_try = sorted(real_models, key=_rank)
        else:
            models_to_try = [raw_model]
            for m in real_models:
                if m not in models_to_try:
                    models_to_try.append(m)

        discovered_once = False
        last_err = None
        m_idx = 0
        while m_idx < len(models_to_try):
            cur_model = models_to_try[m_idx]
            m_idx += 1
            if cur_model in self._perm_skip:
                continue

            cur_url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{urllib.parse.quote(cur_model, safe='')}:generateContent?key={urllib.parse.quote(clean_key, safe='')}"
            )
            payload = {
                "contents": contents,
                "generationConfig": {"temperature": 0.15},
            }
            if system_instruction:
                payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
            if "pro" not in cur_model.lower():
                payload["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}

            for attempt in range(2):
                self._check_cancel()
                data = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(
                    cur_url,
                    data=data,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        body = json.loads(resp.read().decode("utf-8", errors="replace"))
                    self._last_good_model = cur_model
                    self._cooldowns.pop(cur_model, None)
                    parts_out = []
                    for cand in body.get("candidates") or []:
                        content = cand.get("content") or {}
                        for p in content.get("parts") or []:
                            if not p.get("thought") and isinstance(p.get("text"), str):
                                parts_out.append(p["text"].strip())
                        if parts_out:
                            break
                    return "\n".join(parts_out).strip()
                except urllib.error.HTTPError as e:
                    err_text = e.read().decode("utf-8", errors="replace") if e.fp else str(e)
                    last_err = f"Gemini HTTP {e.code} ({cur_model}): {err_text[:280]}"

                    # Retry WITHOUT thinkingConfig on ANY HTTP 400 (some Gemini 3.x models return generic INVALID_ARGUMENT)
                    if e.code == 400 and "thinkingConfig" in payload.get("generationConfig", {}):
                        self._log(f"Gemini 400 on {cur_model}; retrying without thinkingConfig...")
                        payload["generationConfig"].pop("thinkingConfig", None)
                        continue

                    # If still 400, try next model before failing
                    if e.code == 400 and m_idx < len(models_to_try):
                        self._log(f"Gemini 400 on {cur_model}; trying next model...")
                        break

                    # Auto-switch on 404 (deprecated/unavailable model) & discover live models
                    if e.code == 404:
                        self._perm_skip.add(cur_model)
                        self._log(f"Model {cur_model} unavailable (404); trying next model...")
                        for m_sugg in re.findall(r"use\s+models/([A-Za-z0-9._-]+)", err_text, re.IGNORECASE):
                            if m_sugg and m_sugg not in models_to_try and m_sugg not in self._perm_skip:
                                models_to_try.insert(m_idx, m_sugg)
                        if not discovered_once:
                            discovered_once = True
                            for m_live in self._discover_gemini_models(clean_key):
                                if m_live and m_live not in models_to_try and m_live not in self._perm_skip:
                                    models_to_try.append(m_live)
                        break

                    # Retry briefly then fall back to next model on 429 / 503
                    if e.code in (429, 503):
                        self._cooldowns[cur_model] = time.monotonic() + (20.0 if e.code == 429 else 10.0)
                        if attempt == 0:
                            wait_s = 3.0
                            try:
                                ra = e.headers.get("Retry-After") if e.headers else None
                                if ra:
                                    wait_s = min(15.0, float(ra))
                            except (TypeError, ValueError):
                                pass
                            self._status(f"Gemini {e.code} ({cur_model}) — retrying in {int(wait_s)}s...")
                            self._log(f"Gemini {e.code} on {cur_model}; retrying in {int(wait_s)}s...")
                            time.sleep(wait_s)
                            continue
                        self._log(f"Gemini {e.code} on {cur_model}; switching to next model...")
                        break

                    raise RuntimeError(last_err)
                except (TimeoutError, socket.timeout, urllib.error.URLError) as e:
                    last_err = f"Network/timeout error ({cur_model}): {e}"
                    if attempt == 0:
                        self._status(f"Timeout ({cur_model}) — retrying...")
                        self._log(f"{last_err}; retrying in 2s...")
                        time.sleep(2.0)
                        continue
                    self._log(f"{last_err}; switching to next model...")
                    break

        raise RuntimeError(last_err or "All Gemini models failed (404/429/timeout). Check internet or switch to Google Translate (Free).")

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


    # ---------- Step 1A: Offline Transcribe via bundled whisper.cpp (NO API KEY) ----------
    def get_whisper_model_path(self, model_option="tiny", model_dir=None):
        key = _whisper_model_key(model_option)
        folder = model_dir or os.path.join(tempfile.gettempdir(), "whisper_models")
        return os.path.join(folder, f"ggml-{key}.bin")

    def download_whisper_model(self, model_option="tiny", model_dir=None):
        key = _whisper_model_key(model_option)
        url = WHISPER_MODEL_URLS[key]
        out_path = self.get_whisper_model_path(key, model_dir=model_dir)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if os.path.isfile(out_path) and os.path.getsize(out_path) > 20_000_000:
            self._log(f"Whisper model already ready: {out_path}")
            return out_path

        part_path = out_path + ".part"
        self._status(f"Downloading Whisper {key} model...")
        self._log(f"Downloading {url} -> {out_path}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        downloaded = 0
        last_pct = -1
        try:
            with urllib.request.urlopen(req, timeout=180) as resp, open(part_path, "wb") as f:
                total = int(resp.headers.get("Content-Length") or 0)
                while True:
                    self._check_cancel()
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(downloaded * 100 / total)
                        if pct >= last_pct + 5 or pct == 100:
                            last_pct = pct
                            self._progress(pct, f"Downloading Whisper {key} ({downloaded / 1048576:.1f}/{total / 1048576:.1f} MB)")
                            self._status(f"Downloading Whisper {key}: {pct}% ({downloaded / 1048576:.1f}/{total / 1048576:.1f} MB)")
            if downloaded < 20_000_000:
                raise RuntimeError(f"Downloaded Whisper model is too small ({downloaded} bytes).")
            os.replace(part_path, out_path)
            self._log(f"Whisper {key} model ready: {os.path.getsize(out_path) / 1048576:.1f} MB")
            return out_path
        except Exception:
            if os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except OSError:
                    pass
            raise

    def transcribe_video_offline(self, video_path, model_option="tiny", language="auto", model_dir=None, temp_dir=None):
        self._check_cancel()
        if not video_path or not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        whisper_bin = find_whisper()
        if not whisper_bin:
            raise RuntimeError(
                "Offline Whisper binary (libwhisper.so) is not bundled in this APK. "
                "Rebuild with the latest v21 workflow or switch Transcribe Engine to Google Gemini AI."
            )

        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            raise RuntimeError("FFmpeg binary (libffmpeg.so) is required to extract 16 kHz WAV for offline Whisper.")

        model_path = self.download_whisper_model(model_option, model_dir=model_dir)
        work_dir = temp_dir or tempfile.gettempdir()
        os.makedirs(work_dir, exist_ok=True)
        uid = uuid.uuid4().hex[:8]
        wav_path = os.path.join(work_dir, f"whisper_in_{uid}.wav")
        out_prefix = os.path.join(work_dir, f"whisper_out_{uid}")
        out_srt = out_prefix + ".srt"

        try:
            self._progress(10, "Extracting audio (FFmpeg)")
            self._status("Extracting 16 kHz audio (FFmpeg)...")
            self._log(f"Extracting 16 kHz mono WAV for offline Whisper using {ffmpeg_bin}...")
            cmd_ff = [
                ffmpeg_bin, "-y", "-i", video_path,
                "-vn", "-af", "aresample=async=1:first_pts=0",
                "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le",
                wav_path,
            ]
            proc_ff = subprocess.run(cmd_ff, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
            if proc_ff.returncode != 0 or not os.path.exists(wav_path) or os.path.getsize(wav_path) < 1000:
                err_ff = proc_ff.stderr.decode("utf-8", errors="replace").strip()[-240:]
                raise RuntimeError(f"FFmpeg WAV extraction failed: {err_ff}")

            lang = (language or "auto").strip() or "auto"
            threads = str(max(1, min(4, os.cpu_count() or 2)))
            wav_dur = 0.0
            try:
                wav_sz = os.path.getsize(wav_path)
                if wav_sz > 44:
                    wav_dur = (wav_sz - 44) / 32000.0  # 16 kHz * 1 ch * 2 bytes/sample
            except OSError:
                wav_dur = 0.0

            self._progress(30, f"Transcribing offline ({_whisper_model_key(model_option)})")
            self._status(f"Transcribing offline ({_whisper_model_key(model_option)}, lang={lang})...")
            self._log(f"Running whisper.cpp: {whisper_bin} -l {lang} -t {threads}")
            cmd_w = [
                whisper_bin,
                "-m", model_path,
                "-f", wav_path,
                "-l", lang,
                "-t", threads,
                "-pp",
                "-osrt",
                "-of", out_prefix,
            ]
            proc_w = subprocess.Popen(
                cmd_w,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=_bundled_env(),
            )
            out_lines = []
            ts_rx = re.compile(r"-->\s*(\d+:\d+:\d+(?:[.,]\d+)?)")
            pp_rx = re.compile(r"progress\s*=\s*(\d+)\s*%")
            last_pct = 30.0
            try:
                if proc_w.stdout:
                    for raw_ln in proc_w.stdout:
                        self._check_cancel()
                        out_lines.append(raw_ln)
                        if len(out_lines) > 2000:
                            out_lines = out_lines[-1000:]
                        m_pp = pp_rx.search(raw_ln)
                        if m_pp:
                            w_pct = max(0, min(100, int(m_pp.group(1))))
                            pct = 30.0 + (w_pct / 100.0) * 68.0
                            if pct >= last_pct + 1.0:
                                last_pct = pct
                                self._progress(pct, f"Whisper {w_pct}%")
                                self._status(f"Whisper ({_whisper_model_key(model_option)}): {w_pct}%")
                        elif wav_dur > 1.0:
                            m_ts = ts_rx.search(raw_ln)
                            if m_ts:
                                try:
                                    cur_sec = parse_timestamp(m_ts.group(1))
                                    pct = 30.0 + min(68.0, (cur_sec / wav_dur) * 68.0)
                                    if pct >= last_pct + 1.5:
                                        last_pct = pct
                                        self._progress(pct, f"Transcribing {int(cur_sec)}s/{int(wav_dur)}s")
                                        self._status(f"Whisper ({_whisper_model_key(model_option)}): {int(cur_sec)}s / {int(wav_dur)}s")
                                except ValueError:
                                    pass
                proc_w.wait()
            except Exception:
                try:
                    proc_w.terminate()
                except Exception:
                    pass
                raise

            raw_srt = ""
            if os.path.exists(out_srt) and os.path.getsize(out_srt) > 0:
                with open(out_srt, "r", encoding="utf-8", errors="replace") as f:
                    raw_srt = f.read()
            stdout_txt = "".join(out_lines)
            stderr_txt = stdout_txt

            parsed = _parse_srt_or_whisper_stdout(raw_srt or stdout_txt)
            if not parsed:
                if proc_w.returncode != 0:
                    raise RuntimeError(f"Offline Whisper failed (rc={proc_w.returncode}): {stderr_txt.strip()[-260:]}")
                raise RuntimeError("Offline Whisper finished but detected no speech in the video.")

            line_count = len([ln for ln in parsed.splitlines() if ln.strip()])
            self._progress(100, f"Transcribed {line_count} lines")
            self._log(f"Offline Whisper complete: {line_count} timed lines.")
            return parsed
        finally:
            for fp in (wav_path, out_srt):
                if os.path.exists(fp):
                    try:
                        os.remove(fp)
                    except OSError:
                        pass

    # ---------- Step 1B: Transcribe via Google Gemini ----------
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
            extracted_m4a = os.path.join(work_dir, f"transcribe_{uuid.uuid4().hex[:8]}.m4a")
            self._progress(10, "Extracting audio (FFmpeg)")
            self._status("Extracting audio (FFmpeg)...")
            self._log(f"Extracting compact mono AAC audio using {ffmpeg_bin}...")
            cmd = [
                ffmpeg_bin, "-y", "-i", video_path,
                "-vn", "-af", "aresample=async=1:first_pts=0",
                "-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "48k",
                extracted_m4a,
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
            if proc.returncode == 0 and os.path.exists(extracted_m4a) and os.path.getsize(extracted_m4a) > 500:
                extracted_mp3 = extracted_m4a
                media_path = extracted_m4a
                mime_type = "audio/mp4"
                self._log(f"Extracted audio (m4a): {os.path.getsize(media_path) / 1024:.0f} KB")
            else:
                err_tail = proc.stderr.decode("utf-8", errors="replace").strip()[-220:]
                self._log(f"FFmpeg m4a extract failed (rc={proc.returncode}): {err_tail}")
                extracted_wav = os.path.join(work_dir, f"transcribe_{uuid.uuid4().hex[:8]}.wav")
                cmd_w = [
                    ffmpeg_bin, "-y", "-i", video_path,
                    "-vn", "-af", "aresample=async=1:first_pts=0",
                    "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le",
                    extracted_wav,
                ]
                proc_w = subprocess.run(cmd_w, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
                if proc_w.returncode == 0 and os.path.exists(extracted_wav) and os.path.getsize(extracted_wav) > 500:
                    extracted_mp3 = extracted_wav
                    media_path = extracted_wav
                    mime_type = "audio/wav"
                    self._log(f"Extracted audio (wav): {os.path.getsize(media_path) / 1024:.0f} KB")
                else:
                    err_w = proc_w.stderr.decode("utf-8", errors="replace").strip()[-220:]
                    self._log(f"FFmpeg wav extract failed (rc={proc_w.returncode}): {err_w}; falling back to direct video upload.")
                    extracted_mp3 = None

        try:
            file_size_mb = os.path.getsize(media_path) / (1024 * 1024)
            prompt = (
                "Transcribe EVERY spoken dialogue line in this audio accurately with exact timestamps and speaker gender tags.\n"
                "Do NOT skip any short phrase, phone call, background shopkeeper line, or lines near the end of the audio.\n"
                "Output STRICTLY one line per short dialogue phrase in this exact format:\n"
                "[0.00 - 2.50] [M] Spoken text here\n"
                "[2.50 - 5.10] [F] Next spoken text here\n"
                "Rules:\n"
                "- Listen carefully to voice pitch for speaker gender: use [F] for EVERY female voice (women, girls, older women, nurses, female phone callers, female system/narrator voices) and [M] for male voices (men, boys, elderly men).\n"
                "- Timestamps must be exact speech start/end seconds from 0.00s of THIS audio clip with 2 decimals, ascending. Never shift, skip silence offsets, or estimate durations.\n"
                "- Do NOT include markdown, code fences, numbering, or commentary.\n"
                "- Skip only non-verbal music, coughing, laughter, and SFX."
            )

            def _transcribe_single_clip(clip_path, clip_mime, offset_sec=0.0):
                sz_mb = os.path.getsize(clip_path) / (1024 * 1024)
                if sz_mb <= 14.0:
                    with open(clip_path, "rb") as cf:
                        b64 = base64.b64encode(cf.read()).decode("ascii")
                    c_contents = [{
                        "role": "user",
                        "parts": [
                            {"inlineData": {"mimeType": clip_mime, "data": b64}},
                            {"text": prompt},
                        ],
                    }]
                else:
                    file_uri = self._upload_gemini_file(api_key, clip_path, clip_mime)
                    c_contents = [{
                        "role": "user",
                        "parts": [
                            {"fileData": {"mimeType": clip_mime, "fileUri": file_uri}},
                            {"text": prompt},
                        ],
                    }]
                res_txt = self._call_gemini_rest(api_key, model_name, c_contents, timeout=90)
                out_c = []
                for ln in res_txt.splitlines():
                    s = _clean_timed_line(ln)
                    m = TIMED_LINE_RE.match(s) if s else None
                    if m:
                        try:
                            ts0 = max(0.0, parse_timestamp(m.group(1))) + offset_sec
                            ts1 = max(parse_timestamp(m.group(1)) + 0.15, parse_timestamp(m.group(2))) + offset_sec
                            body = m.group(3).strip()
                            if body:
                                out_c.append(f"[{ts0:.2f} - {ts1:.2f}] {body}")
                        except ValueError:
                            continue
                return out_c, res_txt

            # Chunk audio into 60s segments when duration > 75s so timestamps NEVER drift and ending lines aren't dropped!
            total_dur = self._get_media_duration(media_path) if ffmpeg_bin else 0.0
            cleaned_lines = []
            result = ""
            if ffmpeg_bin and total_dur > 75.0:
                chunk_sec = 60.0
                n_chunks = int((total_dur + chunk_sec - 0.1) // chunk_sec)
                chunk_ext = ".m4a" if mime_type == "audio/mp4" else ".wav"
                for ci in range(n_chunks):
                    self._check_cancel()
                    offset = ci * chunk_sec
                    c_path = os.path.join(work_dir, f"gchunk_{uuid.uuid4().hex[:6]}_{ci}{chunk_ext}")
                    try:
                        c_cmd = [
                            ffmpeg_bin, "-y", "-ss", f"{offset:.2f}", "-t", f"{chunk_sec:.2f}",
                            "-i", media_path, "-vn",
                        ]
                        if chunk_ext == ".m4a":
                            c_cmd += ["-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "48k", c_path]
                        else:
                            c_cmd += ["-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", c_path]
                        subprocess.run(c_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
                        if os.path.isfile(c_path) and os.path.getsize(c_path) > 500:
                            pct = 15.0 + (ci / max(1, n_chunks)) * 80.0
                            self._progress(pct, f"Transcribing part {ci + 1}/{n_chunks}")
                            self._status(f"Transcribing with Gemini (part {ci + 1}/{n_chunks})...")
                            c_lines, raw_c = _transcribe_single_clip(c_path, mime_type, offset_sec=offset)
                            cleaned_lines.extend(c_lines)
                            if raw_c:
                                result = (result + "\n" + raw_c).strip()
                    finally:
                        if os.path.exists(c_path):
                            try:
                                os.remove(c_path)
                            except OSError:
                                pass
            else:
                self._progress(40, f"Transcribing Gemini ({file_size_mb:.1f} MB)")
                self._status(f"Transcribing with {model_name} ({file_size_mb:.1f} MB)...")
                cleaned_lines, result = _transcribe_single_clip(media_path, mime_type, offset_sec=0.0)
            output = "\n".join(cleaned_lines).strip() or result.strip()
            if not output:
                raise RuntimeError("Gemini returned an empty transcription.")
            self._progress(100, f"Transcribed {len(cleaned_lines)} lines")
            self._log(f"Transcription complete ({self._last_good_model or model_name}): {len(cleaned_lines)} timed lines.")
            return output
        finally:
            if extracted_mp3 and os.path.exists(extracted_mp3):
                try:
                    os.remove(extracted_mp3)
                except OSError:
                    pass

    # ---------- Step 2: Translate (Gemini All Models OR Free Google Translate + MyMemory) ----------
    def _mymemory_translate(self, text, source_lang="auto", target_lang="km"):
        sl = "zh-CN" if source_lang == "auto" and re.search(r"[\u4e00-\u9fff]", text) else ("en" if source_lang == "auto" else source_lang)
        query = urllib.parse.urlencode({"q": text[:480], "langpair": f"{sl}|{target_lang}"})
        url = f"https://api.mymemory.translated.net/get?{query}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        data = None
        last_mm_err = None
        for attempt in range(2):
            self._check_cancel()
            try:
                with urllib.request.urlopen(req, timeout=35) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                break
            except (TimeoutError, socket.timeout, urllib.error.URLError) as e:
                last_mm_err = e
                if attempt == 0:
                    time.sleep(2.0)
                    continue
                raise last_mm_err
        tr = ((data or {}).get("responseData") or {}).get("translatedText")
        if tr and isinstance(tr, str) and "MYMEMORY WARNING" not in tr.upper():
            return tr.strip()
        raise RuntimeError("MyMemory returned empty/quota translation.")

    def _google_translate_free_line(self, text, source_lang="auto", target_lang="km"):
        clients = ("gtx", "dict-chrome-ex")
        last_err = None
        for client in clients:
            query = urllib.parse.urlencode({
                "client": client,
                "sl": source_lang,
                "tl": target_lang,
                "dt": "t",
                "q": text,
            })
            url = f"https://translate.googleapis.com/translate_a/single?{query}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            for attempt in range(3):
                self._check_cancel()
                try:
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if isinstance(parsed, list) and parsed and isinstance(parsed[0], list):
                        return "".join(p[0] for p in parsed[0] if isinstance(p, list) and p and isinstance(p[0], str)).strip()
                    return text
                except urllib.error.HTTPError as e:
                    last_err = e
                    if e.code in (429, 503):
                        if attempt < 2:
                            self._log(f"Google Translate ({client}) HTTP {e.code}; retrying in 2s...")
                            time.sleep(2.0)
                            continue
                        break
                    raise
                except (TimeoutError, socket.timeout, urllib.error.URLError) as e:
                    last_err = e
                    if attempt < 2:
                        wait_s = 2.0 * (attempt + 1)
                        self._status(f"Google Translate timeout — retrying ({attempt + 2}/3)...")
                        self._log(f"Google Translate ({client}) timeout: {e}; retrying in {int(wait_s)}s...")
                        time.sleep(wait_s)
                        continue
                    self._log(f"Google Translate ({client}) timed out 3 times; trying fallback...")
                    break

        self._log("Google Translate rate-limited (429); trying MyMemory fallback...")
        out = []
        for ln in text.split("\n"):
            self._check_cancel()
            s = ln.strip()
            if not s:
                out.append("")
                continue
            try:
                out.append(self._mymemory_translate(s, source_lang=source_lang, target_lang=target_lang))
            except Exception as me:
                self._log(f"MyMemory fallback failed: {me}")
                if last_err:
                    raise last_err
                raise
        return "\n".join(out)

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

        if not any(TIMED_LINE_RE.match(_clean_timed_line(ln)) for ln in lines):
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
                m = TIMED_LINE_RE.match(_clean_timed_line(ln))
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
                pct = int((start_i / max(1, total)) * 100)
                self._progress(pct, f"Translating (Free) {start_i + 1}-{end_i}/{total}")
                self._status(f"Google Translate: {pct}% ({start_i + 1}-{end_i}/{total})...")
                joined = "\n".join(item[3] for item in chunk)
                translated_all = self._google_translate_free_line(joined, source_lang="auto", target_lang="km")
                parts = [x.strip() for x in translated_all.splitlines()]
                if len(parts) == len(chunk):
                    for (s_str, e_str, tag, _), km in zip(chunk, parts):
                        km = normalize_khmer_terms(km)
                        out_lines.append(f"[{s_str} - {e_str}] {tag + ' ' if tag else ''}{km}")
                else:
                    for s_str, e_str, tag, body in chunk:
                        self._check_cancel()
                        km = normalize_khmer_terms(self._google_translate_free_line(body, source_lang="auto", target_lang="km"))
                        out_lines.append(f"[{s_str} - {e_str}] {tag + ' ' if tag else ''}{km}")
                        time.sleep(0.4)
                self._progress(int((end_i / max(1, total)) * 100), f"Translating (Free) {end_i}/{total}")
                if end_i < total:
                    time.sleep(0.6)
            self._progress(100, f"Translated {total} lines")
            return "\n".join(out_lines)

        if not (api_key or "").strip():
            raise ValueError("Gemini API Key is required for Gemini AI translation (or switch to Google Translate Free).")

        resolved_model = self._resolve_gemini_model_for_engine(engine_name, model_name)
        style_rule = style_instruction(style_name)
        batch_size = 45
        all_out = []
        total = len(lines)
        for start_i in range(0, total, batch_size):
            self._check_cancel()
            batch = lines[start_i:start_i + batch_size]
            end_i = min(total, start_i + len(batch))
            pct = int((start_i / max(1, total)) * 100)
            self._progress(pct, f"Translating ({resolved_model}) {start_i + 1}-{end_i}/{total}")
            self._status(f"Translating via {resolved_model}: {pct}% ({start_i + 1}-{end_i}/{total})...")
            self._log(f"Gemini translating batch {start_i + 1}-{end_i}/{total} ({resolved_model}, {style_name})...")
            sys_inst = (
                "You are an expert Cambodian movie/drama dubbing scriptwriter translating into natural spoken Khmer. "
                f"Style: {style_rule} "
                "Output ONLY pure Khmer script (no Chinese/Thai/English words mixed in), "
                "preserving exact [start - end] timestamps and [M]/[F] speaker tags when present."
            )
            prompt = (
                f"Translate all {len(batch)} timed lines below into natural spoken Khmer for voice dubbing.\n"
                "Rules (STRICT):\n"
                "- Preserve exact [start - end] timestamps and [M]/[F] speaker tag if present on the input line.\n"
                "- Output ONLY pure Khmer script (no Chinese/Thai/Vietnamese/English words mixed in).\n"
                "- Translate meaning and emotion naturally like Cambodian TV dubbing; keep character names consistent in Khmer.\n"
                "- Game/monster boss (BOSS / 大BOSS / 领主 / 魔头) -> មេ / មេធំ.\n"
                "- Shopkeeper/business owner (老板 / 掌柜 / 店主 / 店家 / 老板娘) -> ថៅកែ / ថៅកែស្រី / ម្ចាស់ហាង (NEVER replace ថៅកែ with មេធំ).\n"
                "- System (系统 / 统子 / 老统 / 统哥) -> ប្រព័ន្ធ / លោកប្រព័ន្ធ (NEVER ថុង).\n"
                "- 母体 -> មេបិសាច / មេដើម; S卡 -> កាតអេស / កាតកម្រិតអេស; S/SS/SSS -> អេស / អេសអេស / អេសអេសអេស.\n"
                "- 老 prefix by context: 老夫/老朽/老者/老头 -> តា/លោកតា/ព្រឹទ្ធាចារ្យ; 老祖 -> បុព្វបុរស/លោកតាព្រឹទ្ធាចារ្យ; "
                "老+surname -> បង/លោក (only ពូ if clearly uncle-aged); 老弟 -> ប្អូន/ប្អូនប្រុស; 老板/老师 -> ថៅកែ/លោកគ្រូ.\n"
                "- Skip standalone non-verbal SFX (coughing, laughter, sighing, music).\n"
                "- Output ONLY the translated lines, no markdown or extra notes.\n\n"
                + "\n".join(batch)
            )
            contents = [{"role": "user", "parts": [{"text": prompt}]}]
            resp = self._call_gemini_rest(api_key, resolved_model, contents, system_instruction=sys_inst, timeout=120)
            matched_batch = []
            for ln in resp.splitlines():
                s = _clean_timed_line(ln)
                if s and TIMED_LINE_RE.match(s):
                    matched_batch.append(normalize_khmer_terms(s))
            if matched_batch:
                all_out.extend(matched_batch)
            else:
                raw_lines = [_clean_timed_line(ln) for ln in resp.splitlines() if _clean_timed_line(ln)]
                if len(raw_lines) == len(batch):
                    for orig_ln, new_ln in zip(batch, raw_lines):
                        om = TIMED_LINE_RE.match(_clean_timed_line(orig_ln))
                        if om:
                            tag, _ = strip_speaker_tag(om.group(3))
                            all_out.append(
                                f"[{om.group(1).strip()} - {om.group(2).strip()}] "
                                f"{tag + ' ' if tag else ''}{normalize_khmer_terms(new_ln)}"
                            )
                else:
                    self._log(f"Gemini batch {start_i + 1}-{end_i} returned unexpected format: {resp[:200]}")

        self._progress(100, f"Translated {len(all_out)} lines")
        out_str = "\n".join(all_out).strip()
        if not out_str:
            raise RuntimeError("Translation returned empty output. Check API key, quota, or switch to Google Translate (Free).")
        return out_str

    # ---------- Step 3: Edge-TTS (4-step fallback + retry) + FFmpeg Render ----------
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

    def _compute_smart_rate(self, clean_text, slot_dur, smart_rate_mode=SMART_RATE_MODES[0]):
        mode = (smart_rate_mode or "").strip()
        if "Normal" in mode:
            return "+0%"
        if "Fast" in mode:
            return "+15%"
        # Smart Rate: auto-fit Edge-TTS speed to the subtitle [start - end] slot
        chars = len(re.sub(r"\s+", "", clean_text or ""))
        if chars == 0 or slot_dur <= 0.25:
            return "+0%"
        est_dur = max(0.5, chars / 12.0)
        ratio = est_dur / float(slot_dur)
        if ratio > 1.05:
            pct = min(40, max(5, int(round((ratio - 1.0) * 100))))
            return f"+{pct}%"
        if ratio < 0.65 and chars >= 12:
            pct = min(10, max(5, int(round((1.0 - ratio) * 30))))
            return f"-{pct}%"
        return "+0%"

    async def _synth_edge_tts_fallback(self, text, voice, out_mp3, rate="+0%", pitch="+0Hz"):
        clean_text = sanitize_tts_text(text)
        if not clean_text:
            raise ValueError("Empty TTS text")

        fallback_voice = FEMALE_VOICE_ID if voice == MALE_VOICE_ID else MALE_VOICE_ID
        plain_text = re.sub(r"[\s.…]+$", "", clean_text).strip() or clean_text
        strict_khmer = re.sub(r"[។៕៖«»\"'…]+", " ", plain_text)
        strict_khmer = re.sub(r"[^\u1780-\u17FF0-9A-Za-z\s,.?!]", " ", strict_khmer)
        strict_khmer = re.sub(r"\s+", " ", strict_khmer).strip() or plain_text
        khmer_only = re.sub(r"[^\u1780-\u17FF0-9\s]", " ", strict_khmer)
        khmer_only = re.sub(r"\s+", " ", khmer_only).strip() or strict_khmer

        attempts_plan = [
            (clean_text, voice, rate, pitch),
            (strict_khmer, voice, "+0%", "+0Hz"),
            (khmer_only, voice, "+0%", "+0Hz"),
            (khmer_only, fallback_voice, "+0%", "+0Hz"),
        ]
        last_err = None
        for plan_idx, (act_txt, act_voice, act_rate, act_pitch) in enumerate(attempts_plan):
            self._check_cancel()
            if not re.search(r"[\u1780-\u17FFA-Za-z0-9]", act_txt or ""):
                continue
            try:
                comm = edge_tts.Communicate(act_txt, act_voice, rate=act_rate, pitch=act_pitch)
                await asyncio.wait_for(comm.save(out_mp3), timeout=25.0)
                if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 200:
                    return
                last_err = RuntimeError("Empty audio file produced by Edge-TTS")
            except InterruptedError:
                raise
            except Exception as e:
                last_err = e
                try:
                    if os.path.exists(out_mp3):
                        os.remove(out_mp3)
                except OSError:
                    pass
                if plan_idx < len(attempts_plan) - 1:
                    await asyncio.sleep(0.5 * (plan_idx + 1))

        raise RuntimeError(f"Edge-TTS failed: {last_err}")

    def _get_media_duration(self, path):
        ffprobe = find_ffprobe()
        if not ffprobe:
            return 0.0
        try:
            res = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", path],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15, env=_bundled_env(),
            )
            return max(0.0, float((res.stdout or "0").strip()))
        except Exception:
            return 0.0

    def save_srt(self, khmer_text, out_srt_path):
        entries = parse_timed_lines(khmer_text)
        blocks = []
        for idx, (s_sec, e_sec, body) in enumerate(entries, start=1):
            clean = sanitize_tts_text(body)
            if not clean:
                continue
            blocks.append(f"{idx}\n{format_srt_time(s_sec)} --> {format_srt_time(e_sec)}\n{clean}")
        content = "\n\n".join(blocks) + ("\n" if blocks else "")
        with open(out_srt_path, "w", encoding="utf-8-sig") as f:
            f.write(content)
        return out_srt_path

    def get_video_dimensions(self, path):
        """Return real display (width, height) of video using ffprobe, with ffmpeg -i fallback & rotation handling."""
        if not path or not os.path.isfile(path):
            return 1280, 720

        # 1. Try ffprobe (with rotation check)
        ffprobe = find_ffprobe()
        if ffprobe:
            try:
                res = subprocess.run(
                    [
                        ffprobe, "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height:stream_tags=rotate:stream_side_data=rotation",
                        "-of", "json", path,
                    ],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15, env=_bundled_env(),
                )
                if res.returncode == 0 and res.stdout.strip():
                    info = json.loads(res.stdout)
                    streams = info.get("streams") or []
                    if streams:
                        s0 = streams[0]
                        wi = int(s0.get("width") or 0)
                        hi = int(s0.get("height") or 0)
                        rot = 0
                        tags = s0.get("tags") or {}
                        if "rotate" in tags:
                            try:
                                rot = int(float(tags["rotate"]))
                            except Exception:
                                pass
                        for sd in s0.get("side_data_list") or []:
                            if "rotation" in sd:
                                try:
                                    rot = int(float(sd["rotation"]))
                                except Exception:
                                    pass
                        if abs(rot) % 180 == 90:
                            wi, hi = hi, wi
                        if wi > 0 and hi > 0:
                            return wi, hi
            except Exception:
                pass

        # 2. Always-available fallback: parse `ffmpeg -i` stderr (handles missing libffprobe.so on Android!)
        ffmpeg_bin = find_ffmpeg()
        if ffmpeg_bin:
            try:
                res_ff = subprocess.run(
                    [ffmpeg_bin, "-i", path],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15, env=_bundled_env(),
                )
                err = res_ff.stderr or ""
                v_lines = [ln for ln in err.splitlines() if "Video:" in ln]
                for ln in v_lines:
                    m = re.search(r"\b(\d{2,5})x(\d{2,5})\b", ln)
                    if m:
                        wi, hi = int(m.group(1)), int(m.group(2))
                        if wi >= 100 and hi >= 100:
                            # Check rotation in ffmpeg metadata
                            rot_m = re.search(r"(?:rotate\s*:\s*(-?\d+)|rotation of\s*(-?\d+(?:\.\d+)?))", err, re.IGNORECASE)
                            if rot_m:
                                rval = rot_m.group(1) or rot_m.group(2)
                                if rval and abs(int(round(float(rval)))) % 180 == 90:
                                    wi, hi = hi, wi
                            return wi, hi
            except Exception:
                pass

        return 1280, 720

    def extract_preview_frame(self, video_path, out_jpg, time_sec=None):
        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            raise RuntimeError("FFmpeg binary (libffmpeg.so) is required for video preview.")
        if not video_path or not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        dur = self._get_media_duration(video_path)
        if time_sec is None:
            t = max(0.0, dur * 0.2) if dur > 0.5 else 0.0
        else:
            t = max(0.0, min(float(time_sec), max(0.0, dur - 0.1))) if dur > 0.2 else max(0.0, float(time_sec))
        os.makedirs(os.path.dirname(os.path.abspath(out_jpg)), exist_ok=True)
        cmd = [
            ffmpeg_bin, "-y", "-ss", f"{t:.2f}", "-i", video_path,
            "-frames:v", "1", "-q:v", "3",
            "-vf", "scale='min(960,iw)':-2",
            out_jpg,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, env=_bundled_env())
        if res.returncode != 0 or not os.path.isfile(out_jpg) or os.path.getsize(out_jpg) < 100:
            raise RuntimeError(f"Could not extract preview frame: {res.stderr.decode('utf-8', errors='replace')[-200:]}")
        return out_jpg, dur, t

    def save_ass(self, khmer_text, out_ass_path, width=1080, height=1920, sub_style=None):
        st = dict(DEFAULT_SUB_STYLE)
        if isinstance(sub_style, dict):
            st.update(sub_style)
        entries = parse_timed_lines(khmer_text)
        w = max(320, int(width or 1080))
        h = max(240, int(height or 1920))
        base_fs = max(12.0, min(64.0, float(st.get("font_size", 24))))
        # Scale consistently with the mobile preview box (referenced to 720px height)
        ass_fs = max(16, int(round(base_fs * (h / 720.0))))
        outline = max(0, min(8, int(round(float(st.get("outline", 2)) * (h / 720.0)))))
        px = max(0, min(w, int(round(float(st.get("pos_x", 0.5)) * w))))
        py = max(0, min(h, int(round(float(st.get("pos_y", 0.85)) * h))))
        ass_col = _hex_to_ass_color(st.get("color_hex", "#FFFF00"))

        header = (
            "[Script Info]\n"
            "ScriptType: v4.00+\n"
            f"PlayResX: {w}\n"
            f"PlayResY: {h}\n"
            "WrapStyle: 0\n"
            "ScaledBorderAndShadow: yes\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
            "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Default,Noto Sans Khmer,{ass_fs},{ass_col},&H000000FF,&H99000000,&H99000000,"
            f"-1,0,0,0,100,100,0,0,3,{max(4, outline * 2)},0,5,20,20,20,1\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        )
        lines = []
        for s_sec, e_sec, body in entries:
            clean = sanitize_tts_text(body)
            if not clean:
                continue
            clean_ass = clean.replace("{", "").replace("}", "").replace("\n", "\\N")
            lines.append(
                f"Dialogue: 0,{_format_ass_time(s_sec)},{_format_ass_time(e_sec)},Default,,0,0,0,,"
                f"{{\\an5\\pos({px},{py})}}{clean_ass}"
            )
        with open(out_ass_path, "w", encoding="utf-8-sig") as f:
            f.write(header + "\n".join(lines) + "\n")
        return out_ass_path

    def _build_ducked_orig_wav(self, ffmpeg_bin, video_path, out_wav, speech_intervals, base_vol=0.08, pad_sec=1.0, fade_sec=0.05):
        """
        Stream original video audio at base_vol (e.g. 0.08 or 0.09), completely muting
        [start - pad_sec, end + pad_sec] around every translated Khmer clip with a smooth 50ms ramp.
        """
        mute_ranges = _merge_intervals([(s - pad_sec, e + pad_sec) for s, e in (speech_intervals or [])])
        sr = 24000
        ch = 2
        frame_bytes = ch * 2
        cmd = [
            ffmpeg_bin, "-v", "error", "-i", video_path,
            "-vn", "-af", "aresample=async=1:first_pts=0",
            "-f", "s16le", "-acodec", "pcm_s16le",
            "-ar", str(sr), "-ac", str(ch), "pipe:1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
        wrote_any = False
        cur_frame = 0
        chunk_frames = 2400  # 100ms per chunk (fast & low RAM)
        read_bytes = chunk_frames * frame_bytes
        m_idx = 0
        n_m = len(mute_ranges)
        try:
            with wave.open(out_wav, "wb") as wf:
                wf.setnchannels(ch)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                while True:
                    self._check_cancel()
                    raw = proc.stdout.read(read_bytes)
                    if not raw:
                        break
                    usable = (len(raw) // frame_bytes) * frame_bytes
                    if usable <= 0:
                        continue
                    n_frames = usable // frame_bytes
                    t0 = cur_frame / float(sr)
                    t1 = (cur_frame + n_frames) / float(sr)
                    cur_frame += n_frames
                    wrote_any = True

                    # Advance mute range pointer
                    while m_idx < n_m and mute_ranges[m_idx][1] <= t0:
                        m_idx += 1

                    # Collect overlapping mute ranges for this 100ms chunk
                    ov = []
                    j = m_idx
                    while j < n_m and mute_ranges[j][0] < t1:
                        ov.append(mute_ranges[j])
                        j += 1

                    # Case 1: completely outside all mute intervals -> constant base_vol
                    if not ov:
                        samples = array.array("h")
                        samples.frombytes(raw[:usable])
                        scaled = array.array("h", (int(x * base_vol) for x in samples))
                        wf.writeframes(scaled.tobytes())
                        continue

                    # Case 2: completely inside a mute interval (beyond fade edges) -> pure silence
                    if len(ov) == 1 and ov[0][0] <= t0 - fade_sec and ov[0][1] >= t1 + fade_sec:
                        wf.writeframes(b"\x00" * usable)
                        continue

                    # Case 3: edge/fade transition -> smooth 50ms linear ramp per frame
                    samples = array.array("h")
                    samples.frombytes(raw[:usable])
                    for fi in range(n_frames):
                        t = t0 + (fi / float(sr))
                        gain = base_vol
                        for ms, me in ov:
                            if ms <= t <= me:
                                gain = 0.0
                                break
                            if fade_sec > 0.0:
                                if ms - fade_sec < t < ms:
                                    g = base_vol * ((ms - t) / fade_sec)
                                    if g < gain:
                                        gain = g
                                elif me < t < me + fade_sec:
                                    g = base_vol * ((t - me) / fade_sec)
                                    if g < gain:
                                        gain = g
                        idx0 = fi * ch
                        if gain == 0.0:
                            samples[idx0] = 0
                            samples[idx0 + 1] = 0
                        else:
                            samples[idx0] = int(samples[idx0] * gain)
                            samples[idx0 + 1] = int(samples[idx0 + 1] * gain)
                    wf.writeframes(samples.tobytes())
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
        return wrote_any and os.path.isfile(out_wav) and os.path.getsize(out_wav) > 44

    def render_dub(
        self,
        video_path,
        khmer_text,
        out_dir,
        voice_mode=VOICE_MODES[0],
        orig_volume=0.40,
        ai_volume=1.2,
        burn_subtitles=False,
        smart_rate_mode=SMART_RATE_MODES[0],
        duck_mute_pad=1.0,
        sub_style=None,
        logo_config=None,
    ):
        self._check_cancel()
        if edge_tts is None:
            raise RuntimeError("edge-tts package is not installed.")
        entries = parse_timed_lines(khmer_text)
        if not entries:
            raise ValueError("No valid [start - end] lines in Khmer Script. Translate first or paste timed lines.")

        os.makedirs(out_dir, exist_ok=True)
        has_video = bool(video_path and os.path.exists(video_path))
        base = os.path.splitext(os.path.basename(video_path))[0] if has_video else "khmer_dub"
        work_dir = os.path.join(out_dir, f".tmp_{uuid.uuid4().hex[:8]}")
        os.makedirs(work_dir, exist_ok=True)

        srt_path = os.path.join(work_dir if has_video else out_dir, f"{base}_khmer.srt")
        self.save_srt(khmer_text, srt_path)
        self._log(f"Saved Khmer subtitles: {srt_path}")

        # Synthesize all Edge-TTS clips with 4-step fallback + retry pass
        clips_map = {}
        failed_items = []
        last_tts_err = None
        total = len(entries)
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            for idx, (s_sec, e_sec, body) in enumerate(entries, start=1):
                self._check_cancel()
                voice, clean_txt = self._pick_voice(body, voice_mode, idx - 1)
                clean_txt = sanitize_tts_text(clean_txt)
                if not clean_txt:
                    continue
                mp3_p = os.path.join(work_dir, f"clip_{idx:04d}.mp3")
                next_s = entries[idx][0] if idx < total else 0.0
                slot_dur = max(0.2, (next_s - s_sec - 0.05) if next_s > s_sec + 0.25 else (e_sec - s_sec))
                tts_rate = self._compute_smart_rate(clean_txt, slot_dur, smart_rate_mode)
                tts_pct = int(((idx - 1) / max(1, total)) * 65)
                rate_tag = f" {tts_rate}" if tts_rate != "+0%" else ""
                self._progress(tts_pct, f"Khmer TTS ({idx}/{total}){rate_tag}")
                self._status(f"Generating Khmer TTS: {tts_pct}% ({idx}/{total}){rate_tag}...")
                try:
                    loop.run_until_complete(self._synth_edge_tts_fallback(clean_txt, voice, mp3_p, rate=tts_rate))
                    if os.path.exists(mp3_p) and os.path.getsize(mp3_p) > 200:
                        clips_map[idx] = (mp3_p, s_sec, e_sec)
                except Exception as err:
                    last_tts_err = err
                    failed_items.append((idx, s_sec, e_sec, voice, clean_txt, mp3_p, tts_rate))
                    self._log(f"TTS line #{idx} warning: {err}")

            # Sequential retry pass for any failed clips
            if failed_items:
                self._progress(66, f"Retrying {len(failed_items)} TTS line(s)")
                self._log(f"Retrying {len(failed_items)} failed TTS line(s)...")
                time.sleep(1.0)
                for idx, s_sec, e_sec, voice, clean_txt, mp3_p, tts_rate in failed_items:
                    self._check_cancel()
                    self._status(f"Retrying TTS line #{idx}...")
                    try:
                        loop.run_until_complete(self._synth_edge_tts_fallback(clean_txt, voice, mp3_p, rate=tts_rate))
                        if os.path.exists(mp3_p) and os.path.getsize(mp3_p) > 200:
                            clips_map[idx] = (mp3_p, s_sec, e_sec)
                            self._log(f"TTS line #{idx} retry succeeded!")
                    except Exception as err:
                        last_tts_err = err
                        self._log(f"TTS line #{idx} retry failed: {err}")
        finally:
            loop.close()

        clips = [clips_map[k] for k in sorted(clips_map.keys())]
        if not clips:
            shutil.rmtree(work_dir, ignore_errors=True)
            detail = f" ({last_tts_err})" if last_tts_err else ""
            raise RuntimeError(f"No TTS audio clips could be generated{detail}. Check internet connection.")

        ffmpeg_bin = find_ffmpeg()
        self._log(f"FFmpeg binary: {ffmpeg_bin or 'NOT FOUND'}")
        if not ffmpeg_bin:
            saved_audio_dir = os.path.join(out_dir, f"{base}_khmer_clips")
            shutil.copytree(work_dir, saved_audio_dir, dirs_exist_ok=True)
            shutil.rmtree(work_dir, ignore_errors=True)
            self._log("FFmpeg not found on device; saved TTS MP3 clips & .srt.")
            return {"srt": srt_path, "clips_dir": saved_audio_dir, "video": None}

        try:
            # Build single 24kHz mono WAV voice track aligned to timestamps
            self._progress(72, "Mixing Khmer voice track")
            self._status("Mixing Khmer voice track...")
            vid_dur = self._get_media_duration(video_path) if has_video else 0.0
            max_end = max(e for _, _, e in clips)
            total_dur = max(vid_dur, max_end + 2.5, 1.0)

            sr = 24000
            total_samples = int(round(total_dur * sr))
            voice_wav = os.path.join(work_dir, "voice_track.wav")
            buf = bytearray(total_samples * 2)
            speech_intervals = []

            n_clips = max(1, len(clips))
            for c_idx, (clip_p, s_sec, _) in enumerate(clips, start=1):
                if c_idx == 1 or c_idx % max(1, n_clips // 8) == 0 or c_idx == n_clips:
                    self._progress(72 + (c_idx / n_clips) * 10, f"Mixing audio ({c_idx}/{n_clips})")
                self._check_cancel()
                proc = subprocess.run(
                    [
                        ffmpeg_bin, "-v", "error", "-i", clip_p,
                        "-af", f"volume={ai_volume:.2f}",
                        "-f", "s16le", "-acodec", "pcm_s16le",
                        "-ar", str(sr), "-ac", "1", "pipe:1",
                    ],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,env=_bundled_env())
                pcm = proc.stdout
                if not pcm:
                    continue
                next_s = clips[c_idx][1] if c_idx < len(clips) else 0.0
                gap_dur = (next_s - s_sec - 0.02) if next_s > s_sec + 0.15 else 0.0
                clip_dur = (len(pcm) // 2) / float(sr)
                if "Smart" in (smart_rate_mode or "") and gap_dur > 0.15 and clip_dur > gap_dur * 1.04:
                    # Speed up cleanly so the FULL sentence finishes without ever cutting off the ending
                    speed = min(1.40, clip_dur / gap_dur)
                    af_chain = f"volume={ai_volume:.2f},atempo={speed:.3f}"
                    proc2 = subprocess.run(
                        [
                            ffmpeg_bin, "-v", "error", "-i", clip_p,
                            "-af", af_chain,
                            "-f", "s16le", "-acodec", "pcm_s16le",
                            "-ar", str(sr), "-ac", "1", "pipe:1",
                        ],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env(),
                    )
                    if proc2.stdout:
                        pcm = proc2.stdout
                start_byte = int(round(s_sec * sr)) * 2
                usable = (len(pcm) // 2) * 2
                actual_dur = (usable // 2) / float(sr)
                if actual_dur > 0.05:
                    speech_intervals.append((s_sec, s_sec + actual_dur))
                # Dynamically extend buffer so the ending of the clip (even the last line) is never chopped
                needed = start_byte + usable
                if needed > len(buf):
                    buf.extend(b"\x00" * (needed - len(buf)))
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

            out_m4a = os.path.join(work_dir if has_video else out_dir, f"{base}_khmer.m4a")
            out_mp4 = os.path.join(out_dir, f"{base}_khmer.mp4")

            if orig_volume > 0.001 and has_video:
                orig_duck_wav = None
                if duck_mute_pad > 0.0 and speech_intervals:
                    self._progress(82, f"Ducking original audio ({int(round(orig_volume * 100))}%, mute ±{duck_mute_pad:g}s)")
                    self._status(f"Ducking original audio ({int(round(orig_volume * 100))}%, mute ±{duck_mute_pad:g}s)...")
                    cand_wav = os.path.join(work_dir, "orig_ducked.wav")
                    try:
                        if self._build_ducked_orig_wav(
                            ffmpeg_bin, video_path, cand_wav, speech_intervals,
                            base_vol=orig_volume, pad_sec=duck_mute_pad, fade_sec=0.05,
                        ):
                            orig_duck_wav = cand_wav
                    except InterruptedError:
                        raise
                    except Exception as de_err:
                        self._log(f"Ducking fallback to constant volume: {de_err}")

                self._progress(85, "Encoding mixed audio (.m4a)")
                self._status("Encoding mixed audio (.m4a)...")
                if orig_duck_wav:
                    fc = (
                        "[0:a]aformat=sample_rates=44100:channel_layouts=stereo[a0];"
                        "[1:a]aformat=sample_rates=44100:channel_layouts=stereo[a1];"
                        "[a0][a1]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95[aout]"
                    )
                    in_src = orig_duck_wav
                else:
                    fc = (
                        f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,volume={orig_volume:.3f}[a0];"
                        "[1:a]aformat=sample_rates=44100:channel_layouts=stereo[a1];"
                        "[a0][a1]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95[aout]"
                    )
                    in_src = video_path
                res_a = subprocess.run(
                    [
                        ffmpeg_bin, "-y", "-i", in_src, "-i", voice_wav,
                        "-filter_complex", fc, "-map", "[aout]",
                        "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
                        out_m4a,
                    ],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env(),
                )
                if res_a.returncode != 0 or not os.path.exists(out_m4a) or os.path.getsize(out_m4a) == 0:
                    raise RuntimeError(f"FFmpeg audio mix failed: {res_a.stderr.decode('utf-8', errors='replace')[-250:]}")
            else:
                self._progress(84, "Encoding Khmer audio (.m4a)")
                self._status("Encoding Khmer audio (.m4a)...")
                res_a = subprocess.run(
                    [
                        ffmpeg_bin, "-y", "-i", voice_wav,
                        "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
                        out_m4a,
                    ],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,env=_bundled_env())
                if res_a.returncode != 0 or not os.path.exists(out_m4a) or os.path.getsize(out_m4a) == 0:
                    raise RuntimeError(f"FFmpeg audio encode failed: {res_a.stderr.decode('utf-8', errors='replace')[-250:]}")

            if not has_video:
                self._log(f"No video selected; saved audio (.m4a): {out_m4a}")
                return {"srt": srt_path, "audio": out_m4a, "video": None}

            self._progress(92, "Merging audio into video")
            self._status("Merging dubbed audio into video...")
            logo_path = ""
            if isinstance(logo_config, dict) and logo_config.get("enabled"):
                cand_lp = str(logo_config.get("path") or "").strip()
                if cand_lp and os.path.isfile(cand_lp) and os.path.getsize(cand_lp) > 0:
                    logo_path = cand_lp
            has_logo = bool(logo_path)

            if burn_subtitles or has_logo:
                vw, vh = self.get_video_dimensions(video_path)
                if burn_subtitles:
                    ass_path = os.path.join(work_dir, "styled_sub.ass")
                    self.save_ass(khmer_text, ass_path, width=vw, height=vh, sub_style=sub_style)
                    esc_ass = ass_path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
                    fonts_dir = (os.environ.get("KHMERDUB_APP_DIR") or os.path.dirname(os.path.abspath(__file__))).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")

                if has_logo:
                    size_frac = max(0.05, min(0.60, float(logo_config.get("size_frac", 0.16))))
                    lpx = max(0.0, min(1.0, float(logo_config.get("pos_x", 0.85))))
                    lpy = max(0.0, min(1.0, float(logo_config.get("pos_y", 0.10))))
                    logo_w = max(24, int(round(vw * size_frac)))
                    if logo_w % 2 == 1:
                        logo_w += 1
                    cx = int(round(lpx * vw))
                    cy = int(round(lpy * vh))
                    ox = f"max(0\\,min(main_w-overlay_w\\,{cx}-overlay_w/2))"
                    oy = f"max(0\\,min(main_h-overlay_h\\,{cy}-overlay_h/2))"
                    if burn_subtitles:
                        fc_v = (
                            f"[1:v]scale={logo_w}:-2[lg];"
                            f"[0:v]subtitles='{esc_ass}':fontsdir='{fonts_dir}'[sv];"
                            f"[sv][lg]overlay=x='{ox}':y='{oy}':format=auto[vout]"
                        )
                    else:
                        fc_v = (
                            f"[1:v]scale={logo_w}:-2[lg];"
                            f"[0:v][lg]overlay=x='{ox}':y='{oy}':format=auto[vout]"
                        )
                    cmd_v = [
                        ffmpeg_bin, "-y", "-i", video_path, "-i", logo_path, "-i", out_m4a,
                        "-filter_complex", fc_v,
                        "-map", "[vout]", "-map", "2:a:0",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                        "-c:a", "copy", "-shortest", "-movflags", "+faststart",
                        out_mp4,
                    ]
                else:
                    cmd_v = [
                        ffmpeg_bin, "-y", "-i", video_path, "-i", out_m4a,
                        "-vf", f"subtitles='{esc_ass}':fontsdir='{fonts_dir}'",
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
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
            res = subprocess.run(cmd_v, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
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
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,env=_bundled_env())
                if res.returncode != 0:
                    raise RuntimeError(f"FFmpeg merge failed: {res.stderr.decode('utf-8', errors='replace')[-250:]}")

            self._progress(100, "Render complete")
            self._log(f"Rendered video saved: {out_mp4}")
            return {"srt": None, "audio": None, "video": out_mp4}
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def merge_videos(self, video_paths, out_mp4_path):
        """Concatenate multiple rendered MP4 videos into one MP4 (fast stream-copy first, re-encode fallback)."""
        self._check_cancel()
        valid = [p for p in (video_paths or []) if p and os.path.isfile(p) and os.path.getsize(p) > 0]
        if len(valid) < 2:
            return valid[0] if valid else None

        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            raise RuntimeError("FFmpeg binary (libffmpeg.so) is required to merge videos.")

        os.makedirs(os.path.dirname(os.path.abspath(out_mp4_path)), exist_ok=True)
        list_txt = os.path.join(os.path.dirname(os.path.abspath(out_mp4_path)), f".concat_{uuid.uuid4().hex[:8]}.txt")
        try:
            lines = []
            for vp in valid:
                safe_p = os.path.abspath(vp).replace("\\", "/").replace("'", "'\\''")
                lines.append(f"file '{safe_p}'")
            with open(list_txt, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")

            self._progress(25, f"Merging {len(valid)} videos (fast copy)")
            self._status(f"Merging {len(valid)} videos (fast copy)...")
            self._log(f"Merging {len(valid)} rendered videos -> {out_mp4_path}")
            cmd_copy = [
                ffmpeg_bin, "-y", "-f", "concat", "-safe", "0",
                "-i", list_txt, "-c", "copy", "-movflags", "+faststart",
                out_mp4_path,
            ]
            res = subprocess.run(cmd_copy, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
            if res.returncode == 0 and os.path.isfile(out_mp4_path) and os.path.getsize(out_mp4_path) > 0:
                self._progress(100, "Merge complete")
                self._log(f"Merged video saved (fast copy): {out_mp4_path}")
                return out_mp4_path

            self._progress(60, f"Merging {len(valid)} videos (re-encoding)")
            self._status(f"Merging {len(valid)} videos (re-encoding)...")
            self._log("Stream-copy merge failed; retrying with libx264/aac re-encode...")
            cmd_enc = [
                ffmpeg_bin, "-y", "-f", "concat", "-safe", "0",
                "-i", list_txt,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
                "-movflags", "+faststart",
                out_mp4_path,
            ]
            res2 = subprocess.run(cmd_enc, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
            if res2.returncode != 0 or not os.path.isfile(out_mp4_path) or os.path.getsize(out_mp4_path) == 0:
                err_tail = res2.stderr.decode("utf-8", errors="replace").strip()[-260:]
                raise RuntimeError(f"FFmpeg merge all failed: {err_tail}")
            self._progress(100, "Merge complete")
            self._log(f"Merged video saved (re-encoded): {out_mp4_path}")
            return out_mp4_path
        finally:
            if os.path.exists(list_txt):
                try:
                    os.remove(list_txt)
                except OSError:
                    pass

    def split_video(self, video_path, out_dir, chunk_minutes=5):
        """Split a video into equal-duration MP4 parts (fast stream-copy first, re-encode fallback)."""
        self._check_cancel()
        if not video_path or not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        mins = int(chunk_minutes or 0)
        if mins <= 0:
            return [video_path]

        seg_sec = mins * 60
        dur = self._get_media_duration(video_path)
        if 0.0 < dur <= seg_sec + 1.0:
            self._log(f"Video ({dur:.1f}s) is already shorter than {mins} min; no split needed.")
            self._progress(100, f"No split needed (<= {mins}m)")
            return [video_path]

        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            raise RuntimeError("FFmpeg binary (libffmpeg.so) is required to split videos.")

        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(video_path))[0]
        # Avoid colliding with old parts from a previous run
        part_prefix = f"{stem}_{mins}m_part"
        for old_f in os.listdir(out_dir):
            if old_f.startswith(part_prefix) and old_f.endswith(".mp4"):
                try:
                    os.remove(os.path.join(out_dir, old_f))
                except OSError:
                    pass
        pattern = os.path.join(out_dir, f"{part_prefix}%02d.mp4")

        self._progress(20, f"Splitting video every {mins} min (fast copy)")
        self._status(f"Splitting video every {mins} min...")
        cmd_copy = [
            ffmpeg_bin, "-y", "-i", video_path,
            "-map", "0:v:0", "-map", "0:a?",
            "-c", "copy",
            "-f", "segment", "-segment_time", str(seg_sec),
            "-segment_start_number", "1", "-reset_timestamps", "1",
            "-movflags", "+faststart",
            pattern,
        ]
        res = subprocess.run(cmd_copy, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
        parts = sorted(
            os.path.join(out_dir, fn)
            for fn in os.listdir(out_dir)
            if fn.startswith(part_prefix) and fn.endswith(".mp4")
            and os.path.getsize(os.path.join(out_dir, fn)) > 0
        )
        if res.returncode == 0 and parts:
            self._progress(100, f"Split into {len(parts)} part(s)")
            self._log(f"Split complete (fast copy): {len(parts)} part(s)")
            return parts

        self._progress(55, f"Splitting every {mins} min (re-encoding)")
        self._status(f"Re-encoding split parts ({mins} min)...")
        cmd_enc = [
            ffmpeg_bin, "-y", "-i", video_path,
            "-map", "0:v:0", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
            "-force_key_frames", f"expr:gte(t,n_forced*{seg_sec})",
            "-f", "segment", "-segment_time", str(seg_sec),
            "-segment_start_number", "1", "-reset_timestamps", "1",
            "-movflags", "+faststart",
            pattern,
        ]
        res2 = subprocess.run(cmd_enc, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
        parts = sorted(
            os.path.join(out_dir, fn)
            for fn in os.listdir(out_dir)
            if fn.startswith(part_prefix) and fn.endswith(".mp4")
            and os.path.getsize(os.path.join(out_dir, fn)) > 0
        )
        if res2.returncode != 0 or not parts:
            err_tail = res2.stderr.decode("utf-8", errors="replace").strip()[-260:]
            raise RuntimeError(f"FFmpeg split failed: {err_tail}")
        self._progress(100, f"Split into {len(parts)} part(s)")
        self._log(f"Split complete (re-encoded): {len(parts)} part(s)")
        return parts

    def _sanitize_dl_filename(self, title, fallback="video"):
        clean = re.sub(r'[\\/:*?"<>|\r\n\t]+', " ", str(title or "")).strip()
        clean = re.sub(r"\s+", "_", clean).strip("._")
        if not clean:
            clean = fallback
        return clean[:64]

    def _http_get_json(self, url, headers=None, timeout=25):
        hdrs = {
            "User-Agent": (
                "Mozilla/5.0 (Linux; Android 13; Mobile) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0.0.0 Mobile Safari/537.36"
            )
        }
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def _download_stream_to_file(self, url, dst_path, headers=None, prog_start=0.0, prog_end=100.0, label="Downloading"):
        hdrs = {
            "User-Agent": (
                "Mozilla/5.0 (Linux; Android 13; Mobile) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0.0.0 Mobile Safari/537.36"
            ),
            "Accept": "*/*",
            "Accept-Encoding": "identity",
        }
        if headers:
            hdrs.update(headers)
        span = max(0.0, prog_end - prog_start)

        def _direct_get():
            req = urllib.request.Request(url, headers=hdrs)
            downloaded = 0
            last_pct = -1
            with urllib.request.urlopen(req, timeout=45) as resp, open(dst_path, "wb") as f:
                total = int(resp.headers.get("Content-Length") or 0)
                while True:
                    self._check_cancel()
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        local_pct = int(downloaded * 100 / total)
                        if local_pct >= last_pct + 4 or local_pct == 100:
                            last_pct = local_pct
                            overall = prog_start + (local_pct / 100.0) * span
                            self._progress(overall, f"{label}: {local_pct}% ({downloaded / 1048576:.1f}/{total / 1048576:.1f} MB)")
            return downloaded

        def _ranged_get():
            # Fallback for CDNs (e.g. googlevideo.com) that return 403 on bare GET requests
            range_step = 4 * 1024 * 1024
            pos = 0
            total = 0
            last_pct = -1
            with open(dst_path, "wb") as f:
                while True:
                    self._check_cancel()
                    r_hdrs = dict(hdrs)
                    r_hdrs["Range"] = f"bytes={pos}-{pos + range_step - 1}"
                    req = urllib.request.Request(url, headers=r_hdrs)
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        cr = resp.headers.get("Content-Range") or ""
                        if "/" in cr:
                            try:
                                total = int(cr.split("/")[-1])
                            except ValueError:
                                pass
                        got = 0
                        while True:
                            self._check_cancel()
                            chunk = resp.read(65536)
                            if not chunk:
                                break
                            f.write(chunk)
                            got += len(chunk)
                        pos += got
                        if total > 0:
                            local_pct = min(100, int(pos * 100 / total))
                            if local_pct >= last_pct + 4 or local_pct == 100:
                                last_pct = local_pct
                                overall = prog_start + (local_pct / 100.0) * span
                                self._progress(overall, f"{label}: {local_pct}% ({pos / 1048576:.1f}/{total / 1048576:.1f} MB)")
                        if got == 0 or (total > 0 and pos >= total) or got < range_step:
                            break
            return pos

        try:
            downloaded = _direct_get()
        except urllib.error.HTTPError as e:
            if e.code == 403:
                downloaded = _ranged_get()
            else:
                raise
        if downloaded < 1024:
            raise RuntimeError(f"Downloaded stream too small ({downloaded} bytes).")
        return dst_path

    def _resolve_bilibili_url(self, raw_url):
        s = (raw_url or "").strip()
        if "b23.tv" in s.lower():
            req = urllib.request.Request(
                s,
                headers={"User-Agent": "Mozilla/5.0 (Linux; Android 13; Mobile) Chrome/120.0.0.0"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                s = resp.geturl() or s
        m_bv = re.search(r"(BV[0-9A-Za-z]{10})", s)
        if m_bv:
            return m_bv.group(1), None
        m_av = re.search(r"(?:av|aid=)(\d+)", s, re.IGNORECASE)
        if m_av:
            return None, m_av.group(1)
        return None, None

    def _download_bilibili(self, url, out_dir):
        bvid, aid = self._resolve_bilibili_url(url)
        if not bvid and not aid:
            raise ValueError("Invalid Bilibili link. Paste a bilibili.com/video/BV... or b23.tv link.")

        # Normal cookie-free Bilibili headers (NO SESSDATA, NO yt-dlp)
        bili_hdrs = {
            "Referer": "https://www.bilibili.com/",
            "Origin": "https://www.bilibili.com",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
        # Fetch real anonymous buvid3/buvid4 from Bilibili public spi endpoint to avoid HTTP 412 (NO login / NO SESSDATA)
        try:
            spi = self._http_get_json("https://api.bilibili.com/x/frontend/finger/spi", headers=bili_hdrs, timeout=15)
            spi_data = (spi.get("data") or {}) if spi.get("code") == 0 else {}
            b3 = spi_data.get("b_3")
            b4 = spi_data.get("b_4")
            if b3:
                bili_hdrs["Cookie"] = f"buvid3={b3}" + (f"; buvid4={b4}" if b4 else "")
        except Exception:
            pass

        self._progress(5, "Fetching Bilibili video info")
        view_q = f"bvid={bvid}" if bvid else f"aid={aid}"
        try:
            info = self._http_get_json(f"https://api.bilibili.com/x/web-interface/view?{view_q}", headers=bili_hdrs)
        except urllib.error.HTTPError as e412:
            if e412.code == 412:
                # Retry once with anonymous Set-Cookie from bilibili.com homepage (still NO login / NO SESSDATA)
                import http.cookiejar
                cj = http.cookiejar.CookieJar()
                opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
                req_hp = urllib.request.Request("https://www.bilibili.com/", headers={"User-Agent": bili_hdrs["User-Agent"]})
                with opener.open(req_hp, timeout=15):
                    pass
                cookie_pairs = [f"{c.name}={c.value}" for c in cj]
                if cookie_pairs:
                    bili_hdrs["Cookie"] = "; ".join(cookie_pairs)
                info = self._http_get_json(f"https://api.bilibili.com/x/web-interface/view?{view_q}", headers=bili_hdrs)
            else:
                raise
        if info.get("code") != 0 or not info.get("data"):
            raise RuntimeError(f"Bilibili info error: {info.get('message') or 'Video unavailable'}")
        data = info["data"]
        bvid = data.get("bvid") or bvid
        cid = data.get("cid")
        title = data.get("title") or bvid or f"bilibili_{aid}"
        safe_name = self._sanitize_dl_filename(title, fallback=bvid or "bilibili")
        out_mp4 = os.path.join(out_dir, f"{safe_name}.mp4")
        if not cid:
            raise RuntimeError("Bilibili returned no video cid.")

        # Try DASH (720p/480p/360p) + FFmpeg mux first
        ffmpeg_bin = find_ffmpeg()
        if ffmpeg_bin:
            play_dash = self._http_get_json(
                f"https://api.bilibili.com/x/player/playurl?bvid={bvid}&cid={cid}&qn=64&fnval=16&fourk=0",
                headers=bili_hdrs,
            )
            dash = ((play_dash.get("data") or {}).get("dash")) if play_dash.get("code") == 0 else None
            if dash and dash.get("video") and dash.get("audio"):
                v_list = sorted(dash["video"], key=lambda x: abs(int(x.get("height") or 720) - 720))
                a_list = sorted(dash["audio"], key=lambda x: int(x.get("bandwidth") or 0), reverse=True)
                v_url = v_list[0].get("baseUrl") or v_list[0].get("base_url")
                a_url = a_list[0].get("baseUrl") or a_list[0].get("base_url")
                if v_url and a_url:
                    uid = uuid.uuid4().hex[:6]
                    tmp_v = os.path.join(out_dir, f".bili_v_{uid}.m4s")
                    tmp_a = os.path.join(out_dir, f".bili_a_{uid}.m4s")
                    try:
                        self._download_stream_to_file(v_url, tmp_v, headers=bili_hdrs, prog_start=10, prog_end=68, label="Bilibili Video")
                        self._download_stream_to_file(a_url, tmp_a, headers=bili_hdrs, prog_start=68, prog_end=90, label="Bilibili Audio")
                        self._progress(92, "Muxing Bilibili MP4")
                        res = subprocess.run(
                            [ffmpeg_bin, "-y", "-i", tmp_v, "-i", tmp_a, "-c", "copy", "-movflags", "+faststart", out_mp4],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env(),
                        )
                        if res.returncode == 0 and os.path.isfile(out_mp4) and os.path.getsize(out_mp4) > 1024:
                            self._progress(100, "Bilibili download complete")
                            return out_mp4, title
                    finally:
                        for tp in (tmp_v, tmp_a):
                            if os.path.exists(tp):
                                try:
                                    os.remove(tp)
                                except OSError:
                                    pass

        # Fallback: single progressive MP4 (durl)
        play_prog = self._http_get_json(
            f"https://api.bilibili.com/x/player/playurl?bvid={bvid}&cid={cid}&qn=64&fnval=0&platform=html5&high_quality=1",
            headers=bili_hdrs,
        )
        durl = ((play_prog.get("data") or {}).get("durl")) if play_prog.get("code") == 0 else None
        if durl and durl[0].get("url"):
            self._download_stream_to_file(durl[0]["url"], out_mp4, headers=bili_hdrs, prog_start=10, prog_end=98, label="Bilibili MP4")
            self._progress(100, "Bilibili download complete")
            return out_mp4, title
        play_plain = self._http_get_json(
            f"https://api.bilibili.com/x/player/playurl?bvid={bvid}&cid={cid}&qn=64&fnval=0",
            headers=bili_hdrs,
        )
        durl2 = ((play_plain.get("data") or {}).get("durl")) if play_plain.get("code") == 0 else None
        if durl2 and durl2[0].get("url"):
            self._download_stream_to_file(durl2[0]["url"], out_mp4, headers=bili_hdrs, prog_start=10, prog_end=98, label="Bilibili MP4")
            self._progress(100, "Bilibili download complete")
            return out_mp4, title
        raise RuntimeError("Could not get a playable Bilibili stream URL.")

    def _extract_youtube_id(self, url):
        s = (url or "").strip()
        for pat in (
            r"(?:v=|/v/|youtu\.be/|/embed/|/shorts/)([A-Za-z0-9_-]{11})",
            r"^([A-Za-z0-9_-]{11})$",
        ):
            m = re.search(pat, s)
            if m:
                return m.group(1)
        return None

    def _find_cookies_file(self, out_dir):
        candidates = [
            os.path.join(out_dir, "cookies.txt"),
            os.path.join(os.path.dirname(os.path.abspath(out_dir)), "cookies.txt"),
            "/sdcard/Download/cookies.txt",
            "/sdcard/Download/KhmerDubStudio/cookies.txt",
        ]
        for p in candidates:
            if p and os.path.isfile(p) and os.path.getsize(p) > 20:
                return p
        return None

    def _download_with_ytdlp(self, url, out_dir, label="YouTube"):
        import yt_dlp

        os.makedirs(out_dir, exist_ok=True)
        ffmpeg_bin = find_ffmpeg()
        cookies_path = self._find_cookies_file(out_dir)

        def _hook(d):
            self._check_cancel()
            status = d.get("status")
            if status == "downloading":
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                done = d.get("downloaded_bytes") or 0
                if total > 0:
                    pct = 5.0 + (done / float(total)) * 88.0
                    self._progress(pct, f"{label}: {int(done * 100 / total)}% ({done / 1048576:.1f}/{total / 1048576:.1f} MB)")
            elif status == "finished":
                self._progress(94, f"Finalizing {label} MP4")

        class _SilentLogger:
            def debug(self, _msg):
                pass
            def info(self, _msg):
                pass
            def warning(self, _msg):
                pass
            def error(self, _msg):
                pass

        ydl_opts = {
            "format": "best[ext=mp4][height<=720]/bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/best[height<=720]/best",
            "outtmpl": os.path.join(out_dir, "%(title).60s_%(id)s.%(ext)s"),
            "merge_output_format": "mp4",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "no_color": True,
            "logtostderr": False,
            "logger": _SilentLogger(),
            "retries": 3,
            "fragment_retries": 3,
            "http_chunk_size": 4 * 1024 * 1024,
            "progress_hooks": [_hook],
            "source_address": None,
        }
        if ffmpeg_bin:
            ydl_opts["ffmpeg_location"] = ffmpeg_bin
        if cookies_path:
            ydl_opts["cookiefile"] = cookies_path
            self._log(f"Using cookies.txt: {cookies_path}")

        self._progress(4, f"Fetching {label} info (yt-dlp)")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if not info:
                raise RuntimeError("yt-dlp returned no video info.")
            title = info.get("title") or info.get("id") or "video"
            final_path = ""
            req_dls = info.get("requested_downloads") or []
            if req_dls and req_dls[0].get("filepath"):
                final_path = req_dls[0]["filepath"]
            if not final_path or not os.path.isfile(final_path):
                final_path = ydl.prepare_filename(info)
            if not os.path.isfile(final_path):
                stem = os.path.splitext(final_path)[0]
                if os.path.isfile(stem + ".mp4"):
                    final_path = stem + ".mp4"
            if not os.path.isfile(final_path) or os.path.getsize(final_path) < 1024:
                raise RuntimeError("yt-dlp finished but output MP4 was not found.")
            self._progress(100, f"{label} download complete")
            return final_path, title

    def _download_youtube(self, url, out_dir):
        vid = self._extract_youtube_id(url)
        if not vid:
            raise ValueError("Invalid YouTube link. Paste a youtube.com or youtu.be link.")

        ytdlp_err = None
        try:
            import yt_dlp  # noqa: F401
            has_ytdlp = True
        except ImportError:
            has_ytdlp = False

        if has_ytdlp:
            try:
                return self._download_with_ytdlp(f"https://www.youtube.com/watch?v={vid}", out_dir, label="YouTube")
            except InterruptedError:
                raise
            except Exception as e:
                ytdlp_err = f"[yt-dlp] {e}"
                self._log(f"yt-dlp failed, falling back to InnerTube: {e}")
        else:
            ytdlp_err = "[yt-dlp] NOT installed in this APK (rebuild with yt-dlp in buildozer.spec)"

        self._progress(8, "Fetching YouTube video info")
        api_url = "https://www.youtube.com/youtubei/v1/player?prettyPrint=false"
        clients = [
            (
                {
                    "Content-Type": "application/json",
                    "X-YouTube-Client-Name": "101",
                    "X-YouTube-Client-Version": "0.1",
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15",
                },
                {
                    "context": {
                        "client": {
                            "clientName": "VISIONOS",
                            "clientVersion": "0.1",
                            "deviceMake": "Apple",
                            "deviceModel": "RealityDevice14,1",
                            "osName": "visionOS",
                            "osVersion": "1.3.21O771",
                            "hl": "en",
                            "gl": "US",
                        }
                    },
                    "videoId": vid,
                    "contentCheckOk": True,
                    "racyCheckOk": True,
                },
            ),
            (
                {
                    "Content-Type": "application/json",
                    "X-YouTube-Client-Name": "3",
                    "X-YouTube-Client-Version": "20.10.38",
                    "User-Agent": "com.google.android.youtube/20.10.38 (Linux; U; Android 11) gzip",
                },
                {
                    "context": {
                        "client": {
                            "clientName": "ANDROID",
                            "clientVersion": "20.10.38",
                            "androidSdkVersion": 30,
                            "osName": "Android",
                            "osVersion": "11",
                            "hl": "en",
                            "gl": "US",
                        }
                    },
                    "videoId": vid,
                    "contentCheckOk": True,
                    "racyCheckOk": True,
                },
            ),
            (
                {
                    "Content-Type": "application/json",
                    "X-YouTube-Client-Name": "56",
                    "X-YouTube-Client-Version": "2.20250312.04.00",
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                },
                {
                    "context": {
                        "client": {
                            "clientName": "WEB_EMBEDDED_PLAYER",
                            "clientVersion": "2.20250312.04.00",
                            "hl": "en",
                            "gl": "US",
                        },
                        "thirdParty": {
                            "embedUrl": "https://www.youtube.com/",
                        },
                    },
                    "videoId": vid,
                    "contentCheckOk": True,
                    "racyCheckOk": True,
                },
            ),
            (
                {
                    "Content-Type": "application/json",
                    "X-YouTube-Client-Name": "5",
                    "X-YouTube-Client-Version": "20.10.4",
                    "User-Agent": "com.google.ios.youtube/20.10.4 (iPhone16,2; U; CPU iOS 18_3_2 like Mac OS X)",
                },
                {
                    "context": {
                        "client": {
                            "clientName": "IOS",
                            "clientVersion": "20.10.4",
                            "deviceMake": "Apple",
                            "deviceModel": "iPhone16,2",
                            "osName": "iPhone",
                            "osVersion": "18.3.2.22D82",
                            "hl": "en",
                            "gl": "US",
                        }
                    },
                    "videoId": vid,
                    "contentCheckOk": True,
                    "racyCheckOk": True,
                },
            ),
            (
                {
                    "Content-Type": "application/json",
                    "X-YouTube-Client-Name": "28",
                    "X-YouTube-Client-Version": "1.60.19",
                    "User-Agent": "com.google.android.apps.youtube.vr.oculus/1.60.19 (Linux; U; Android 12L; eureka-user) gzip",
                },
                {
                    "context": {
                        "client": {
                            "clientName": "ANDROID_VR",
                            "clientVersion": "1.60.19",
                            "deviceMake": "Oculus",
                            "deviceModel": "Quest 3",
                            "androidSdkVersion": 32,
                            "osName": "Android",
                            "osVersion": "12L",
                            "hl": "en",
                            "gl": "US",
                        }
                    },
                    "videoId": vid,
                    "contentCheckOk": True,
                    "racyCheckOk": True,
                },
            ),
        ]
        ffmpeg_bin = find_ffmpeg()
        errors = []
        visitor_data = ""
        for hdrs, payload in clients:
            client_name = ((payload.get("context") or {}).get("client") or {}).get("clientName", "CLIENT")
            stage = "player"
            try:
                data = json.dumps(payload).encode("utf-8")
                req_hdrs = {
                    "Content-Type": "application/json",
                    "X-YouTube-Client-Name": hdrs.get("X-YouTube-Client-Name", ""),
                    "X-YouTube-Client-Version": hdrs.get("X-YouTube-Client-Version", ""),
                    "User-Agent": hdrs.get("User-Agent", ""),
                }
                if visitor_data:
                    req_hdrs["X-Goog-Visitor-Id"] = visitor_data
                req = urllib.request.Request(
                    api_url,
                    data=data,
                    headers=req_hdrs,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=25) as resp:
                    info = json.loads(resp.read().decode("utf-8", errors="replace"))
                vd = (info.get("responseContext") or {}).get("visitorData")
                if vd:
                    visitor_data = vd
                play_status = (info.get("playabilityStatus") or {}).get("status")
                if play_status != "OK":
                    reason = (info.get("playabilityStatus") or {}).get("reason") or play_status
                    errors.append(f"[{client_name}/player] {reason}")
                    continue
                sd = info.get("streamingData") or {}
                title = (info.get("videoDetails") or {}).get("title") or f"youtube_{vid}"
                safe_name = self._sanitize_dl_filename(title, fallback=f"youtube_{vid}")
                out_mp4 = os.path.join(out_dir, f"{safe_name}.mp4")
                dl_hdrs = {
                    "User-Agent": hdrs.get("User-Agent", ""),
                    "Accept": "*/*",
                    "Accept-Encoding": "identity",
                }
                if visitor_data:
                    dl_hdrs["X-Goog-Visitor-Id"] = visitor_data

                # 1. Try progressive MP4 (single combined video+audio stream)
                formats = sd.get("formats") or []
                mp4_fmts = [
                    f for f in formats
                    if f.get("url") and "video/mp4" in str(f.get("mimeType") or "").lower()
                ]
                if mp4_fmts:
                    stage = "stream"
                    mp4_fmts.sort(key=lambda x: (0 if int(x.get("height") or 0) <= 720 else 1, -int(x.get("height") or 0)))
                    stream_url = mp4_fmts[0]["url"]
                    try:
                        self._download_stream_to_file(
                            stream_url, out_mp4, headers=dl_hdrs, prog_start=12, prog_end=98, label="YouTube MP4"
                        )
                        self._progress(100, "YouTube download complete")
                        return out_mp4, title
                    except InterruptedError:
                        raise
                    except Exception as e_prog:
                        errors.append(f"[{client_name}/prog] {e_prog}")

                # 2. Fallback: adaptiveFormats (separate MP4 video + M4A audio) muxed via bundled FFmpeg
                adaptive = sd.get("adaptiveFormats") or []
                if ffmpeg_bin and adaptive:
                    v_fmts = [
                        f for f in adaptive
                        if f.get("url") and "video/mp4" in str(f.get("mimeType") or "").lower()
                    ]
                    a_fmts = [
                        f for f in adaptive
                        if f.get("url") and "audio/mp4" in str(f.get("mimeType") or "").lower()
                    ]
                    if v_fmts and a_fmts:
                        v_fmts.sort(
                            key=lambda x: (
                                0 if "avc1" in str(x.get("mimeType") or "").lower() else 1,
                                0 if int(x.get("height") or 0) <= 720 else 1,
                                -int(x.get("height") or 0),
                                -int(x.get("bitrate") or x.get("averageBitrate") or 0),
                            )
                        )
                        a_fmts.sort(
                            key=lambda x: int(x.get("bitrate") or x.get("averageBitrate") or 0),
                            reverse=True,
                        )
                        v_url = v_fmts[0]["url"]
                        a_url = a_fmts[0]["url"]
                        uid = uuid.uuid4().hex[:6]
                        tmp_v = os.path.join(out_dir, f".yt_v_{uid}.mp4")
                        tmp_a = os.path.join(out_dir, f".yt_a_{uid}.m4a")
                        stage = "stream"
                        try:
                            self._download_stream_to_file(
                                v_url, tmp_v, headers=dl_hdrs, prog_start=12, prog_end=68, label="YouTube Video"
                            )
                            self._download_stream_to_file(
                                a_url, tmp_a, headers=dl_hdrs, prog_start=68, prog_end=90, label="YouTube Audio"
                            )
                            self._progress(92, "Muxing YouTube MP4")
                            res = subprocess.run(
                                [ffmpeg_bin, "-y", "-i", tmp_v, "-i", tmp_a, "-c", "copy", "-movflags", "+faststart", out_mp4],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env(),
                            )
                            if res.returncode == 0 and os.path.isfile(out_mp4) and os.path.getsize(out_mp4) > 1024:
                                self._progress(100, "YouTube download complete")
                                return out_mp4, title
                            errors.append(f"[{client_name}/mux] {res.stderr.decode('utf-8', errors='replace')[-160:]}")
                        except InterruptedError:
                            raise
                        except Exception as e_ad:
                            errors.append(f"[{client_name}/adaptive] {e_ad}")
                        finally:
                            for tp in (tmp_v, tmp_a):
                                if os.path.exists(tp):
                                    try:
                                        os.remove(tp)
                                    except OSError:
                                        pass

                # 3. Fallback: HLS manifest via bundled FFmpeg
                hls_url = sd.get("hlsManifestUrl")
                if ffmpeg_bin and hls_url:
                    stage = "hls"
                    self._progress(20, f"Downloading YouTube HLS ({client_name})")
                    cmd_hls = [
                        ffmpeg_bin, "-y",
                        "-user_agent", dl_hdrs.get("User-Agent", ""),
                        "-i", hls_url,
                        "-c", "copy", "-bsf:a", "aac_adtstoasc",
                        "-movflags", "+faststart",
                        out_mp4,
                    ]
                    res_hls = subprocess.run(cmd_hls, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
                    if res_hls.returncode == 0 and os.path.isfile(out_mp4) and os.path.getsize(out_mp4) > 1024:
                        self._progress(100, "YouTube download complete")
                        return out_mp4, title
                    errors.append(f"[{client_name}/hls] FFmpeg failed")

                if not mp4_fmts and not (ffmpeg_bin and adaptive) and not (ffmpeg_bin and hls_url):
                    has_cipher = any(f.get("signatureCipher") or f.get("cipher") for f in (formats + adaptive))
                    if has_cipher:
                        errors.append(f"[{client_name}] encrypted URLs (signatureCipher)")
                    else:
                        errors.append(f"[{client_name}] no usable MP4 stream")
            except InterruptedError:
                raise
            except Exception as e:
                errors.append(f"[{client_name}/{stage}] {e}")

        shown = ([ytdlp_err] if ytdlp_err else []) + errors[-4:]
        detail = "\n".join(shown) if shown else "No working YouTube client found."
        raise RuntimeError(f"YouTube download failed (PO Token / 403):\n{detail}")

    def download_video_url(self, url, out_dir):
        """Download a video MP4 from YouTube or Bilibili without external pip libraries."""
        self._check_cancel()
        clean_url = (url or "").strip()
        if not clean_url:
            raise ValueError("Please paste a YouTube or Bilibili video URL.")
        os.makedirs(out_dir, exist_ok=True)
        low = clean_url.lower()
        if "bilibili.com" in low or "b23.tv" in low or re.match(r"^BV[0-9A-Za-z]{10}$", clean_url):
            return self._download_bilibili(clean_url, out_dir)
        if "youtube.com" in low or "youtu.be" in low or re.match(r"^[A-Za-z0-9_-]{11}$", clean_url):
            return self._download_youtube(clean_url, out_dir)
        raise ValueError("Unsupported URL. Paste a YouTube or Bilibili video link.")
