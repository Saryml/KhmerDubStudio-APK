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
]

WHISPER_MODEL_URLS = {
    "tiny": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
    "base": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
}

WHISPER_LANGS = ["auto", "zh", "en", "ja", "ko", "th", "km"]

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

GEMINI_AUTO_ENGINE = "Google Gemini Auto (ស្វ័យប្រវត្តិ)"
GEMINI_38_FLASH_ENGINE = "Google Gemini 3.8 Flash"
GEMINI_36_FLASH_ENGINE = "Google Gemini 3.6 Flash"
GEMINI_35_LITE_ENGINE = "Google Gemini 3.5 Flash Lite"
GEMINI_31_LITE_ENGINE = "Google Gemini 3.1 Flash Lite"
GEMINI_3_FLASH_ENGINE = "Google Gemini 3 Flash Preview"
GEMINI_25_LITE_ENGINE = "Google Gemini 2.5 Flash Lite"
GEMINI_FLASH_LATEST_ENGINE = "Google Gemini Flash Latest"
GOOGLE_FREE_ENGINE = "Google Translate (Free - No Key)"

TRANSLATION_ENGINES = [
    GEMINI_AUTO_ENGINE,
    GEMINI_38_FLASH_ENGINE,
    GEMINI_36_FLASH_ENGINE,
    GEMINI_35_LITE_ENGINE,
    GEMINI_31_LITE_ENGINE,
    GEMINI_3_FLASH_ENGINE,
    GEMINI_25_LITE_ENGINE,
    GEMINI_FLASH_LATEST_ENGINE,
    GOOGLE_FREE_ENGINE,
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


SMART_RATE_MODE_MAP = {
    "Off (0% • ល្បឿនដើម)": {"enabled": False, "max_tts_pct": 0, "base_offset": 0, "max_atempo": 1.0},
    "Slow (-10% • យឺតច្បាស់)": {"enabled": True, "max_tts_pct": 8, "base_offset": -10, "max_atempo": 1.08},
    "Gentle (+10% • ស្រទន់)": {"enabled": True, "max_tts_pct": 10, "base_offset": 0, "max_atempo": 1.12},
    "Normal (+18% • ណែនាំ)": {"enabled": True, "max_tts_pct": 18, "base_offset": 0, "max_atempo": 1.22},
    "Medium (+22% • មធ្យម)": {"enabled": True, "max_tts_pct": 22, "base_offset": 4, "max_atempo": 1.27},
    "Quick (+26% • រហ័ស)": {"enabled": True, "max_tts_pct": 26, "base_offset": 6, "max_atempo": 1.32},
    "Fast (+32% • លឿនបំផុត)": {"enabled": True, "max_tts_pct": 32, "base_offset": 8, "max_atempo": 1.38},
}
SMART_RATE_OPTIONS = list(SMART_RATE_MODE_MAP.keys())
DEFAULT_SMART_RATE_MODE = "Normal (+18% • ណែនាំ)"


def _estimate_khmer_speech_seconds(text):
    stripped = re.sub(r"\s+", "", text or "")
    if not stripped:
        return 0.45
    kh_chars = len(re.findall(r"[\u1780-\u17FF]", stripped))
    other_chars = max(0, len(stripped) - kh_chars)
    punct = len(re.findall(r"[។៕,.!?;:៖]", stripped))
    units = max(1.0, (kh_chars * 0.78) + (other_chars * 0.85) + (punct * 1.4))
    return max(0.45, 0.25 + (units * 0.160))


def _compute_smart_tts_rate(text, slot_duration, smart_rate_mode=DEFAULT_SMART_RATE_MODE, is_female=False):
    """Compute per-line voice (rate_str, pitch_str, max_atempo) so each line gets natural Slow/Normal/Fast pacing."""
    import math
    cfg = SMART_RATE_MODE_MAP.get(smart_rate_mode or DEFAULT_SMART_RATE_MODE, SMART_RATE_MODE_MAP[DEFAULT_SMART_RATE_MODE])
    txt = (text or "").strip()

    # Base emotion/character pacing so lines are NOT all one uniform speed
    rate_pct = int(cfg.get("base_offset", 0))
    pitch_hz = 0
    if any(w in txt for w in ("យំ", "សោកសៅ", "ឈឺចាប់", "អាណិត", "ស្លាប់", "បាត់បង់", "ទឹកភ្នែក", "ខូចចិត្ត")):
        rate_pct -= 8
        pitch_hz -= 3
    elif any(w in txt for w in ("ខឹង", "ឆ្កួត", "ស្អប់", "ឈប់ភ្លាម", "សម្លាប់", "ជួយផង", "គ្រោះថ្នាក់")) or txt.count("!") >= 2:
        rate_pct += 8
        pitch_hz += 3
    elif any(w in txt for w in ("សប្បាយ", "អស្ចារ្យ", "ជោគជ័យ", "រីករាយ", "អបអរ")):
        rate_pct += 5
        pitch_hz += 2
    elif "?" in txt or "មែនទេ" in txt or "យ៉ាងម៉េច" in txt:
        rate_pct += 2
        pitch_hz += 2

    # Subtle speaker character difference (male slightly calmer, female slightly brighter)
    if is_female:
        rate_pct += 2
        pitch_hz += 1
    else:
        rate_pct -= 1

    # Slot-fit adjustment ONLY when Smart Rate is enabled (never speed up short lines unnecessarily)
    if cfg["enabled"]:
        est = _estimate_khmer_speech_seconds(txt)
        slot = max(0.32, float(slot_duration or 1.0))
        target = max(0.32, slot * 0.88)
        if est > target:
            needed = min(int(cfg["max_tts_pct"]), int(math.ceil((est / target - 1.0) * 100.0)))
            rate_pct = max(rate_pct, needed)
        elif est < (slot * 0.45) and slot >= 2.2:
            # Plenty of time in slot -> relax pacing
            rate_pct = min(rate_pct, -4)
        max_cap = int(cfg["max_tts_pct"])
    else:
        max_cap = 10

    rate_pct = max(-18, min(max_cap, int(round(rate_pct))))
    pitch_hz = max(-12, min(12, int(round(pitch_hz))))
    return f"{rate_pct:+d}%", f"{pitch_hz:+d}Hz", float(cfg["max_atempo"])

VOICE_MODES = [
    "Auto [M]/[F] (Piseth & Sreymom)",
    "Piseth Only (Male)",
    "Sreymom Only (Female)",
    "Bora (Young Male)",
    "Dara (Old Male)",
    "Bopha (Young Female)",
]

# Character voices from the desktop studio: Edge pitch/rate changes + FFmpeg tone filters
PERSONA_PROSODY = {  # name: (pitch Hz, rate %)
    "bora": (8, 5), "dara": (-10, -4), "bopha": (10, 3),
    "young_female": (16, 4), "old_female": (-12, -6),
}
PERSONA_FILTERS = {
    "bora": "asetrate=24000*1.045,aresample=24000,atempo=0.9569,equalizer=f=2400:t=q:w=1.2:g=3",
    "dara": "asetrate=24000*0.955,aresample=24000,atempo=1.0471,equalizer=f=180:t=q:w=1.0:g=4",
    "bopha": "asetrate=24000*1.055,aresample=24000,atempo=0.9479,equalizer=f=3200:t=q:w=1.2:g=3",
}
TAG_PERSONA = {"[BORA]": "bora", "[YM]": "bora", "[DARA]": "dara", "[OM]": "dara",
               "[BOPHA]": "bopha", "[YF]": "young_female", "[OF]": "old_female"}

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
    return entries


def normalize_khmer_terms(text):
    if not text or not re.search(r"[\u1780-\u17FF]", text):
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
    return text.strip()


def sanitize_tts_text(raw_text):
    _, clean_text = strip_speaker_tag(ZERO_WIDTH_RE.sub("", raw_text or ""))
    if not clean_text or SKIP_MARKER_RE.match(clean_text):
        return ""
    clean_text = SKIP_INLINE_RE.sub(" ", clean_text)
    clean_text = normalize_khmer_terms(clean_text)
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
    return "base" if low.startswith("base") else "tiny"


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
        return "\n".join(out)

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
    def __init__(self, log_cb=None, status_cb=None):
        self.log_cb = log_cb or (lambda msg: None)
        self.status_cb = status_cb or (lambda msg: None)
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
                except (TimeoutError, urllib.error.URLError, OSError) as net_err:
                    last_err = f"Network/Timeout ({cur_model}): {type(net_err).__name__}: {net_err}"
                    self._log(f"{last_err}; retrying...")
                    if attempt == 0:
                        self._status(f"Network timeout — retrying {cur_model}...")
                        time.sleep(3.0)
                        continue
                    break

        raise RuntimeError(last_err or "All Gemini models failed (404/429/timeout). Check internet or API key.")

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
            self._status("Extracting 16 kHz audio (FFmpeg)...")
            self._log(f"Extracting 16 kHz mono WAV for offline Whisper using {ffmpeg_bin}...")
            cmd_ff = [
                ffmpeg_bin, "-y", "-i", video_path,
                "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le",
                wav_path,
            ]
            proc_ff = subprocess.run(cmd_ff, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
            if proc_ff.returncode != 0 or not os.path.exists(wav_path) or os.path.getsize(wav_path) < 1000:
                err_ff = proc_ff.stderr.decode("utf-8", errors="replace").strip()[-240:]
                raise RuntimeError(f"FFmpeg WAV extraction failed: {err_ff}")

            lang = (language or "auto").strip() or "auto"
            threads = str(max(1, min(4, os.cpu_count() or 2)))
            self._status(f"Transcribing offline ({_whisper_model_key(model_option)}, lang={lang})...")
            self._log(f"Running whisper.cpp: {whisper_bin} -l {lang} -t {threads}")
            cmd_w = [
                whisper_bin,
                "-m", model_path,
                "-f", wav_path,
                "-l", lang,
                "-t", threads,
                "-osrt",
                "-of", out_prefix,
            ]
            proc_w = subprocess.run(cmd_w, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
            raw_srt = ""
            if os.path.exists(out_srt) and os.path.getsize(out_srt) > 0:
                with open(out_srt, "r", encoding="utf-8", errors="replace") as f:
                    raw_srt = f.read()
            stdout_txt = proc_w.stdout.decode("utf-8", errors="replace")
            stderr_txt = proc_w.stderr.decode("utf-8", errors="replace")

            parsed = _parse_srt_or_whisper_stdout(raw_srt or stdout_txt)
            if not parsed:
                if proc_w.returncode != 0:
                    raise RuntimeError(f"Offline Whisper failed (rc={proc_w.returncode}): {stderr_txt.strip()[-260:]}")
                raise RuntimeError("Offline Whisper finished but detected no speech in the video.")

            line_count = len([ln for ln in parsed.splitlines() if ln.strip()])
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
            self._status("Extracting audio (FFmpeg)...")
            self._log(f"Extracting compact mono AAC audio using {ffmpeg_bin}...")
            cmd = [
                ffmpeg_bin, "-y", "-i", video_path,
                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "48k",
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
                    "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le",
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
            output = "\n".join(cleaned_lines).strip() or result.strip()
            if not output:
                raise RuntimeError("Gemini returned an empty transcription.")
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
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        tr = (data.get("responseData") or {}).get("translatedText")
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
            for attempt in range(2):
                self._check_cancel()
                try:
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if isinstance(parsed, list) and parsed and isinstance(parsed[0], list):
                        return "".join(p[0] for p in parsed[0] if isinstance(p, list) and p and isinstance(p[0], str)).strip()
                    return text
                except urllib.error.HTTPError as e:
                    last_err = e
                    if e.code in (429, 503):
                        if attempt == 0:
                            self._log(f"Google Translate ({client}) HTTP {e.code}; retrying in 2s...")
                            time.sleep(2.0)
                            continue
                        break
                    raise
                except (TimeoutError, urllib.error.URLError, OSError) as net_err:
                    last_err = net_err
                    if attempt == 0:
                        self._log(f"Google Translate ({client}) timeout/network error; retrying in 2s...")
                        time.sleep(2.0)
                        continue
                    break

        self._log("Google Translate rate-limited/timeout; trying MyMemory fallback...")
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
                self._status(f"Google Translate: {start_i + 1}-{end_i}/{total}...")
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
                if end_i < total:
                    time.sleep(0.6)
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
            self._status(f"Translating via {resolved_model} ({start_i + 1}-{end_i}/{total})...")
            self._log(f"Gemini translating batch {start_i + 1}-{end_i}/{total} ({resolved_model}, {style_name})...")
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
        if voice_mode.startswith(("Bora", "Dara")):
            return MALE_VOICE_ID, clean
        if voice_mode.startswith("Bopha"):
            return FEMALE_VOICE_ID, clean
        if tag in ("[F]", "[YF]", "[OF]", "[BOPHA]"):
            return FEMALE_VOICE_ID, clean
        return MALE_VOICE_ID, clean

    def _apply_persona_filter(self, mp3_path, persona):
        ffmpeg, af = find_ffmpeg(), PERSONA_FILTERS.get(persona)
        if not ffmpeg or not af:
            return
        tmp = mp3_path + ".timbre.mp3"
        try:
            res = subprocess.run(
                [ffmpeg, "-y", "-i", mp3_path, "-af", af, "-ar", "24000", "-ac", "1", tmp],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, env=_bundled_env())
            if res.returncode == 0 and os.path.getsize(tmp) > 200:
                os.replace(tmp, mp3_path)
            else:
                self._log(f"Voice filter '{persona}' not applied.")
        except (OSError, subprocess.SubprocessError) as e:
            self._log(f"Voice filter '{persona}' not applied: {e}")

    def _synth_google_tts(self, text, out_mp3):
        """Backup Khmer voice (single voice) over plain HTTPS, used when Edge-TTS fails."""
        chunks, cur = [], ""
        for word in text.split():
            while len(word) > 180:  # Khmer often has no spaces
                cut = 180
                # never cut just before a vowel sign or after a subscript marker
                while cut > 1 and ("\u17b4" <= word[cut] <= "\u17d3" or word[cut - 1] == "\u17d2"):
                    cut -= 1
                if cur:
                    chunks.append(cur)
                    cur = ""
                chunks.append(word[:cut])
                word = word[cut:]
            if cur and len(cur) + len(word) + 1 > 180:
                chunks.append(cur)
                cur = word
            else:
                cur = f"{cur} {word}".strip()
        if cur:
            chunks.append(cur)

        audio = b""
        for chunk in chunks:
            self._check_cancel()
            url = "https://translate.google.com/translate_tts?" + urllib.parse.urlencode(
                {"ie": "UTF-8", "client": "tw-ob", "tl": "km", "q": chunk})
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                audio += resp.read()
        if len(audio) <= 200:
            raise RuntimeError("Empty audio from Google TTS")
        with open(out_mp3, "wb") as f:
            f.write(audio)

    async def _synth_edge_tts_fallback(self, text, voice, out_mp3, rate="+0%", pitch="+0Hz", timeout=45.0):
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
            (khmer_only, fallback_voice, "+0%", "+0Hz"),
        ]
        last_err = None
        if getattr(self, "_edge_down", False):
            attempts_plan = []
        for plan_idx, (act_txt, act_voice, act_rate, act_pitch) in enumerate(attempts_plan):
            self._check_cancel()
            if not re.search(r"[\u1780-\u17FFA-Za-z0-9]", act_txt or ""):
                continue
            # A timeout is a network problem, not a voice problem: keep the chosen voice
            if isinstance(last_err, (asyncio.TimeoutError, OSError)):
                act_voice = voice
            try:
                kwargs = {"rate": act_rate, "pitch": act_pitch}
                if plan_idx > 0:
                    # Second try over IPv4 only (some mobile networks have broken IPv6)
                    try:
                        import aiohttp
                        comm = edge_tts.Communicate(
                            act_txt, act_voice,
                            connector=aiohttp.TCPConnector(family=socket.AF_INET), **kwargs)
                    except (ImportError, TypeError):
                        comm = edge_tts.Communicate(act_txt, act_voice, **kwargs)
                else:
                    comm = edge_tts.Communicate(act_txt, act_voice, **kwargs)
                await asyncio.wait_for(comm.save(out_mp3), timeout=timeout)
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
                    await asyncio.sleep(0.5)

        detail = f"{type(last_err).__name__}: {last_err}" if last_err else "skipped"
        if last_err and not getattr(self, "_edge_down", False):
            self._edge_down = True
            self._log(f"Edge-TTS failed ({detail}); using Google Khmer voice for the rest of this render.")
        try:
            self._synth_google_tts(clean_text, out_mp3)
        except InterruptedError:
            raise
        except Exception as e:
            self._edge_down = False  # let the next retry try Edge-TTS again
            raise RuntimeError(f"Edge-TTS failed: {detail}; Google TTS failed: {type(e).__name__}: {e}")

    def _get_media_duration(self, path):
        ffprobe = find_ffprobe()
        if ffprobe:
            try:
                res = subprocess.run(
                    [ffprobe, "-v", "error", "-show_entries", "format=duration",
                     "-of", "default=noprint_wrappers=1:nokey=1", path],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15, env=_bundled_env(),
                )
                return max(0.0, float((res.stdout or "0").strip()))
            except Exception:
                pass
        # No ffprobe on this device: read the "Duration:" line that ffmpeg prints
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            return 0.0
        try:
            res = subprocess.run(
                [ffmpeg, "-hide_banner", "-i", path],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15, env=_bundled_env(),
            )
            found = re.search(rb"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", res.stderr)
            if not found:
                return 0.0
            hours, minutes, seconds = found.groups()
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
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

    def render_dub(
        self,
        video_path,
        khmer_text,
        out_dir,
        voice_mode=VOICE_MODES[0],
        orig_volume=0.0,
        ai_volume=1.2,
        burn_subtitles=False,
        smart_rate_mode=DEFAULT_SMART_RATE_MODE,
        temp_dir=None,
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
        temp_root = temp_dir or os.path.join(out_dir, ".temp")
        os.makedirs(temp_root, exist_ok=True)
        work_dir = os.path.join(temp_root, f"render_{uuid.uuid4().hex[:8]}")
        os.makedirs(work_dir, exist_ok=True)

        srt_path = os.path.join(out_dir, f"{base}_khmer.srt")
        self.save_srt(khmer_text, srt_path)
        self._log(f"Saved Khmer subtitles: {srt_path}")

        # Synthesize all Edge-TTS clips with 4-step fallback + retry pass
        self._edge_down = False
        clips_map = {}
        total = len(entries)
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            pending = []
            personas = {}
            for idx, (s_sec, e_sec, body) in enumerate(entries, start=1):
                self._check_cancel()
                voice, clean_txt = self._pick_voice(body, voice_mode, idx - 1)
                clean_txt = sanitize_tts_text(clean_txt)
                if not clean_txt:
                    continue
                mp3_p = os.path.join(work_dir, f"clip_{idx:04d}.mp3")
                is_f = (voice == FEMALE_VOICE_ID)
                tts_rate, tts_pitch, _ = _compute_smart_tts_rate(clean_txt, max(0.30, e_sec - s_sec), smart_rate_mode, is_female=is_f)

                tag = (strip_speaker_tag(body)[0] or "").upper()
                persona = TAG_PERSONA.get(tag)
                for name in ("Bora", "Dara", "Bopha"):
                    if voice_mode.startswith(name):
                        persona = name.lower()
                if "Only" in voice_mode:
                    persona = None
                if persona:
                    hz, pct = PERSONA_PROSODY[persona]
                    tts_rate = f"{int(tts_rate.rstrip('%')) + pct:+d}%"
                    tts_pitch = f"{int(tts_pitch[:-2]) + hz:+d}Hz"
                    personas[idx] = persona

                pending.append((idx, s_sec, e_sec, voice, clean_txt, mp3_p, tts_rate, tts_pitch))

            # Round 1 tries every line once. Failed lines are skipped, then
            # retried in later rounds until all succeed; Stop cancels.
            total_lines = len(pending)
            round_no = 0
            stalled_rounds = 0
            last_tts_error = ""
            while pending:
                round_no += 1
                failed = []
                for item in pending:
                    idx, s_sec, e_sec, voice, clean_txt, mp3_p, tts_rate, tts_pitch = item
                    self._check_cancel()
                    self._status(f"Khmer TTS line #{idx}, round {round_no} ({len(clips_map)}/{total_lines} done)...")
                    try:
                        loop.run_until_complete(self._synth_edge_tts_fallback(clean_txt, voice, mp3_p, rate=tts_rate, pitch=tts_pitch, timeout=min(90.0, 30.0 + 15.0 * round_no)))
                        if os.path.exists(mp3_p) and os.path.getsize(mp3_p) > 200:
                            self._apply_persona_filter(mp3_p, personas.get(idx))
                            clips_map[idx] = (mp3_p, s_sec, e_sec)
                            continue
                        err = RuntimeError("Empty audio file")
                    except InterruptedError:
                        raise
                    except Exception as e:
                        err = e
                    last_tts_error = str(err)
                    self._log(f"TTS line #{idx} skipped for now: {err}")
                    failed.append(item)
                    # Nothing has worked yet: stop early instead of waiting on every line
                    if not clips_map and len(failed) >= 3:
                        raise RuntimeError(
                            f"Cannot reach Edge-TTS ({last_tts_error}). "
                            "Try another network or a VPN, and check the phone's date/time.")
                stalled_rounds = stalled_rounds + 1 if len(failed) == len(pending) else 0
                if stalled_rounds >= 4:
                    raise RuntimeError(f"{len(failed)} TTS line(s) still failing: {last_tts_error}")
                pending = failed
                if pending:
                    delay = min(30, 2 * round_no)
                    self._log(f"Retrying {len(pending)} skipped line(s) in {delay}s (press Stop to cancel).")
                    self.cancel_flag.wait(delay)
        finally:
            loop.close()

        clips = [clips_map[k] for k in sorted(clips_map.keys())]
        if not clips:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise RuntimeError("No speakable Khmer text found in the transcript.")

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
            self._status("Mixing Khmer voice track...")
            vid_dur = self._get_media_duration(video_path) if has_video else 0.0
            max_end = max(e for _, _, e in clips)
            total_dur = max(vid_dur, max_end + 1.0, 1.0)
            self._log(f"Video length: {vid_dur:.1f}s, last Khmer line ends at {max_end:.1f}s")

            sr = 24000
            total_samples = int(round(total_dur * sr))
            voice_wav = os.path.join(work_dir, "voice_track.wav")
            buf = bytearray(total_samples * 2)

            sr_cfg = SMART_RATE_MODE_MAP.get(smart_rate_mode or DEFAULT_SMART_RATE_MODE, SMART_RATE_MODE_MAP[DEFAULT_SMART_RATE_MODE])
            sr_max_atempo = float(sr_cfg["max_atempo"])
            for c_i, (clip_p, s_sec, e_sec) in enumerate(clips):
                self._check_cancel()
                af_parts = []
                if sr_cfg["enabled"] and sr_max_atempo > 1.01:
                    next_s = clips[c_i + 1][1] if c_i + 1 < len(clips) else total_dur
                    gap_dur = max(0.25, (next_s - s_sec) - 0.04)
                    clip_dur = self._get_media_duration(clip_p)
                    if clip_dur > gap_dur:
                        ratio = min(sr_max_atempo, clip_dur / gap_dur)
                        if ratio > 1.02:
                            af_parts.append(f"atempo={ratio:.3f}")
                af_parts.append(f"volume={ai_volume:.2f}")
                proc = subprocess.run(
                    [
                        ffmpeg_bin, "-v", "error", "-i", clip_p,
                        "-af", ",".join(af_parts),
                        "-f", "s16le", "-acodec", "pcm_s16le",
                        "-ar", str(sr), "-ac", "1", "pipe:1",
                    ],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env(),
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

            if orig_volume > 0.01 and has_video:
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
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env(),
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
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env(),
                )
                if res_a.returncode != 0 or not os.path.exists(out_m4a) or os.path.getsize(out_m4a) == 0:
                    raise RuntimeError(f"FFmpeg audio encode failed: {res_a.stderr.decode('utf-8', errors='replace')[-250:]}")

            if not has_video:
                self._log(f"No video selected; saved audio (.m4a): {out_m4a}")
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
                    "-c:a", "copy", "-movflags", "+faststart",
                    out_mp4,
                ]
            else:
                cmd_v = [
                    ffmpeg_bin, "-y", "-i", video_path, "-i", out_m4a,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "copy",
                    "-movflags", "+faststart",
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
                            "-movflags", "+faststart",
                            out_mp4,
                        ],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env(),
                    )
                if res.returncode != 0:
                    raise RuntimeError(f"FFmpeg merge failed: {res.stderr.decode('utf-8', errors='replace')[-250:]}")

            self._log(f"Rendered video saved: {out_mp4}")
            return {"srt": srt_path, "audio": out_m4a, "video": out_mp4}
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

            self._status(f"Merging {len(valid)} videos (fast copy)...")
            self._log(f"Merging {len(valid)} rendered videos -> {out_mp4_path}")
            cmd_copy = [
                ffmpeg_bin, "-y", "-f", "concat", "-safe", "0",
                "-i", list_txt, "-c", "copy", "-movflags", "+faststart",
                out_mp4_path,
            ]
            res = subprocess.run(cmd_copy, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
            if res.returncode == 0 and os.path.isfile(out_mp4_path) and os.path.getsize(out_mp4_path) > 0:
                self._log(f"Merged video saved (fast copy): {out_mp4_path}")
                return out_mp4_path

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
            self._log(f"Merged video saved (re-encoded): {out_mp4_path}")
            return out_mp4_path
        finally:
            if os.path.exists(list_txt):
                try:
                    os.remove(list_txt)
                except OSError:
                    pass

    def split_video_if_long(self, video_path, temp_dir, chunk_seconds=300):
        """If video is longer than chunk_seconds (+15s tolerance), split into 5-min chunks using fast stream copy."""
        self._check_cancel()
        if not video_path or not os.path.isfile(video_path):
            return [video_path]
        dur = self._get_media_duration(video_path)
        if dur <= chunk_seconds + 15:
            return [video_path]

        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            self._log("FFmpeg not found; cannot auto-split long video.")
            return [video_path]

        stem = os.path.splitext(os.path.basename(video_path))[0]
        split_dir = os.path.join(temp_dir, f"split_{uuid.uuid4().hex[:6]}")
        os.makedirs(split_dir, exist_ok=True)
        pattern = os.path.join(split_dir, f"{stem}_p%03d.mp4")

        self._status(f"Video is {dur / 60:.1f} min — splitting into 5-min parts...")
        self._log(f"Splitting {os.path.basename(video_path)} ({dur:.1f}s) into {chunk_seconds}s chunks...")
        cmd = [
            ffmpeg_bin, "-y", "-i", video_path,
            "-c", "copy", "-map", "0:v:0", "-map", "0:a?",
            "-segment_time", str(int(chunk_seconds)),
            "-f", "segment", "-reset_timestamps", "1",
            pattern,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
        parts = sorted(
            os.path.join(split_dir, fn)
            for fn in os.listdir(split_dir)
            if fn.endswith(".mp4") and os.path.getsize(os.path.join(split_dir, fn)) > 1024
        )
        if res.returncode == 0 and len(parts) >= 2:
            self._log(f"Split complete: {len(parts)} parts (~{chunk_seconds // 60} min each).")
            return parts

        # Fallback: per-chunk -ss / -t stream copy
        self._log("Segment split failed; trying fallback per-chunk copy...")
        parts = []
        start_s = 0.0
        idx = 0
        while start_s < dur - 1.0:
            self._check_cancel()
            out_p = os.path.join(split_dir, f"{stem}_p{idx:03d}.mp4")
            cmd_p = [
                ffmpeg_bin, "-y", "-ss", f"{start_s:.2f}", "-i", video_path,
                "-t", str(int(chunk_seconds)), "-c", "copy",
                "-avoid_negative_ts", "make_zero", out_p,
            ]
            rp = subprocess.run(cmd_p, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_bundled_env())
            if rp.returncode == 0 and os.path.isfile(out_p) and os.path.getsize(out_p) > 1024:
                parts.append(out_p)
            start_s += chunk_seconds
            idx += 1
        if len(parts) >= 2:
            self._log(f"Fallback split complete: {len(parts)} parts.")
            return parts
        return [video_path]
