"""
KhmerDub Studio Mobile (Kivy Android APK)
Core Workflow:
  1. Select Video
  2. Transcribe (Google Gemini API)
  3. Translate with Google (Gemini AI or Free Google Translate)
  4. Render (Edge-TTS Piseth/Sreymom + FFmpeg Merge + SRT)
"""

import json
import os
import threading
import traceback

import certifi

# Android has no CA bundle that Python can find, so HTTPS needs certifi's
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from kivy.app import App
from kivy.clock import Clock
from kivy.core.text import LabelBase
from kivy.core.window import Window
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.checkbox import CheckBox
from kivy.uix.filechooser import FileChooserListView
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.scrollview import ScrollView
from kivy.uix.spinner import Spinner
from kivy.uix.textinput import TextInput
from kivy.utils import get_color_from_hex, platform

from dub_engine import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_MODELS,
    KhmerDubEngine,
    TRANSCRIBE_ENGINES,
    TRANSLATION_ENGINES,
    TRANSLATION_STYLES,
    DEFAULT_SMART_RATE_MODE,
    SMART_RATE_OPTIONS,
    VOICE_MODES,
    WHISPER_LANGS,
    WHISPER_MODEL_OPTIONS,
)

# Replace Kivy's default font, which has no Khmer characters
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
LabelBase.register(
    name="Roboto",
    fn_regular=os.path.join(_APP_DIR, "NotoSansKhmer-Regular.ttf"),
    fn_bold=os.path.join(_APP_DIR, "NotoSansKhmer-Bold.ttf"),
)

Window.clearcolor = get_color_from_hex("#090d16")



_wake_lock_ref = None


def _set_keep_alive(enabled, log_cb=None):
    """Keep screen on & CPU awake on Android while Auto Run / Render is active."""
    global _wake_lock_ref
    if platform != "android":
        return
    try:
        from android.runnable import run_on_ui_thread
        from jnius import autoclass

        PythonActivity = autoclass("org.kivy.android.PythonActivity")
        LayoutParams = autoclass("android.view.WindowManager$LayoutParams")
        Context = autoclass("android.content.Context")
        PowerManager = autoclass("android.os.PowerManager")
        activity = PythonActivity.mActivity

        @run_on_ui_thread
        def _toggle_screen():
            try:
                win = activity.getWindow()
                if enabled:
                    win.addFlags(LayoutParams.FLAG_KEEP_SCREEN_ON)
                else:
                    win.clearFlags(LayoutParams.FLAG_KEEP_SCREEN_ON)
            except Exception:
                pass

        _toggle_screen()

        if enabled:
            if _wake_lock_ref is None:
                pm = activity.getSystemService(Context.POWER_SERVICE)
                _wake_lock_ref = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "KhmerDubStudio::KeepAlive")
                _wake_lock_ref.setReferenceCounted(False)
            if not _wake_lock_ref.isHeld():
                _wake_lock_ref.acquire(6 * 60 * 60 * 1000)  # up to 6 hours safety cap
        else:
            if _wake_lock_ref is not None and _wake_lock_ref.isHeld():
                _wake_lock_ref.release()
    except Exception as e:
        if log_cb:
            log_cb(f"Keep-alive note: {e}")


def _request_android_permissions():
    if platform == "android":
        try:
            from android.permissions import Permission, request_permissions
            request_permissions([
                Permission.INTERNET,
                Permission.READ_EXTERNAL_STORAGE,
                Permission.WRITE_EXTERNAL_STORAGE,
                "android.permission.READ_MEDIA_VIDEO",
                "android.permission.READ_MEDIA_AUDIO",
            ])
        except Exception:
            pass


def _app_writable_output_dir(fallback_dir=None):
    """Return app-owned external dir (always writable on Android 11+ Scoped Storage without overwrite errors)."""
    candidates = []
    if platform == "android":
        try:
            from jnius import autoclass
            PythonActivity = autoclass("org.kivy.android.PythonActivity")
            ext_dir = PythonActivity.mActivity.getExternalFilesDir(None)
            if ext_dir is not None:
                candidates.append(os.path.join(str(ext_dir.getAbsolutePath()), "outputs"))
        except Exception:
            pass
    if fallback_dir:
        candidates.append(os.path.join(fallback_dir, "outputs"))
    candidates.append(os.path.join(os.path.expanduser("~"), "KhmerDubStudio_Outputs"))
    for out in candidates:
        try:
            os.makedirs(out, exist_ok=True)
            return out
        except Exception:
            continue
    return fallback_dir or "."


def _app_temp_cache_dir(fallback_dir=None):
    """Return Download/KhmerDubStudio/.temp if writable on Android, otherwise app-owned .temp."""
    candidates = []
    if platform == "android":
        try:
            from android.storage import primary_external_storage_path
            candidates.append(os.path.join(primary_external_storage_path(), "Download", "KhmerDubStudio", ".temp"))
        except Exception:
            pass
        try:
            from jnius import autoclass
            PythonActivity = autoclass("org.kivy.android.PythonActivity")
            ext_dir = PythonActivity.mActivity.getExternalFilesDir(None)
            if ext_dir is not None:
                candidates.append(os.path.join(str(ext_dir.getAbsolutePath()), ".temp"))
        except Exception:
            pass
    if fallback_dir:
        candidates.append(os.path.join(fallback_dir, ".temp"))
    candidates.append(os.path.join(os.path.expanduser("~"), "KhmerDubStudio_Outputs", ".temp"))
    for td in candidates:
        try:
            os.makedirs(td, exist_ok=True)
            probe = os.path.join(td, ".probe")
            with open(probe, "w") as f:
                f.write("ok")
            os.remove(probe)
            return td
        except Exception:
            continue
    return fallback_dir or "."


def _clean_temp_dir(temp_dir, log_cb=None):
    """Delete all temporary files/subfolders inside temp_dir after a job finishes."""
    import shutil
    if not temp_dir or not os.path.isdir(temp_dir):
        return
    removed = 0
    for name in os.listdir(temp_dir):
        path = os.path.join(temp_dir, name)
        try:
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.remove(path)
            removed += 1
        except OSError:
            pass
    if log_cb and removed:
        log_cb(f"Cleaned {removed} temp item(s) from {temp_dir}")


def _export_to_public_downloads(file_paths, log_cb=None):
    """Best-effort copy of rendered files to /sdcard/Download/KhmerDubStudio with unique names if locked."""
    if platform != "android":
        return []
    import shutil
    import time
    saved = []
    try:
        from android.storage import primary_external_storage_path
        pub_dir = os.path.join(primary_external_storage_path(), "Download", "KhmerDubStudio")
        os.makedirs(pub_dir, exist_ok=True)
    except Exception as e:
        if log_cb:
            log_cb(f"Note: Could not access Download folder ({e}); files remain in app folder.")
        return []
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for src in file_paths:
        if not src or not os.path.isfile(src):
            continue
        name = os.path.basename(src)
        stem, ext = os.path.splitext(name)
        # A file left by an earlier install cannot be overwritten (Errno 17 or 13),
        # and may be invisible to os.path.exists, so just try the next name.
        names = [name, f"{stem}_{stamp}{ext}"]
        names += [f"{stem}_{stamp}_{n}{ext}" for n in range(2, 6)]
        error = None
        for candidate in names:
            dst = os.path.join(pub_dir, candidate)
            try:
                shutil.copyfile(src, dst)
                saved.append(dst)
                if log_cb:
                    log_cb(f"Saved to Download/KhmerDubStudio/{candidate}")
                break
            except OSError as e:
                error = e
        else:
            if log_cb:
                log_cb(f"Note: Could not copy {name} to Download ({error}).")
    return saved


class KhmerDubApp(App):
    title = "KhmerDub Studio Mobile"

    def build(self):
        _request_android_permissions()
        self.engine = KhmerDubEngine(
            log_cb=self._append_log_threadsafe,
            status_cb=self._set_status_threadsafe,
        )
        self.is_busy = False
        self.video_path = ""
        self.video_paths = []
        self.config_file = os.path.join(self.user_data_dir, "khmer_dub_config.json")
        saved = self._load_config()

        root = BoxLayout(orientation="vertical", padding=dp(10), spacing=dp(8))

        # Header
        header = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(8))
        header.add_widget(Label(
            text="[b]KhmerDub Studio Mobile[/b]",
            markup=True,
            font_size="18sp",
            color=get_color_from_hex("#f8fafc"),
            halign="left",
            valign="middle",
        ))
        root.add_widget(header)

        # Top action bar: Auto Run Batch + Merge All + Stop (always visible at top!)
        batch_row = BoxLayout(size_hint_y=None, height=dp(46), spacing=dp(6))
        self.btn_auto_batch = Button(
            text="Auto Run Batch",
            background_color=get_color_from_hex("#0d9488"),
            bold=True,
        )
        self.btn_auto_batch.bind(on_release=self._start_auto_batch)
        merge_wrap = BoxLayout(size_hint_x=None, width=dp(106), spacing=dp(2))
        self.merge_all_cb = CheckBox(active=bool(saved.get("merge_all", False)), size_hint_x=None, width=dp(30))
        merge_wrap.add_widget(self.merge_all_cb)
        merge_wrap.add_widget(Label(
            text="Merge All",
            font_size="12sp",
            color=get_color_from_hex("#c4b5fd"),
            halign="left",
        ))
        self.btn_stop_batch = Button(
            text="Stop",
            size_hint_x=None,
            width=dp(64),
            background_color=get_color_from_hex("#b91c1c"),
            bold=True,
            disabled=True,
        )
        self.btn_stop_batch.bind(on_release=self._stop_job)
        batch_row.add_widget(self.btn_auto_batch)
        batch_row.add_widget(merge_wrap)
        batch_row.add_widget(self.btn_stop_batch)
        root.add_widget(batch_row)

        # Scrollable main form
        scroll = ScrollView(do_scroll_x=False)
        body = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(8), padding=(0, dp(2)))
        body.bind(minimum_height=body.setter("height"))
        scroll.add_widget(body)
        root.add_widget(scroll)

        # 1. Multi-Video Queue card
        body.add_widget(self._section_label("1. Video Files Queue (.mp4 / .mov / .mkv)"))
        vid_row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(6))
        self.video_input = TextInput(
            text="",
            hint_text="Tap + Add Videos to select 1 or many...",
            multiline=False,
            background_color=get_color_from_hex("#0b1120"),
            foreground_color=get_color_from_hex("#f8fafc"),
            cursor_color=get_color_from_hex("#38bdf8"),
        )
        btn_browse = Button(
            text="+ Add",
            size_hint_x=None,
            width=dp(78),
            background_color=get_color_from_hex("#10b981"),
            color=(1, 1, 1, 1),
            bold=True,
        )
        btn_clear_vids = Button(
            text="Clear",
            size_hint_x=None,
            width=dp(64),
            background_color=get_color_from_hex("#b91c1c"),
            color=(1, 1, 1, 1),
            bold=True,
        )
        btn_browse.bind(on_release=self._open_file_picker)
        btn_clear_vids.bind(on_release=self._clear_video_queue)
        vid_row.add_widget(self.video_input)
        vid_row.add_widget(btn_browse)
        vid_row.add_widget(btn_clear_vids)
        body.add_widget(vid_row)

        self.video_queue_box = TextInput(
            text="",
            hint_text="Queue: 0 video(s)",
            readonly=True,
            multiline=True,
            size_hint_y=None,
            height=dp(68),
            font_size="11sp",
            background_color=get_color_from_hex("#0f172a"),
            foreground_color=get_color_from_hex("#86efac"),
        )
        body.add_widget(self.video_queue_box)

        # 1B. Offline Whisper.cpp (No API Key) vs Gemini Transcribe
        body.add_widget(self._section_label("1B. Transcribe Engine (Offline Whisper = No API Key)"))
        init_tr_eng = saved.get("transcribe_engine", TRANSCRIBE_ENGINES[0])
        if init_tr_eng not in TRANSCRIBE_ENGINES:
            init_tr_eng = TRANSCRIBE_ENGINES[0]
        self.transcribe_engine_spinner = Spinner(
            text=init_tr_eng,
            values=TRANSCRIBE_ENGINES,
            size_hint_y=None,
            height=dp(40),
            background_color=get_color_from_hex("#0f766e"),
            color=(1, 1, 1, 1),
        )
        body.add_widget(self.transcribe_engine_spinner)

        w_row = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(6))
        init_w_model = saved.get("whisper_model", WHISPER_MODEL_OPTIONS[0])
        if init_w_model not in WHISPER_MODEL_OPTIONS:
            init_w_model = WHISPER_MODEL_OPTIONS[0]
        self.whisper_model_spinner = Spinner(
            text=init_w_model,
            values=WHISPER_MODEL_OPTIONS,
            background_color=get_color_from_hex("#1e293b"),
            color=(1, 1, 1, 1),
        )
        init_w_lang = saved.get("whisper_lang", "auto")
        if init_w_lang not in WHISPER_LANGS:
            init_w_lang = "auto"
        self.whisper_lang_spinner = Spinner(
            text=init_w_lang,
            values=WHISPER_LANGS,
            size_hint_x=None,
            width=dp(68),
            background_color=get_color_from_hex("#1e293b"),
            color=(1, 1, 1, 1),
        )
        btn_dl_model = Button(
            text="Download Model",
            size_hint_x=None,
            width=dp(120),
            background_color=get_color_from_hex("#059669"),
            bold=True,
            font_size="12sp",
        )
        btn_dl_model.bind(on_release=self._start_download_whisper_model)
        w_row.add_widget(self.whisper_model_spinner)
        w_row.add_widget(self.whisper_lang_spinner)
        w_row.add_widget(btn_dl_model)
        body.add_widget(w_row)

        # 2. Google Gemini API Key & Model (optional for offline Whisper / free Google Translate)
        body.add_widget(self._section_label("2. Google Gemini API Key & Model (Optional)"))
        self.api_key_input = TextInput(
            text=saved.get("api_key", ""),
            hint_text="AIza... (Required for Transcribe & Gemini Translate)",
            multiline=False,
            password=True,
            size_hint_y=None,
            height=dp(42),
            background_color=get_color_from_hex("#0b1120"),
            foreground_color=get_color_from_hex("#f8fafc"),
        )
        body.add_widget(self.api_key_input)

        model_row = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(6))
        init_model = saved.get("model", DEFAULT_GEMINI_MODEL)
        if init_model not in GEMINI_MODELS:
            init_model = DEFAULT_GEMINI_MODEL
        self.model_spinner = Spinner(
            text=init_model,
            values=GEMINI_MODELS,
            background_color=get_color_from_hex("#1e293b"),
            color=(1, 1, 1, 1),
        )
        btn_save_cfg = Button(
            text="Save Key",
            size_hint_x=None,
            width=dp(95),
            background_color=get_color_from_hex("#0284c7"),
            bold=True,
        )
        btn_save_cfg.bind(on_release=lambda *_: self._save_config())
        model_row.add_widget(self.model_spinner)
        model_row.add_widget(btn_save_cfg)
        body.add_widget(model_row)

        # 3. Translation & Voice options
        body.add_widget(self._section_label("3. Translate & Voice Options"))
        init_engine = saved.get("engine", TRANSLATION_ENGINES[0])
        if init_engine not in TRANSLATION_ENGINES:
            init_engine = TRANSLATION_ENGINES[0]
        self.engine_spinner = Spinner(
            text=init_engine,
            values=TRANSLATION_ENGINES,
            size_hint_y=None,
            height=dp(40),
            background_color=get_color_from_hex("#1e293b"),
            color=(1, 1, 1, 1),
        )
        body.add_widget(self.engine_spinner)

        self.style_spinner = Spinner(
            text=saved.get("style", TRANSLATION_STYLES[0]),
            values=TRANSLATION_STYLES,
            size_hint_y=None,
            height=dp(40),
            background_color=get_color_from_hex("#1e293b"),
            color=(1, 1, 1, 1),
        )
        body.add_widget(self.style_spinner)

        self.voice_spinner = Spinner(
            text=saved.get("voice_mode") if saved.get("voice_mode") in VOICE_MODES else VOICE_MODES[0],
            values=VOICE_MODES,
            size_hint_y=None,
            height=dp(40),
            background_color=get_color_from_hex("#1e293b"),
            color=(1, 1, 1, 1),
        )
        body.add_widget(self.voice_spinner)

        init_sr = saved.get("smart_rate_mode", DEFAULT_SMART_RATE_MODE)
        if init_sr not in SMART_RATE_OPTIONS:
            init_sr = DEFAULT_SMART_RATE_MODE
        self.smart_rate_spinner = Spinner(
            text=init_sr,
            values=SMART_RATE_OPTIONS,
            size_hint_y=None,
            height=dp(40),
            background_color=get_color_from_hex("#0f766e"),
            color=(1, 1, 1, 1),
        )
        body.add_widget(self._section_label("Smart Rate (Auto-sync voice speed)"))
        body.add_widget(self.smart_rate_spinner)

        burn_row = BoxLayout(size_hint_y=None, height=dp(32), spacing=dp(8))
        self.burn_sub_cb = CheckBox(active=False, size_hint_x=None, width=dp(36))
        burn_row.add_widget(self.burn_sub_cb)
        burn_row.add_widget(Label(
            text="Burn Khmer Subtitles (slower than audio merge)",
            font_size="12sp",
            color=get_color_from_hex("#cbd5e1"),
            halign="left",
        ))
        body.add_widget(burn_row)

        # 4. Pipeline action buttons
        act_row = BoxLayout(size_hint_y=None, height=dp(46), spacing=dp(6))
        self.btn_transcribe = Button(
            text="1. Transcribe",
            background_color=get_color_from_hex("#f59e0b"),
            color=(0.05, 0.08, 0.14, 1),
            bold=True,
        )
        self.btn_translate = Button(
            text="2. Translate",
            background_color=get_color_from_hex("#3b82f6"),
            bold=True,
        )
        self.btn_render = Button(
            text="3. Render",
            background_color=get_color_from_hex("#7c3aed"),
            bold=True,
        )
        self.btn_stop = Button(
            text="Stop",
            size_hint_x=None,
            width=dp(68),
            background_color=get_color_from_hex("#b91c1c"),
            bold=True,
            disabled=True,
        )
        self.btn_transcribe.bind(on_release=self._start_transcribe)
        self.btn_translate.bind(on_release=self._start_translate)
        self.btn_render.bind(on_release=self._start_render)
        self.btn_stop.bind(on_release=self._stop_job)

        act_row.add_widget(self.btn_transcribe)
        act_row.add_widget(self.btn_translate)
        act_row.add_widget(self.btn_render)
        act_row.add_widget(self.btn_stop)
        # Hidden manual step buttons (Auto Run Batch only UI)



        # 5. Scripts kept in memory only (hidden from UI for clean Auto Run layout)
        self.orig_text = TextInput(text="", multiline=True)
        self.khmer_text = TextInput(text="", multiline=True)

        # 6. Status & Log
        self.status_label = Label(
            text="Ready.",
            size_hint_y=None,
            height=dp(26),
            font_size="12sp",
            color=get_color_from_hex("#38bdf8"),
            halign="left",
        )
        root.add_widget(self.status_label)

        self.log_scroll = ScrollView(size_hint_y=None, height=dp(150), do_scroll_x=False)
        self.log_box = Label(
            text="Log ready.\n",
            size_hint_y=None,
            font_size="12sp",
            color=get_color_from_hex("#e2e8f0"),
            halign="left",
            valign="top",
            padding=(dp(6), dp(6)),
        )
        self.log_box.bind(
            width=lambda inst, w: setattr(inst, "text_size", (max(10, w - dp(12)), None)),
            texture_size=lambda inst, ts: setattr(inst, "height", max(dp(150), ts[1] + dp(12))),
        )
        self.log_scroll.add_widget(self.log_box)
        root.add_widget(self.log_scroll)

        return root

    def _section_label(self, text):
        return Label(
            text=f"[b]{text}[/b]",
            markup=True,
            size_hint_y=None,
            height=dp(22),
            font_size="12sp",
            color=get_color_from_hex("#cbd5e1"),
            halign="left",
            text_size=(Window.width - dp(24), None),
        )

    def _load_config(self):
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, "r", encoding="utf-8") as f:
                    return json.load(f) or {}
            except Exception:
                pass
        return {}

    def _save_config(self):
        data = {
            "api_key": self.api_key_input.text.strip(),
            "model": self.model_spinner.text,
            "engine": self.engine_spinner.text,
            "style": self.style_spinner.text,
            "voice_mode": self.voice_spinner.text,
            "transcribe_engine": self.transcribe_engine_spinner.text,
            "whisper_model": self.whisper_model_spinner.text,
            "whisper_lang": self.whisper_lang_spinner.text,
            "merge_all": bool(self.merge_all_cb.active),
            "smart_rate_mode": self.smart_rate_spinner.text,
        }
        try:
            os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
            with open(self.config_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            self._set_status_threadsafe("Settings saved.")
            self._append_log_threadsafe("Saved API key and preferences.")
        except Exception as e:
            self._append_log_threadsafe(f"Failed to save config: {e}")

    def _refresh_video_queue_ui(self):
        if not self.video_paths:
            self.video_queue_box.text = ""
            self.video_queue_box.hint_text = "Queue: 0 video(s)"
            return
        lines = [f"{i}. {os.path.basename(p)}" for i, p in enumerate(self.video_paths, start=1)]
        self.video_queue_box.text = f"Queue: {len(self.video_paths)} video(s)\n" + "\n".join(lines)

    def _clear_video_queue(self, *_):
        self.video_paths = []
        self.video_path = ""
        self.video_input.text = ""
        self._refresh_video_queue_ui()
        self._append_log_threadsafe("Cleared video queue.")

    def _open_file_picker(self, *_):
        start_dir = "/sdcard/Download" if platform == "android" and os.path.isdir("/sdcard/Download") else os.path.expanduser("~")
        box = BoxLayout(orientation="vertical", spacing=dp(6))
        chooser = FileChooserListView(
            path=start_dir,
            filters=["*.mp4", "*.mov", "*.mkv", "*.MP4", "*.MOV", "*.MKV"],
            multiselect=True,
        )
        box.add_widget(chooser)

        btn_row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(6))
        btn_ok = Button(text="Add Selected", background_color=get_color_from_hex("#10b981"), bold=True)
        btn_cancel = Button(text="Cancel", background_color=get_color_from_hex("#475569"))
        btn_row.add_widget(btn_ok)
        btn_row.add_widget(btn_cancel)
        box.add_widget(btn_row)

        popup = Popup(title="Select 1 or More Videos", content=box, size_hint=(0.95, 0.85))

        def _pick(*_):
            if chooser.selection:
                added = 0
                for p in chooser.selection:
                    if p not in self.video_paths:
                        self.video_paths.append(p)
                        added += 1
                self.video_path = self.video_paths[0]
                self.video_input.text = self.video_path
                self._refresh_video_queue_ui()
                self._append_log_threadsafe(f"Added {added} video(s) (total: {len(self.video_paths)}).")
            popup.dismiss()

        btn_ok.bind(on_release=_pick)
        btn_cancel.bind(on_release=popup.dismiss)
        popup.open()

    def _set_busy(self, busy):
        def _apply(*_):
            self.is_busy = busy
            _set_keep_alive(busy, log_cb=self._append_log_threadsafe)
            self.btn_transcribe.disabled = busy
            self.btn_translate.disabled = busy
            self.btn_render.disabled = busy
            self.btn_auto_batch.disabled = busy
            self.btn_stop.disabled = not busy
            self.btn_stop_batch.disabled = not busy
        Clock.schedule_once(_apply)

    def _set_status_threadsafe(self, msg):
        Clock.schedule_once(lambda *_: setattr(self.status_label, "text", str(msg)))

    def _show_popup(self, title, message):
        def _open(*_):
            box = BoxLayout(orientation="vertical", spacing=dp(8), padding=dp(8))
            msg_box = TextInput(
                text=str(message),
                readonly=True,
                multiline=True,
                font_size="12sp",
                background_color=get_color_from_hex("#0f172a"),
                foreground_color=get_color_from_hex("#f8fafc"),
            )
            box.add_widget(msg_box)
            btn_ok = Button(
                text="OK",
                size_hint_y=None,
                height=dp(42),
                background_color=get_color_from_hex("#3b82f6"),
                bold=True,
            )
            box.add_widget(btn_ok)
            popup = Popup(title=str(title), content=box, size_hint=(0.92, 0.55))
            btn_ok.bind(on_release=popup.dismiss)
            popup.open()
        Clock.schedule_once(_open)

    def _append_log_threadsafe(self, msg):
        def _add(*_):
            self.log_box.text = (self.log_box.text + f"{msg}\n")[-6000:]
            self.log_scroll.scroll_y = 0
        Clock.schedule_once(_add)

    def _stop_job(self, *_):
        self.engine.cancel()
        self._set_status_threadsafe("Stopping...")

    def _start_download_whisper_model(self, *_):
        if self.is_busy:
            return
        w_model = self.whisper_model_spinner.text
        model_dir = os.path.join(self.user_data_dir, "whisper_models")
        self._save_config()
        self.engine.reset_cancel()
        self._set_busy(True)

        def _worker():
            try:
                path = self.engine.download_whisper_model(w_model, model_dir=model_dir)
                self._set_status_threadsafe("Whisper model downloaded!")
                self._show_popup("Model Ready", f"Saved offline model:\n{path}")
            except InterruptedError:
                self._set_status_threadsafe("Cancelled.")
            except Exception as e:
                self._append_log_threadsafe(f"ERROR Download Model: {e}")
                self._set_status_threadsafe("Model download failed.")
                self._show_popup("Download Error", str(e))
            finally:
                self._set_busy(False)

        threading.Thread(target=_worker, daemon=True).start()

    def _start_transcribe(self, *_):
        if self.is_busy:
            return
        vid = self.video_input.text.strip()
        tr_eng = self.transcribe_engine_spinner.text
        w_model = self.whisper_model_spinner.text
        w_lang = self.whisper_lang_spinner.text
        model_dir = os.path.join(self.user_data_dir, "whisper_models")
        key = self.api_key_input.text.strip()
        model = self.model_spinner.text
        self._save_config()
        self.engine.reset_cancel()
        self._set_busy(True)

        def _worker():
            try:
                if "Offline" in tr_eng:
                    temp_dir = _app_temp_cache_dir(fallback_dir=self.user_data_dir)
                    out = self.engine.transcribe_video_offline(
                        vid,
                        model_option=w_model,
                        language=w_lang,
                        model_dir=model_dir,
                        temp_dir=temp_dir,
                    )
                else:
                    temp_dir = _app_temp_cache_dir(fallback_dir=self.user_data_dir)
                    out = self.engine.transcribe_video(vid, key, model_name=model, temp_dir=temp_dir)
                Clock.schedule_once(lambda *_: setattr(self.orig_text, "text", out))
                self._set_status_threadsafe("Transcribe complete! Tap '2. Translate'.")
            except InterruptedError:
                self._set_status_threadsafe("Cancelled.")
            except Exception as e:
                self._append_log_threadsafe(f"ERROR Transcribe: {e}")
                self._set_status_threadsafe("Transcribe failed.")
                self._show_popup("Transcribe Error", str(e))
            finally:
                _clean_temp_dir(_app_temp_cache_dir(fallback_dir=self.user_data_dir), log_cb=self._append_log_threadsafe)
                self._set_busy(False)

        threading.Thread(target=_worker, daemon=True).start()

    def _start_translate(self, *_):
        if self.is_busy:
            return
        src = self.orig_text.text.strip()
        eng = self.engine_spinner.text
        key = self.api_key_input.text.strip()
        model = self.model_spinner.text
        style = self.style_spinner.text
        self._save_config()
        self.engine.reset_cancel()
        self._set_busy(True)

        def _worker():
            try:
                out = self.engine.translate_with_google(
                    src,
                    engine_name=eng,
                    api_key=key,
                    model_name=model,
                    style_name=style,
                )
                Clock.schedule_once(lambda *_: setattr(self.khmer_text, "text", out))
                self._set_status_threadsafe("Translate complete! Tap '3. Render'.")
            except InterruptedError:
                self._set_status_threadsafe("Cancelled.")
            except Exception as e:
                self._append_log_threadsafe(f"ERROR Translate: {e}")
                self._set_status_threadsafe("Translate failed.")
                self._show_popup("Translate Error", str(e))
            finally:
                self._set_busy(False)

        threading.Thread(target=_worker, daemon=True).start()

    def _start_render(self, *_):
        if self.is_busy:
            return
        try:
            vid = self.video_input.text.strip()
            km_script = self.khmer_text.text.strip()
            voice_mode = self.voice_spinner.text
            burn = bool(self.burn_sub_cb.active)
            out_dir = _app_writable_output_dir(fallback_dir=self.user_data_dir)
            temp_dir = _app_temp_cache_dir(fallback_dir=self.user_data_dir)
            self._save_config()
            self.engine.reset_cancel()
            self._set_busy(True)
            self._set_status_threadsafe("Starting Render...")
            self._append_log_threadsafe(f"--- Render started (out: {out_dir}) ---")
        except Exception as e:
            err = f"Render setup error: {e}\n{traceback.format_exc()[-400:]}"
            self._append_log_threadsafe(err)
            self._set_status_threadsafe("Render setup failed.")
            self._show_popup("Render Error", err)
            return

        def _worker():
            try:
                res = self.engine.render_dub(
                    video_path=vid,
                    khmer_text=km_script,
                    out_dir=out_dir,
                    voice_mode=voice_mode,
                    burn_subtitles=burn,
                    smart_rate_mode=smart_rate_mode,
                    temp_dir=temp_dir,
                )
                exported = _export_to_public_downloads(
                    [res.get("video"), res.get("audio"), res.get("srt")],
                    log_cb=self._append_log_threadsafe,
                )
                dl_note = ("\nCopied to Download/KhmerDubStudio:\n" + "\n".join(os.path.basename(p) for p in exported)) if exported else ""
                if res.get("video"):
                    msg = f"Saved video: {res['video']}{dl_note}"
                    self._set_status_threadsafe(f"Done! {os.path.basename(res['video'])}")
                    self._show_popup("Render Done", msg)
                elif res.get("audio"):
                    msg = f"Saved audio: {res['audio']}\nSaved SRT: {res.get('srt', '')}{dl_note}"
                    self._set_status_threadsafe(f"Done! {os.path.basename(res['audio'])}")
                    self._show_popup("Render Done (Audio)", msg)
                else:
                    msg = f"TTS/SRT saved in: {out_dir}\n(FFmpeg did not merge video.)"
                    self._set_status_threadsafe("TTS/SRT saved (no MP4 merge).")
                    self._show_popup("Render Partial", msg)
            except InterruptedError:
                self._set_status_threadsafe("Cancelled.")
            except Exception as e:
                err = f"ERROR Render: {e}\n{traceback.format_exc()[-500:]}"
                self._append_log_threadsafe(err)
                self._set_status_threadsafe("Render failed.")
                self._show_popup("Render Error", err)
            finally:
                _clean_temp_dir(temp_dir, log_cb=self._append_log_threadsafe)
                self._set_busy(False)

        threading.Thread(target=_worker, daemon=True).start()


    def _start_auto_batch(self, *_):
        if self.is_busy:
            return
        videos = [p for p in self.video_paths if p and os.path.isfile(p)]
        manual = self.video_input.text.strip()
        if not videos and manual and os.path.isfile(manual):
            videos = [manual]
        if not videos:
            self._show_popup("No Videos", "Tap '+ Add' to select 1 or more videos first.")
            return

        tr_eng = self.transcribe_engine_spinner.text
        w_model = self.whisper_model_spinner.text
        w_lang = self.whisper_lang_spinner.text
        model_dir = os.path.join(self.user_data_dir, "whisper_models")
        trans_eng = self.engine_spinner.text
        style = self.style_spinner.text
        key = self.api_key_input.text.strip()
        model = self.model_spinner.text
        voice_mode = self.voice_spinner.text
        smart_rate_mode = self.smart_rate_spinner.text
        burn = bool(self.burn_sub_cb.active)
        merge_all = bool(self.merge_all_cb.active)
        out_dir = _app_writable_output_dir(fallback_dir=self.user_data_dir)
        temp_dir = _app_temp_cache_dir(fallback_dir=self.user_data_dir)

        self._save_config()
        self.engine.reset_cancel()
        self._set_busy(True)
        self._set_status_threadsafe(f"Auto Batch started ({len(videos)} video(s))...")
        self._append_log_threadsafe(f"=== Auto Batch: {len(videos)} video(s), merge_all={merge_all} ===")

        def _worker():
            rendered_mp4s = []
            exported_all = []
            try:
                total = len(videos)
                for idx, vid in enumerate(videos, start=1):
                    vname = os.path.basename(vid)
                    vstem = os.path.splitext(vname)[0]
                    self._append_log_threadsafe(f"--- [{idx}/{total}] {vname} ---")

                    # Auto-split long videos (> 5 min) into 5-min parts, process each, then merge back
                    parts = self.engine.split_video_if_long(vid, temp_dir=temp_dir, chunk_seconds=300)
                    is_split = len(parts) > 1
                    part_mp4s = []
                    part_out_dir = os.path.join(temp_dir, f"parts_{idx}") if is_split else out_dir
                    if is_split:
                        os.makedirs(part_out_dir, exist_ok=True)

                    for p_i, part_vid in enumerate(parts, start=1):
                        ptag = f"[{idx}/{total} • Part {p_i}/{len(parts)}]" if is_split else f"[{idx}/{total}]"
                        # 1. Transcribe
                        self._set_status_threadsafe(f"{ptag} Transcribing {vname}...")
                        if "Offline" in tr_eng:
                            orig = self.engine.transcribe_video_offline(
                                part_vid,
                                model_option=w_model,
                                language=w_lang,
                                model_dir=model_dir,
                                temp_dir=temp_dir,
                            )
                        else:
                            orig = self.engine.transcribe_video(part_vid, key, model_name=model, temp_dir=temp_dir)
                        Clock.schedule_once(lambda *_, t=orig: setattr(self.orig_text, "text", t))

                        # 2. Translate
                        self._set_status_threadsafe(f"{ptag} Translating {vname}...")
                        km = self.engine.translate_with_google(
                            orig,
                            engine_name=trans_eng,
                            api_key=key,
                            model_name=model,
                            style_name=style,
                        )
                        Clock.schedule_once(lambda *_, t=km: setattr(self.khmer_text, "text", t))

                        # 3. Render
                        self._set_status_threadsafe(f"{ptag} Rendering {vname}...")
                        res = self.engine.render_dub(
                            video_path=part_vid,
                            khmer_text=km,
                            out_dir=part_out_dir,
                            voice_mode=voice_mode,
                            burn_subtitles=burn,
                            smart_rate_mode=smart_rate_mode,
                            temp_dir=temp_dir,
                        )
                        if is_split:
                            if res.get("video"):
                                part_mp4s.append(res["video"])
                        else:
                            if res.get("video"):
                                rendered_mp4s.append(res["video"])
                            exported_all.extend(_export_to_public_downloads(
                                [res.get("video"), res.get("audio"), res.get("srt")],
                                log_cb=self._append_log_threadsafe,
                            ))

                    if is_split and part_mp4s:
                        self._set_status_threadsafe(f"[{idx}/{total}] Merging {len(part_mp4s)} parts for {vname}...")
                        joined_path = os.path.join(out_dir, f"{vstem}_khmer.mp4")
                        self.engine.merge_videos(part_mp4s, joined_path)
                        rendered_mp4s.append(joined_path)
                        exported_all.extend(_export_to_public_downloads(
                            [joined_path],
                            log_cb=self._append_log_threadsafe,
                        ))

                merged_path = None
                if merge_all and len(rendered_mp4s) >= 2:
                    self._set_status_threadsafe(f"Merging all {len(rendered_mp4s)} videos...")
                    first_stem = os.path.splitext(os.path.basename(videos[0]))[0]
                    merged_target = os.path.join(out_dir, f"{first_stem}_merged_{len(rendered_mp4s)}vids_khmer.mp4")
                    merged_path = self.engine.merge_videos(rendered_mp4s, merged_target)
                    exported_all.extend(_export_to_public_downloads(
                        [merged_path],
                        log_cb=self._append_log_threadsafe,
                    ))

                summary_lines = [f"Completed {len(rendered_mp4s)}/{total} video(s)!"]
                if merged_path:
                    summary_lines.append(f"\nMerged video:\n{merged_path}")
                if exported_all:
                    summary_lines.append("\nCopied to Download/KhmerDubStudio:\n" + "\n".join(os.path.basename(p) for p in exported_all[-8:]))
                self._set_status_threadsafe(f"Auto Batch done! ({len(rendered_mp4s)}/{total})")
                self._show_popup("Auto Batch Done", "\n".join(summary_lines))
            except InterruptedError:
                self._set_status_threadsafe("Auto Batch cancelled.")
            except Exception as e:
                err = f"ERROR Auto Batch: {e}\n{traceback.format_exc()[-400:]}"
                self._append_log_threadsafe(err)
                self._set_status_threadsafe("Auto Batch failed.")
                self._show_popup("Auto Batch Error", err)
            finally:
                _clean_temp_dir(temp_dir, log_cb=self._append_log_threadsafe)
                self._set_busy(False)

        threading.Thread(target=_worker, daemon=True).start()

if __name__ == "__main__":
    KhmerDubApp().run()
