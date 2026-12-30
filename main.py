"""
KhmerDub Studio Mobile (Kivy Android APK)
Streamlined Workflow (No script editors or log viewer) + Keep Alive (WakeLock):
  1. Select Video(s)
  2. Choose Transcribe / Translate / Voice options
  3. Run Auto Batch (Transcribe -> Translate -> TTS + FFmpeg Render + SRT)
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
    VOICE_MODES,
    WHISPER_LANGS,
    WHISPER_MODEL_OPTIONS,
)

# Replace Kivy's default font with Khmer + optional Chinese (CJK) font support
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
_KHMER_REG = os.path.join(_APP_DIR, "NotoSansKhmer-Regular.ttf")
_KHMER_BOLD = os.path.join(_APP_DIR, "NotoSansKhmer-Bold.ttf")
if os.path.isfile(_KHMER_REG) and os.path.isfile(_KHMER_BOLD):
    LabelBase.register(
        name="Roboto",
        fn_regular=_KHMER_REG,
        fn_bold=_KHMER_BOLD,
    )


def _find_china_font():
    for fname in (
        "NotoSansSC-Regular.ttf",
        "NotoSansCJKsc-Regular.otf",
        "NotoSansSC[wght].ttf",
        "PingFang.ttc",
        "DroidSansFallback.ttf",
    ):
        p = os.path.join(_APP_DIR, fname)
        if os.path.isfile(p):
            return p
    for sys_p in (
        "/system/fonts/NotoSansCJK-Regular.ttc",
        "/system/fonts/DroidSansFallback.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simsun.ttc",
    ):
        if os.path.isfile(sys_p):
            return sys_p
    return None


CHINA_FONT_PATH = _find_china_font()
if CHINA_FONT_PATH:
    LabelBase.register(
        name="ChinaFont",
        fn_regular=CHINA_FONT_PATH,
        fn_bold=CHINA_FONT_PATH,
    )

Window.clearcolor = get_color_from_hex("#090d16")


def _request_android_permissions():
    if platform == "android":
        try:
            from android.permissions import Permission, request_permissions
            request_permissions([
                Permission.INTERNET,
                Permission.READ_EXTERNAL_STORAGE,
                Permission.WRITE_EXTERNAL_STORAGE,
                Permission.WAKE_LOCK,
                "android.permission.READ_MEDIA_VIDEO",
                "android.permission.READ_MEDIA_AUDIO",
            ])
        except Exception:
            pass


class AndroidKeepAlive:
    """Keeps CPU awake (PARTIAL_WAKE_LOCK) and screen on while processing on Android."""

    def __init__(self):
        self._wake_lock = None

    def _activity(self):
        if platform != "android":
            return None
        try:
            from jnius import autoclass

            PythonActivity = autoclass("org.kivy.android.PythonActivity")
            activity = getattr(PythonActivity, "mActivity", None)
            if activity is None:
                return None
            if activity.isFinishing() or activity.isDestroyed():
                return None
            return activity
        except Exception:
            return None

    def acquire(self):
        activity = self._activity()
        if activity is None:
            return
        try:
            from jnius import autoclass
            from android.runnable import run_on_ui_thread

            Context = autoclass("android.content.Context")
            PowerManager = autoclass("android.os.PowerManager")
            LayoutParams = autoclass("android.view.WindowManager$LayoutParams")

            if self._wake_lock is None:
                pm = activity.getSystemService(Context.POWER_SERVICE)
                if pm is not None:
                    self._wake_lock = pm.newWakeLock(
                        PowerManager.PARTIAL_WAKE_LOCK,
                        "KhmerDubStudio::KeepAliveLock",
                    )
                    self._wake_lock.setReferenceCounted(False)
            if self._wake_lock is not None and not self._wake_lock.isHeld():
                self._wake_lock.acquire()

            @run_on_ui_thread
            def _set_flag():
                act = self._activity()
                if act is not None:
                    win = act.getWindow()
                    if win is not None:
                        win.addFlags(LayoutParams.FLAG_KEEP_SCREEN_ON)

            _set_flag()
        except Exception:
            pass

    def release(self):
        lock = self._wake_lock
        self._wake_lock = None
        if lock is not None:
            try:
                if lock.isHeld():
                    lock.release()
            except Exception:
                pass

        activity = self._activity()
        if activity is None:
            return
        try:
            from jnius import autoclass
            from android.runnable import run_on_ui_thread

            LayoutParams = autoclass("android.view.WindowManager$LayoutParams")

            @run_on_ui_thread
            def _clear_flag():
                act = self._activity()
                if act is not None:
                    win = act.getWindow()
                    if win is not None:
                        win.clearFlags(LayoutParams.FLAG_KEEP_SCREEN_ON)

            _clear_flag()
        except Exception:
            pass


def _app_writable_output_dir(fallback_dir=None):
    """Return app-owned external dir (always writable on Android 11+ Scoped Storage without overwrite errors)."""
    candidates = []
    if platform == "android":
        try:
            from jnius import autoclass
            PythonActivity = autoclass("org.kivy.android.PythonActivity")
            activity = getattr(PythonActivity, "mActivity", None)
            ext_dir = activity.getExternalFilesDir(None) if activity is not None else None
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


def _export_to_public_downloads(file_paths, log_cb=None):
    """Export finished files on Android 11+ via MediaStore Downloads (fallback to /sdcard/Download)."""
    if platform != "android":
        return []
    import mimetypes
    import shutil
    import time

    saved = []
    stamp = time.strftime("%Y%m%d_%H%M%S")

    try:
        from jnius import autoclass

        VERSION = autoclass("android.os.Build$VERSION")
        PythonActivity = autoclass("org.kivy.android.PythonActivity")
        activity = getattr(PythonActivity, "mActivity", None)
        if activity is None:
            return []
        resolver = activity.getContentResolver()

        if VERSION.SDK_INT >= 29:
            MediaStoreDownloads = autoclass("android.provider.MediaStore$Downloads")
            MediaColumns = autoclass("android.provider.MediaStore$MediaColumns")
            ContentValues = autoclass("android.content.ContentValues")
            Environment = autoclass("android.os.Environment")

            for src in file_paths:
                if not src or not os.path.isfile(src):
                    continue
                name = os.path.basename(src)
                stem, ext = os.path.splitext(name)
                out_name = name
                mime = (
                    "video/mp4" if ext.lower() == ".mp4"
                    else "audio/mp4" if ext.lower() == ".m4a"
                    else "application/x-subrip" if ext.lower() == ".srt"
                    else (mimetypes.guess_type(name)[0] or "application/octet-stream")
                )

                uri = None
                try:
                    values = ContentValues()
                    values.put(MediaColumns.DISPLAY_NAME, out_name)
                    values.put(MediaColumns.MIME_TYPE, mime)
                    values.put(
                        MediaColumns.RELATIVE_PATH,
                        f"{Environment.DIRECTORY_DOWNLOADS}/KhmerDubStudio",
                    )
                    values.put(MediaColumns.IS_PENDING, 1)

                    uri = resolver.insert(MediaStoreDownloads.EXTERNAL_CONTENT_URI, values)
                    if uri is None:
                        out_name = f"{stem}_{stamp}{ext}"
                        values.put(MediaColumns.DISPLAY_NAME, out_name)
                        uri = resolver.insert(MediaStoreDownloads.EXTERNAL_CONTENT_URI, values)
                    if uri is None:
                        continue

                    out_stream = resolver.openOutputStream(uri)
                    if out_stream is None:
                        continue
                    with open(src, "rb") as f_in:
                        while True:
                            chunk = f_in.read(65536)
                            if not chunk:
                                break
                            out_stream.write(chunk)
                    out_stream.flush()
                    out_stream.close()

                    done_values = ContentValues()
                    done_values.put(MediaColumns.IS_PENDING, 0)
                    resolver.update(uri, done_values, None, None)
                    saved.append(f"Download/KhmerDubStudio/{out_name}")
                except Exception as e:
                    if uri is not None:
                        try:
                            resolver.delete(uri, None, None)
                        except Exception:
                            pass
                    if log_cb:
                        log_cb(f"MediaStore export failed for {name}: {e}")
            return saved
    except Exception as e:
        if log_cb:
            log_cb(f"MediaStore unavailable ({e}); trying legacy Download path.")

    try:
        from android.storage import primary_external_storage_path
        pub_dir = os.path.join(primary_external_storage_path(), "Download", "KhmerDubStudio")
        os.makedirs(pub_dir, exist_ok=True)
    except Exception as e:
        if log_cb:
            log_cb(f"Note: Could not access Download folder ({e}); files remain in app folder.")
        return []

    for src in file_paths:
        if not src or not os.path.isfile(src):
            continue
        name = os.path.basename(src)
        stem, ext = os.path.splitext(name)
        dst = os.path.join(pub_dir, name)
        try:
            shutil.copy2(src, dst)
            saved.append(dst)
        except Exception:
            dst2 = os.path.join(pub_dir, f"{stem}_{stamp}{ext}")
            try:
                shutil.copy2(src, dst2)
                saved.append(dst2)
            except Exception as e2:
                if log_cb:
                    log_cb(f"Note: Could not copy {name} to Download ({e2}).")
    return saved


class KhmerDubApp(App):
    title = "KhmerDub Studio Mobile"

    def build(self):
        _request_android_permissions()
        self.keep_alive = AndroidKeepAlive()
        self.engine = KhmerDubEngine(
            log_cb=lambda _msg: None,
            status_cb=self._set_status_threadsafe,
        )
        self.is_busy = False
        self.video_path = ""
        self.video_paths = []
        self.config_file = os.path.join(self.user_data_dir, "khmer_dub_config.json")
        saved = self._load_config()

        root = BoxLayout(orientation="vertical", padding=dp(10), spacing=dp(8))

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

        scroll = ScrollView(do_scroll_x=False)
        body = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(8), padding=(0, dp(2)))
        body.bind(minimum_height=body.setter("height"))
        scroll.add_widget(body)
        root.add_widget(scroll)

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
            text=saved.get("voice_mode", VOICE_MODES[0]),
            values=VOICE_MODES,
            size_hint_y=None,
            height=dp(40),
            background_color=get_color_from_hex("#1e293b"),
            color=(1, 1, 1, 1),
        )
        body.add_widget(self.voice_spinner)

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

        keep_alive_row = BoxLayout(size_hint_y=None, height=dp(32), spacing=dp(8))
        self.keep_alive_cb = CheckBox(
            active=bool(saved.get("keep_alive", True)),
            size_hint_x=None,
            width=dp(36),
        )
        keep_alive_row.add_widget(self.keep_alive_cb)
        keep_alive_row.add_widget(Label(
            text="Keep Alive (Prevent sleep while processing)",
            font_size="12sp",
            color=get_color_from_hex("#86efac"),
            halign="left",
        ))
        body.add_widget(keep_alive_row)

        batch_row = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(8))
        self.btn_auto_batch = Button(
            text="Auto Run Batch (All Videos)",
            background_color=get_color_from_hex("#0d9488"),
            bold=True,
        )
        self.btn_auto_batch.bind(on_release=self._start_auto_batch)

        self.btn_stop = Button(
            text="Stop",
            size_hint_x=None,
            width=dp(72),
            background_color=get_color_from_hex("#b91c1c"),
            bold=True,
            disabled=True,
        )
        self.btn_stop.bind(on_release=self._stop_job)

        merge_wrap = BoxLayout(size_hint_x=None, width=dp(112), spacing=dp(2))
        self.merge_all_cb = CheckBox(active=bool(saved.get("merge_all", False)), size_hint_x=None, width=dp(32))
        merge_wrap.add_widget(self.merge_all_cb)
        merge_wrap.add_widget(Label(
            text="Merge All",
            font_size="12sp",
            color=get_color_from_hex("#c4b5fd"),
            halign="left",
        ))
        batch_row.add_widget(self.btn_auto_batch)
        batch_row.add_widget(self.btn_stop)
        batch_row.add_widget(merge_wrap)
        body.add_widget(batch_row)

        self.status_label = Label(
            text="Ready.",
            size_hint_y=None,
            height=dp(30),
            font_size="12sp",
            color=get_color_from_hex("#38bdf8"),
            halign="left",
        )
        root.add_widget(self.status_label)

        return root

    def on_stop(self):
        self.engine.cancel()
        if hasattr(self, "keep_alive") and self.keep_alive is not None:
            self.keep_alive.release()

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
            "keep_alive": bool(self.keep_alive_cb.active),
        }
        try:
            os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
            with open(self.config_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            self._set_status_threadsafe("Settings saved.")
        except Exception as e:
            self._show_popup("Save Error", f"Failed to save config: {e}")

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
        self._set_status_threadsafe("Cleared video queue.")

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
                self._set_status_threadsafe(f"Added {added} video(s) (total: {len(self.video_paths)}).")
            popup.dismiss()

        btn_ok.bind(on_release=_pick)
        btn_cancel.bind(on_release=popup.dismiss)
        popup.open()

    def _set_busy(self, busy):
        def _apply(*_):
            self.is_busy = busy
            self.btn_auto_batch.disabled = busy
            self.btn_stop.disabled = not busy
            if busy and self.keep_alive_cb.active:
                self.keep_alive.acquire()
            else:
                self.keep_alive.release()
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
                self._set_status_threadsafe("Model download failed.")
                self._show_popup("Download Error", str(e))
            finally:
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
        burn = bool(self.burn_sub_cb.active)
        merge_all = bool(self.merge_all_cb.active)
        out_dir = _app_writable_output_dir(fallback_dir=self.user_data_dir)

        self._save_config()
        self.engine.reset_cancel()
        self._set_busy(True)
        self._set_status_threadsafe(f"Auto Batch started ({len(videos)} video(s))...")

        def _worker():
            rendered_mp4s = []
            exported_all = []
            try:
                total = len(videos)
                for idx, vid in enumerate(videos, start=1):
                    vname = os.path.basename(vid)

                    self._set_status_threadsafe(f"[{idx}/{total}] Transcribing {vname}...")
                    if "Offline" in tr_eng:
                        orig = self.engine.transcribe_video_offline(
                            vid,
                            model_option=w_model,
                            language=w_lang,
                            model_dir=model_dir,
                            temp_dir=self.user_data_dir,
                        )
                    else:
                        orig = self.engine.transcribe_video(vid, key, model_name=model, temp_dir=self.user_data_dir)

                    self._set_status_threadsafe(f"[{idx}/{total}] Translating {vname}...")
                    km = self.engine.translate_with_google(
                        orig,
                        engine_name=trans_eng,
                        api_key=key,
                        model_name=model,
                        style_name=style,
                    )

                    self._set_status_threadsafe(f"[{idx}/{total}] Rendering {vname}...")
                    res = self.engine.render_dub(
                        video_path=vid,
                        khmer_text=km,
                        out_dir=out_dir,
                        voice_mode=voice_mode,
                        burn_subtitles=burn,
                    )
                    if res.get("video"):
                        rendered_mp4s.append(res["video"])
                    exported_all.extend(_export_to_public_downloads(
                        [res.get("video"), res.get("audio"), res.get("srt")],
                    ))

                merged_path = None
                if merge_all and len(rendered_mp4s) >= 2:
                    self._set_status_threadsafe(f"Merging all {len(rendered_mp4s)} videos...")
                    first_stem = os.path.splitext(os.path.basename(videos[0]))[0]
                    merged_target = os.path.join(out_dir, f"{first_stem}_merged_{len(rendered_mp4s)}vids_khmer.mp4")
                    merged_path = self.engine.merge_videos(rendered_mp4s, merged_target)
                    exported_all.extend(_export_to_public_downloads([merged_path]))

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
                self._set_status_threadsafe("Auto Batch failed.")
                self._show_popup("Auto Batch Error", err)
            finally:
                self._set_busy(False)

        threading.Thread(target=_worker, daemon=True).start()


if __name__ == "__main__":
    KhmerDubApp().run()
