"""
Video Translator AI by SARY (Kivy Android APK)
Streamlined Workflow (No script editors or log viewer) + Keep Alive (WakeLock):
  1. Select Video(s)
  2. Choose Transcribe / Translate / Voice options
  3. Run Auto Batch (Transcribe -> Translate -> TTS + FFmpeg Render + SRT)
  4. Android 10/11+ Scoped Storage export via MediaStore (shows immediately in Gallery / Movies & Downloads)
"""

import json
import os
import shutil
import threading
import time
import traceback

import certifi

# Android has no CA bundle that Python can find, so HTTPS needs certifi's
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from kivy.app import App
from kivy.clock import Clock
from kivy.core.clipboard import Clipboard
from kivy.core.text import LabelBase
from kivy.core.window import Window
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.graphics import Color, Line, Rectangle
from kivy.uix.checkbox import CheckBox
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.image import Image
from kivy.uix.slider import Slider
from kivy.uix.filechooser import FileChooserListView
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.progressbar import ProgressBar
from kivy.uix.scrollview import ScrollView
from kivy.uix.spinner import Spinner
from kivy.uix.textinput import TextInput
from kivy.utils import get_color_from_hex, platform

from dub_engine import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_MODELS,
    DEFAULT_SUB_STYLE,
    KhmerDubEngine,
    ORIG_DUCK_MODES,
    SMART_RATE_MODES,
    SPLIT_VIDEO_MODES,
    parse_split_minutes,
    parse_orig_duck_mode,
    TRANSCRIBE_ENGINES,
    TRANSLATION_ENGINES,
    TRANSLATION_STYLES,
    VOICE_MODES,
    WHISPER_LANGS,
    WHISPER_MODEL_OPTIONS,
)

# Replace Kivy's default font with Khmer + optional Chinese (CJK) font support
_APP_DIR = os.environ.get("KHMERDUB_APP_DIR") or os.path.dirname(os.path.abspath(__file__))
_KHMER_REG = os.path.join(_APP_DIR, "NotoSansKhmer-Regular.ttf")
_KHMER_BOLD = os.path.join(_APP_DIR, "NotoSansKhmer-Bold.ttf")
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


def _get_required_media_permissions():
    """Return ONLY the runtime storage/media permissions valid for the current Android version."""
    if platform != "android":
        return []
    try:
        from jnius import autoclass
        from android.permissions import Permission
        sdk = int(autoclass("android.os.Build$VERSION").SDK_INT)
        if sdk >= 34:
            # Android 14 / 15+: never mix READ/WRITE_EXTERNAL_STORAGE or normal perms here
            return [
                "android.permission.READ_MEDIA_VIDEO",
                "android.permission.READ_MEDIA_AUDIO",
                "android.permission.READ_MEDIA_VISUAL_USER_SELECTED",
            ]
        if sdk >= 33:
            # Android 13
            return [
                "android.permission.READ_MEDIA_VIDEO",
                "android.permission.READ_MEDIA_AUDIO",
            ]
        if sdk >= 30:
            # Android 11 / 12 (WRITE_EXTERNAL_STORAGE is ignored by Scoped Storage)
            return [Permission.READ_EXTERNAL_STORAGE]
        # Android 10 and below
        return [
            Permission.READ_EXTERNAL_STORAGE,
            Permission.WRITE_EXTERNAL_STORAGE,
        ]
    except Exception:
        return []


def _has_media_permission():
    if platform != "android":
        return True
    try:
        from android.permissions import check_permission
        from jnius import autoclass
        sdk = int(autoclass("android.os.Build$VERSION").SDK_INT)
        if sdk >= 34:
            return bool(
                check_permission("android.permission.READ_MEDIA_VIDEO")
                or check_permission("android.permission.READ_MEDIA_VISUAL_USER_SELECTED")
            )
        if sdk >= 33:
            return bool(check_permission("android.permission.READ_MEDIA_VIDEO"))
        return bool(check_permission("android.permission.READ_EXTERNAL_STORAGE"))
    except Exception:
        return True


def _request_android_permissions(callback=None):
    if platform != "android":
        if callback:
            callback(True)
        return
    try:
        from android.permissions import request_permissions
        perms = _get_required_media_permissions()
        if not perms:
            if callback:
                callback(True)
            return

        def _on_result(_permissions, _grants):
            if callback:
                Clock.schedule_once(lambda *_: callback(_has_media_permission()), 0)

        request_permissions(perms, _on_result)
    except Exception:
        if callback:
            callback(False)


class AndroidKeepAlive:
    """Keeps CPU awake (PARTIAL_WAKE_LOCK) and screen on while processing on Android."""

    def __init__(self):
        self._wake_lock = None

    def acquire(self):
        if platform != "android":
            return
        try:
            from jnius import autoclass
            from android.runnable import run_on_ui_thread

            PythonActivity = autoclass("org.kivy.android.PythonActivity")
            Context = autoclass("android.content.Context")
            PowerManager = autoclass("android.os.PowerManager")
            LayoutParams = autoclass("android.view.WindowManager$LayoutParams")

            activity = PythonActivity.mActivity

            # 1. Partial WakeLock (keeps CPU running if user presses power button)
            if self._wake_lock is None:
                pm = activity.getSystemService(Context.POWER_SERVICE)
                self._wake_lock = pm.newWakeLock(
                    PowerManager.PARTIAL_WAKE_LOCK,
                    "KhmerDubStudio::KeepAliveLock",
                )
            if not self._wake_lock.isHeld():
                self._wake_lock.acquire()

            # 2. Keep screen on while busy
            @run_on_ui_thread
            def _set_flag():
                activity.getWindow().addFlags(LayoutParams.FLAG_KEEP_SCREEN_ON)
            _set_flag()
        except Exception:
            pass

    def release(self):
        if platform != "android":
            return
        try:
            from jnius import autoclass
            from android.runnable import run_on_ui_thread

            PythonActivity = autoclass("org.kivy.android.PythonActivity")
            LayoutParams = autoclass("android.view.WindowManager$LayoutParams")
            activity = PythonActivity.mActivity

            if self._wake_lock is not None:
                try:
                    if self._wake_lock.isHeld():
                        self._wake_lock.release()
                except Exception:
                    pass

            @run_on_ui_thread
            def _clear_flag():
                activity.getWindow().clearFlags(LayoutParams.FLAG_KEEP_SCREEN_ON)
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


def _mime_for_file(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".mp4":
        return "video/mp4"
    if ext == ".mov":
        return "video/quicktime"
    if ext == ".mkv":
        return "video/x-matroska"
    if ext == ".m4a":
        return "audio/mp4"
    if ext == ".mp3":
        return "audio/mpeg"
    if ext == ".srt":
        # MediaStore.Downloads accepts text/plain reliably on all Android 11+ OEMs
        return "text/plain"
    return "application/octet-stream"


def _copy_file_to_java_stream(src_path, out_stream):
    """Copy a local file into a Java OutputStream with low memory usage."""
    from jnius import autoclass

    FileInputStream = autoclass("java.io.FileInputStream")
    fis = FileInputStream(src_path)
    try:
        try:
            in_ch = fis.getChannel()
            out_ch = out_stream.getChannel()
            size = in_ch.size()
            pos = 0
            while pos < size:
                transferred = in_ch.transferTo(pos, min(4 * 1024 * 1024, size - pos), out_ch)
                if transferred <= 0:
                    break
                pos += transferred
            if pos >= size:
                out_stream.flush()
                return
        except Exception:
            pass

        # Fallback: Python chunked write
        with open(src_path, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                out_stream.write(chunk, 0, len(chunk))
        out_stream.flush()
    finally:
        try:
            fis.close()
        except Exception:
            pass


def _scan_media_file(context, file_path, mime_type=None):
    """Notify Android MediaScanner so Gallery / Files immediately show the file."""
    try:
        from jnius import autoclass
        MediaScannerConnection = autoclass("android.media.MediaScannerConnection")
        mimes = [mime_type] if mime_type else None
        MediaScannerConnection.scanFile(context, [file_path], mimes, None)
    except Exception:
        pass


def _export_single_mediastore(context, src_path, display_name, mime_type, is_video):
    """
    Export file using Android 10/11+ Scoped Storage MediaStore API.
    - Videos go to Movies/KhmerDubStudio (immediately visible in Gallery / Photos / Video Player)
    - Audio & SRT go to Download/KhmerDubStudio (visible in Files / Downloads)
    Returns (display_location, content_uri_str).
    """
    from jnius import autoclass
    Integer = autoclass("java.lang.Integer")

    BuildVersion = autoclass("android.os.Build$VERSION")
    if BuildVersion.SDK_INT < 29:
        return None, None

    ContentValues = autoclass("android.content.ContentValues")
    MediaStoreVideo = autoclass("android.provider.MediaStore$Video$Media")
    MediaStoreDownloads = autoclass("android.provider.MediaStore$Downloads")
    resolver = context.getContentResolver()

    values = ContentValues()
    values.put("title", os.path.splitext(display_name)[0])
    values.put("_display_name", display_name)
    values.put("mime_type", mime_type)

    if is_video:
        rel_path = "Movies/KhmerDubStudio"
        collection = MediaStoreVideo.getContentUri("external_primary")
    else:
        rel_path = "Download/KhmerDubStudio"
        collection = MediaStoreDownloads.getContentUri("external_primary")

    values.put("relative_path", rel_path)
    values.put("is_pending", Integer(1))

    uri = resolver.insert(collection, values)
    if uri is None:
        return None, None

    out_stream = None
    try:
        out_stream = resolver.openOutputStream(uri)
        if out_stream is None:
            raise RuntimeError("ContentResolver.openOutputStream returned null")
        _copy_file_to_java_stream(src_path, out_stream)
        out_stream.close()
        out_stream = None

        done_vals = ContentValues()
        done_vals.put("is_pending", Integer(0))
        resolver.update(uri, done_vals, None, None)
        return f"{rel_path}/{display_name}", str(uri.toString())
    except Exception:
        if out_stream is not None:
            try:
                out_stream.close()
            except Exception:
                pass
        try:
            resolver.delete(uri, None, None)
        except Exception:
            pass
        raise


def _export_to_public_downloads(file_paths, log_cb=None):
    """
    Export rendered files so they ALWAYS appear on Android 11+ (API 30+) and older Android:
      - Uses MediaStore API on Android 10+ (Movies/KhmerDubStudio for videos, Download/KhmerDubStudio for audio/SRT)
      - Falls back to direct copy + MediaScannerConnection on Android 9 and below (or if MediaStore fails)
    Returns (saved_labels, warnings, video_uris).
    """
    if platform != "android":
        return [], [], []

    saved = []
    warnings = []
    video_uris = []
    stamp = time.strftime("%Y%m%d_%H%M%S")

    try:
        from jnius import autoclass
        PythonActivity = autoclass("org.kivy.android.PythonActivity")
        context = PythonActivity.mActivity
    except Exception as e:
        msg = f"Android context unavailable: {e}"
        if log_cb:
            log_cb(msg)
        return [], [msg], []

    for src in file_paths:
        if not src or not os.path.isfile(src) or os.path.getsize(src) == 0:
            continue
        name = os.path.basename(src)
        stem, ext = os.path.splitext(name)
        ext_low = ext.lower()
        is_video = ext_low in (".mp4", ".mov", ".mkv")
        mime_type = _mime_for_file(src)

        # 1. Android 10/11+ Scoped Storage: MediaStore
        try:
            loc, uri_str = _export_single_mediastore(context, src, name, mime_type, is_video)
            if loc:
                saved.append(loc)
                if is_video and uri_str:
                    video_uris.append(uri_str)
                continue
        except Exception:
            # Retry once with a unique timestamped filename in case a previous entry blocks overwrite
            try:
                uniq_name = f"{stem}_{stamp}{ext}"
                loc, uri_str = _export_single_mediastore(context, src, uniq_name, mime_type, is_video)
                if loc:
                    saved.append(loc)
                    if is_video and uri_str:
                        video_uris.append(uri_str)
                    continue
            except Exception as e2:
                warnings.append(f"MediaStore export warning for {name}: {e2}")

        # 2. Fallback for Android 9 and below (or if MediaStore fails)
        try:
            from android.storage import primary_external_storage_path
            folder_name = "Movies" if is_video else "Download"
            pub_dir = os.path.join(primary_external_storage_path(), folder_name, "KhmerDubStudio")
            os.makedirs(pub_dir, exist_ok=True)
            dst = os.path.join(pub_dir, name)
            try:
                shutil.copy2(src, dst)
            except (PermissionError, FileExistsError, OSError):
                dst = os.path.join(pub_dir, f"{stem}_{stamp}{ext}")
                shutil.copy2(src, dst)
            _scan_media_file(context, dst, mime_type)
            saved.append(f"{folder_name}/KhmerDubStudio/{os.path.basename(dst)}")
        except Exception as e:
            msg = f"Could not export {name} ({e}); file saved in app folder."
            warnings.append(msg)
            if log_cb:
                log_cb(msg)

    return saved, warnings, video_uris


def _open_video_uri(uri_str):
    """Open a MediaStore content:// video URI in the device's default video player."""
    if platform != "android" or not uri_str:
        return False
    try:
        from jnius import autoclass
        PythonActivity = autoclass("org.kivy.android.PythonActivity")
        Intent = autoclass("android.content.Intent")
        Uri = autoclass("android.net.Uri")

        intent = Intent(Intent.ACTION_VIEW)
        intent.setDataAndType(Uri.parse(str(uri_str)), "video/mp4")
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        PythonActivity.mActivity.startActivity(intent)
        return True
    except Exception:
        return False


PICK_VIDEO_REQUEST_CODE = 4242
PICK_LOGO_REQUEST_CODE = 4243
DEFAULT_LOGO_CONFIG = {
    "enabled": False,
    "path": "",
    "pos_x": 0.85,
    "pos_y": 0.10,
    "size_frac": 0.16,
}
GITHUB_MAIN_URL = "https://raw.githubusercontent.com/Saryml/KhmerDubStudio-APK/main/app_main.py"
GITHUB_ENGINE_URL = "https://raw.githubusercontent.com/Saryml/KhmerDubStudio-APK/main/dub_engine.py"


def _restart_android_app():
    """Cleanly restart the Android app so newly downloaded GitHub Python files load immediately."""
    if platform != "android":
        return False
    try:
        from jnius import autoclass
        PythonActivity = autoclass("org.kivy.android.PythonActivity")
        Intent = autoclass("android.content.Intent")
        System = autoclass("java.lang.System")
        activity = PythonActivity.mActivity
        pm = activity.getPackageManager()
        launch_intent = pm.getLaunchIntentForPackage(activity.getPackageName())
        if launch_intent is None:
            return False
        restart_intent = Intent.makeRestartActivityTask(launch_intent.getComponent())
        activity.startActivity(restart_intent)
        activity.finish()
        System.exit(0)
        return True
    except Exception:
        return False


def _picked_videos_dir(fallback_dir=None):
    candidates = []
    if platform == "android":
        try:
            from jnius import autoclass
            PythonActivity = autoclass("org.kivy.android.PythonActivity")
            ext_dir = PythonActivity.mActivity.getExternalFilesDir(None)
            if ext_dir is not None:
                candidates.append(os.path.join(str(ext_dir.getAbsolutePath()), "picked_videos"))
        except Exception:
            pass
    if fallback_dir:
        candidates.append(os.path.join(fallback_dir, "picked_videos"))
    for d in candidates:
        try:
            os.makedirs(d, exist_ok=True)
            return d
        except Exception:
            continue
    return fallback_dir or "."


def _picked_logos_dir(fallback_dir=None):
    candidates = []
    if platform == "android":
        try:
            from jnius import autoclass
            PythonActivity = autoclass("org.kivy.android.PythonActivity")
            ext_dir = PythonActivity.mActivity.getExternalFilesDir(None)
            if ext_dir is not None:
                candidates.append(os.path.join(str(ext_dir.getAbsolutePath()), "picked_logos"))
        except Exception:
            pass
    if fallback_dir:
        candidates.append(os.path.join(fallback_dir, "picked_logos"))
    for d in candidates:
        try:
            os.makedirs(d, exist_ok=True)
            return d
        except Exception:
            continue
    return fallback_dir or "."


def _copy_content_uri_to_local(context, uri, out_dir):
    """Copy an Android content:// URI (Gallery, Photos, Google Photos, Files) to a real local .mp4 path."""
    from jnius import autoclass
    import re

    resolver = context.getContentResolver()
    display_name = ""
    cursor = None
    try:
        cursor = resolver.query(uri, ["_display_name"], None, None, None)
        if cursor is not None and cursor.moveToFirst():
            idx = cursor.getColumnIndex("_display_name")
            if idx >= 0:
                val = cursor.getString(idx)
                if val:
                    display_name = str(val)
    except Exception:
        pass
    finally:
        if cursor is not None:
            try:
                cursor.close()
            except Exception:
                pass

    if not display_name:
        display_name = f"gallery_{int(time.time() * 1000)}.mp4"
    # Sanitize filename while keeping extension
    display_name = re.sub(r"[^A-Za-z0-9._-]+", "_", display_name).strip("._") or f"gallery_{int(time.time() * 1000)}.mp4"
    if not os.path.splitext(display_name)[1]:
        display_name += ".mp4"

    os.makedirs(out_dir, exist_ok=True)
    # Always keep the exact original video filename (replace any old cached copy)
    dst_path = os.path.join(out_dir, display_name)
    if os.path.exists(dst_path):
        try:
            os.remove(dst_path)
        except OSError:
            pass

    copied_ok = False
    last_err = None

    # Method 1 (Best, Android 8+ / API 26+): native JVM Files.copy()
    # Runs 100% inside Java with ZERO pyjnius byte[] marshaling (never writes zeros!)
    try:
        BuildVersion = autoclass("android.os.Build$VERSION")
        if int(BuildVersion.SDK_INT) >= 26:
            Files = autoclass("java.nio.file.Files")
            Paths = autoclass("java.nio.file.Paths")
            StandardCopyOption = autoclass("java.nio.file.StandardCopyOption")
            JString = autoclass("java.lang.String")
            in_stream = resolver.openInputStream(uri)
            if in_stream is None:
                raise RuntimeError("openInputStream returned null")
            try:
                target_p = Paths.get(JString(dst_path), [])
                opts = [StandardCopyOption.REPLACE_EXISTING]
                Files.copy(in_stream, target_p, opts)
                copied_ok = True
            finally:
                try:
                    in_stream.close()
                except Exception:
                    pass
    except Exception as e1:
        last_err = e1
        copied_ok = False

    # Method 2 (Universal fallback): detach raw Linux fd from ParcelFileDescriptor and copy in pure Python
    if not copied_ok:
        try:
            pfd = resolver.openFileDescriptor(uri, "r")
            if pfd is None:
                raise RuntimeError("openFileDescriptor returned null")
            fd = pfd.detachFd()
            with os.fdopen(fd, "rb") as fin, open(dst_path, "wb") as fout:
                while True:
                    chunk = fin.read(262144)
                    if not chunk:
                        break
                    fout.write(chunk)
                fout.flush()
                os.fsync(fout.fileno())
            copied_ok = True
        except Exception as e2:
            last_err = e2

    if not copied_ok or not os.path.isfile(dst_path) or os.path.getsize(dst_path) < 1024:
        raise RuntimeError(f"Could not import video ({last_err}).")

    # Sanity check: reject all-zero corrupted files immediately
    with open(dst_path, "rb") as vf:
        head = vf.read(32)
    if not head or head == b"\x00" * len(head):
        try:
            os.remove(dst_path)
        except OSError:
            pass
        raise RuntimeError("Imported video header is corrupted (zeros). Try selecting from Downloads/Files.")

    return dst_path


class DraggableSubtitleBox(Label):
    """Touch-draggable Khmer subtitle preview overlay inside the video preview frame."""

    def __init__(self, on_move_cb=None, **kwargs):
        super().__init__(**kwargs)
        self._on_move_cb = on_move_cb
        self._drag_offset = (0.0, 0.0)
        with self.canvas.before:
            self._bg_color = Color(0, 0, 0, 0.35)
            self._bg_rect = Rectangle(pos=self.pos, size=self.size)
            self._bd_color = Color(0.22, 0.74, 0.97, 0.9)
            self._bd_line = Line(rectangle=(self.x, self.y, self.width, self.height), width=1.2)
        self.bind(pos=self._sync_bg, size=self._sync_bg)

    def _sync_bg(self, *_):
        self._bg_rect.pos = self.pos
        self._bg_rect.size = self.size
        self._bd_line.rectangle = (self.x, self.y, self.width, self.height)

    def on_touch_down(self, touch):
        if self.collide_point(*touch.pos):
            touch.grab(self)
            self._drag_offset = (self.center_x - touch.x, self.center_y - touch.y)
            return True
        return super().on_touch_down(touch)

    def on_touch_move(self, touch):
        if touch.grab_current is self and self.parent is not None:
            p = self.parent
            nx = touch.x + self._drag_offset[0]
            ny = touch.y + self._drag_offset[1]
            half_w = self.width * 0.5
            half_h = self.height * 0.5
            self.center_x = max(p.x + half_w, min(p.right - half_w, nx))
            self.center_y = max(p.y + half_h, min(p.top - half_h, ny))
            if self._on_move_cb:
                self._on_move_cb()
            return True
        return super().on_touch_move(touch)

    def on_touch_up(self, touch):
        if touch.grab_current is self:
            touch.ungrab(self)
            if self._on_move_cb:
                self._on_move_cb()
            return True
        return super().on_touch_up(touch)


class DraggableLogoBox(Image):
    """Touch-draggable logo image overlay inside the video preview frame."""

    def __init__(self, on_move_cb=None, **kwargs):
        super().__init__(**kwargs)
        self._on_move_cb = on_move_cb
        self._drag_offset = (0.0, 0.0)
        with self.canvas.after:
            self._bd_color = Color(0.98, 0.75, 0.14, 0.9)
            self._bd_line = Line(rectangle=(self.x, self.y, self.width, self.height), width=1.1)
        self.bind(pos=self._sync_bd, size=self._sync_bd)

    def _sync_bd(self, *_):
        self._bd_line.rectangle = (self.x, self.y, self.width, self.height)

    def on_touch_down(self, touch):
        if self.opacity > 0.05 and self.collide_point(*touch.pos):
            touch.grab(self)
            self._drag_offset = (self.center_x - touch.x, self.center_y - touch.y)
            return True
        return super().on_touch_down(touch)

    def on_touch_move(self, touch):
        if touch.grab_current is self and self.parent is not None:
            p = self.parent
            nx = touch.x + self._drag_offset[0]
            ny = touch.y + self._drag_offset[1]
            half_w = self.width * 0.5
            half_h = self.height * 0.5
            self.center_x = max(p.x + half_w, min(p.right - half_w, nx))
            self.center_y = max(p.y + half_h, min(p.top - half_h, ny))
            if self._on_move_cb:
                self._on_move_cb()
            return True
        return super().on_touch_move(touch)

    def on_touch_up(self, touch):
        if touch.grab_current is self:
            touch.ungrab(self)
            if self._on_move_cb:
                self._on_move_cb()
            return True
        return super().on_touch_up(touch)


class KhmerDubApp(App):
    title = "Video Translator AI by SARY"

    def build(self):
        Clock.schedule_once(lambda *_: _request_android_permissions(), 0.5)
        self.keep_alive = AndroidKeepAlive()
        self._prog_start = 0.0
        self._prog_end = 100.0
        self._prog_prefix = ""
        self.engine = KhmerDubEngine(
            log_cb=lambda _msg: None,
            status_cb=self._set_status_threadsafe,
            progress_cb=self._on_engine_progress,
        )
        self.is_busy = False
        self.video_path = ""
        self.video_paths = []
        self._activity_bound = False
        self.config_file = os.path.join(self.user_data_dir, "khmer_dub_config.json")
        saved = self._load_config()
        self.sub_style = dict(DEFAULT_SUB_STYLE)
        if isinstance(saved.get("sub_style"), dict):
            self.sub_style.update(saved["sub_style"])
        self.logo_config = dict(DEFAULT_LOGO_CONFIG)
        if isinstance(saved.get("logo_config"), dict):
            self.logo_config.update(saved["logo_config"])
        self._logo_pick_cb = None

        root = BoxLayout(orientation="vertical", padding=dp(10), spacing=dp(8))

        # Header
        header = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(8))
        header.add_widget(Label(
            text="[b]Video Translator AI by SARY[/b]",
            markup=True,
            font_size="18sp",
            color=get_color_from_hex("#f8fafc"),
            halign="left",
            valign="middle",
        ))
        root.add_widget(header)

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
            hint_text="Tap + Add to select 1 or more videos...",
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
        body.add_widget(self._section_label("2. Transcribe Engine (Offline Whisper = No API Key)"))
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
        init_w_lang = saved.get("whisper_lang", "zh")
        if init_w_lang not in WHISPER_LANGS:
            init_w_lang = "zh"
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

        # 2. Google Gemini API Key (section title & model spinner hidden; key box is read-only, Paste + Save replaces old key)
        init_model = saved.get("model", DEFAULT_GEMINI_MODEL)
        if init_model not in GEMINI_MODELS:
            init_model = DEFAULT_GEMINI_MODEL
        self.gemini_model = init_model

        key_row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(6))
        self.api_key_input = TextInput(
            text=saved.get("api_key", ""),
            hint_text="Tap Paste + Save",
            multiline=False,
            password=True,
            readonly=True,
            disabled=True,
            allow_copy=False,
            use_bubble=False,
            use_handles=False,
            background_color=get_color_from_hex("#0b1120"),
            foreground_color=get_color_from_hex("#f8fafc"),
            disabled_foreground_color=get_color_from_hex("#f8fafc"),
        )
        btn_paste_save = Button(
            text="Paste + Save",
            size_hint_x=None,
            width=dp(116),
            background_color=get_color_from_hex("#0284c7"),
            bold=True,
            font_size="12sp",
        )
        btn_paste_save.bind(on_release=self._paste_and_save_key)
        key_row.add_widget(self.api_key_input)
        key_row.add_widget(btn_paste_save)
        body.add_widget(key_row)

        # 3. Translation & Voice options
        body.add_widget(self._section_label("3. Translate & Split Options"))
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

        # Fixed defaults (hidden from UI for a cleaner layout)
        self.default_style = TRANSLATION_STYLES[0]          # រឿងចិនបុរាណ & សម័យ
        self.default_voice_mode = VOICE_MODES[0]            # Auto [M]/[F] (Piseth & Sreymom)
        self.default_smart_rate = SMART_RATE_MODES[0]       # Smart Rate (Auto Fit Slot)
        self.default_orig_duck = ORIG_DUCK_MODES[0]         # Original Audio: 8% (Mute +/-1s)

        split_row = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(6))
        init_split = saved.get("split_video_mode", SPLIT_VIDEO_MODES[0])
        if init_split not in SPLIT_VIDEO_MODES:
            init_split = SPLIT_VIDEO_MODES[0]
        self.split_video_spinner = Spinner(
            text=init_split,
            values=SPLIT_VIDEO_MODES,
            background_color=get_color_from_hex("#1e293b"),
            color=(1, 1, 1, 1),
        )
        self.btn_split_now = Button(
            text="Split Now",
            size_hint_x=None,
            width=dp(96),
            background_color=get_color_from_hex("#d97706"),
            bold=True,
            font_size="12sp",
        )
        self.btn_split_now.bind(on_release=self._start_split_now)
        split_row.add_widget(self.split_video_spinner)
        split_row.add_widget(self.btn_split_now)
        body.add_widget(split_row)

        burn_row = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(6))
        self.burn_sub_cb = CheckBox(active=bool(saved.get("burn_subtitles", False)), size_hint_x=None, width=dp(34))
        burn_row.add_widget(self.burn_sub_cb)
        burn_row.add_widget(Label(
            text="Burn Khmer Subtitles",
            font_size="12sp",
            color=get_color_from_hex("#cbd5e1"),
            halign="left",
        ))
        btn_preview_sub = Button(
            text="Preview Sub/Logo",
            size_hint_x=None,
            width=dp(146),
            background_color=get_color_from_hex("#7c3aed"),
            bold=True,
            font_size="12sp",
        )
        btn_preview_sub.bind(on_release=self._open_subtitle_preview)
        burn_row.add_widget(btn_preview_sub)
        body.add_widget(burn_row)

        # Keep Alive is always enabled while processing (UI hidden)

        # 4. One-click Dub & Batch action
        batch_row = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(8))
        self.btn_auto_batch = Button(
            text="START (all video)",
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

        # 5. Step-by-step progress bar + percentage + status
        prog_wrap = BoxLayout(orientation="vertical", size_hint_y=None, height=dp(52), spacing=dp(2))
        prog_row = BoxLayout(size_hint_y=None, height=dp(20), spacing=dp(6))
        self.progress_bar = ProgressBar(max=100, value=0)
        self.progress_pct_label = Label(
            text="0%",
            size_hint_x=None,
            width=dp(44),
            font_size="12sp",
            bold=True,
            color=get_color_from_hex("#86efac"),
            halign="right",
            valign="middle",
        )
        prog_row.add_widget(self.progress_bar)
        prog_row.add_widget(self.progress_pct_label)
        prog_wrap.add_widget(prog_row)

        status_row = BoxLayout(size_hint_y=None, height=dp(28), spacing=dp(6))
        self.status_label = Label(
            text="Ready.",
            font_size="12sp",
            color=get_color_from_hex("#38bdf8"),
            halign="left",
            valign="middle",
        )
        self.btn_check_update = Button(
            text="Check Update",
            size_hint_x=None,
            width=dp(106),
            font_size="11sp",
            bold=True,
            background_color=get_color_from_hex("#2563eb"),
        )
        self.btn_check_update.bind(on_release=self._start_check_update)
        self.btn_dl_url = Button(
            text="Download YT/Bili",
            size_hint_x=None,
            width=dp(118),
            font_size="11sp",
            bold=True,
            background_color=get_color_from_hex("#059669"),
        )
        self.btn_dl_url.bind(on_release=self._open_download_url_popup)
        status_row.add_widget(self.status_label)
        status_row.add_widget(self.btn_dl_url)
        status_row.add_widget(self.btn_check_update)
        prog_wrap.add_widget(status_row)
        root.add_widget(prog_wrap)

        return root

    def on_stop(self):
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

    def _paste_and_save_key(self, *_):
        try:
            raw = Clipboard.paste() or ""
        except Exception:
            raw = ""
        new_key = str(raw).strip().strip('"').strip("'").replace("\r", "").replace("\n", "")
        if not new_key:
            self._set_status_threadsafe("Clipboard is empty — nothing pasted.")
            return
        self.api_key_input.text = new_key
        if self._save_config():
            self._set_status_threadsafe("API Key pasted & saved!")

    def _save_config(self):
        data = {
            "api_key": self.api_key_input.text.strip(),
            "model": self.gemini_model,
            "engine": self.engine_spinner.text,
            "style": self.default_style,
            "voice_mode": self.default_voice_mode,
            "smart_rate": self.default_smart_rate,
            "orig_duck_mode": self.default_orig_duck,
            "split_video_mode": self.split_video_spinner.text,
            "transcribe_engine": self.transcribe_engine_spinner.text,
            "whisper_model": self.whisper_model_spinner.text,
            "whisper_lang": self.whisper_lang_spinner.text,
            "merge_all": bool(self.merge_all_cb.active),
            "keep_alive": True,
            "burn_subtitles": bool(self.burn_sub_cb.active),
            "sub_style": dict(self.sub_style),
            "logo_config": dict(self.logo_config),
        }
        try:
            os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
            with open(self.config_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            self._set_status_threadsafe("Settings saved.")
            return True
        except Exception as e:
            self._show_popup("Save Error", f"Failed to save config: {e}")
            return False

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
        if platform == "android":
            self._open_android_gallery_picker()
            return
        self._show_file_picker_popup()

    def _open_android_gallery_picker(self):
        try:
            from android import activity
            from jnius import autoclass

            if not self._activity_bound:
                activity.bind(on_activity_result=self._on_android_activity_result)
                self._activity_bound = True

            PythonActivity = autoclass("org.kivy.android.PythonActivity")
            Intent = autoclass("android.content.Intent")

            intent = Intent(Intent.ACTION_GET_CONTENT)
            intent.setType("video/*")
            intent.addCategory(Intent.CATEGORY_OPENABLE)
            intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, True)

            JString = autoclass("java.lang.String")
            chooser = Intent.createChooser(intent, JString("Select Video(s)"))
            PythonActivity.mActivity.startActivityForResult(chooser, PICK_VIDEO_REQUEST_CODE)
        except Exception as e:
            self._show_popup("Gallery Picker Error", f"Could not open Gallery/Photos:\n{e}")

    def _open_android_logo_picker(self, on_picked_cb=None):
        self._logo_pick_cb = on_picked_cb
        if platform != "android":
            # Desktop fallback file chooser
            box = BoxLayout(orientation="vertical", spacing=dp(6))
            chooser = FileChooserListView(
                path=os.path.expanduser("~"),
                filters=["*.png", "*.jpg", "*.jpeg", "*.webp", "*.PNG", "*.JPG", "*.JPEG"],
            )
            box.add_widget(chooser)
            br = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(6))
            bok = Button(text="Select Logo", background_color=get_color_from_hex("#10b981"), bold=True)
            bcn = Button(text="Cancel", background_color=get_color_from_hex("#475569"))
            br.add_widget(bok)
            br.add_widget(bcn)
            box.add_widget(br)
            pop = Popup(title="Choose Logo (PNG / Photo)", content=box, size_hint=(0.92, 0.80))
            def _sel(*_):
                if chooser.selection and on_picked_cb:
                    on_picked_cb(chooser.selection[0])
                pop.dismiss()
            bok.bind(on_release=_sel)
            bcn.bind(on_release=pop.dismiss)
            pop.open()
            return
        try:
            from android import activity
            from jnius import autoclass
            if not self._activity_bound:
                activity.bind(on_activity_result=self._on_android_activity_result)
                self._activity_bound = True
            PythonActivity = autoclass("org.kivy.android.PythonActivity")
            Intent = autoclass("android.content.Intent")
            JString = autoclass("java.lang.String")
            intent = Intent(Intent.ACTION_GET_CONTENT)
            intent.setType("image/*")
            intent.addCategory(Intent.CATEGORY_OPENABLE)
            chooser = Intent.createChooser(intent, JString("Select Logo (PNG / Photo)"))
            PythonActivity.mActivity.startActivityForResult(chooser, PICK_LOGO_REQUEST_CODE)
        except Exception as e:
            self._show_popup("Logo Picker Error", f"Could not open Gallery/Photos:\n{e}")

    def _on_android_activity_result(self, request_code, result_code, intent):
        if request_code == PICK_LOGO_REQUEST_CODE:
            try:
                from jnius import autoclass
                Activity = autoclass("android.app.Activity")
                if result_code != Activity.RESULT_OK or intent is None:
                    return
                uri = intent.getData()
                if uri is None:
                    clip = intent.getClipData()
                    if clip is not None and clip.getItemCount() > 0:
                        uri = clip.getItemAt(0).getUri()
                if uri is None:
                    return
                self._set_status_threadsafe("Importing logo...")
                def _logo_worker():
                    try:
                        PythonActivity = autoclass("org.kivy.android.PythonActivity")
                        ctx = PythonActivity.mActivity
                        ldir = _picked_logos_dir(fallback_dir=self.user_data_dir)
                        lp = _copy_content_uri_to_local(ctx, uri, ldir)
                        cb = self._logo_pick_cb
                        def _done(*_):
                            if cb:
                                cb(lp)
                            else:
                                self.logo_config["path"] = lp
                                self.logo_config["enabled"] = True
                                self._save_config()
                            self._set_status_threadsafe(f"Logo loaded: {os.path.basename(lp)}")
                        Clock.schedule_once(_done, 0)
                    except Exception as err:
                        self._show_popup("Logo Import Error", str(err))
                threading.Thread(target=_logo_worker, daemon=True).start()
            except Exception as e:
                self._show_popup("Logo Error", str(e))
            return
        if request_code != PICK_VIDEO_REQUEST_CODE:
            return
        try:
            from jnius import autoclass
            Activity = autoclass("android.app.Activity")
            if result_code != Activity.RESULT_OK or intent is None:
                return

            uris = []
            clip = intent.getClipData()
            if clip is not None:
                count = clip.getItemCount()
                for i in range(count):
                    item = clip.getItemAt(i)
                    if item is not None and item.getUri() is not None:
                        uris.append(item.getUri())
            else:
                data_uri = intent.getData()
                if data_uri is not None:
                    uris.append(data_uri)

            if not uris:
                return

            self._set_status_threadsafe(f"Importing {len(uris)} video(s) from Gallery/Photos...")

            def _import_worker():
                PythonActivity = autoclass("org.kivy.android.PythonActivity")
                context = PythonActivity.mActivity
                out_dir = _picked_videos_dir(fallback_dir=self.user_data_dir)
                added = 0
                errors = []
                for idx, u in enumerate(uris, start=1):
                    try:
                        self._set_status_threadsafe(f"Loading video {idx}/{len(uris)} from Gallery/Photos...")
                        local_path = _copy_content_uri_to_local(context, u, out_dir)
                        if local_path and local_path not in self.video_paths:
                            def _append(lp=local_path):
                                self.video_paths.append(lp)
                                self.video_path = self.video_paths[0]
                                self.video_input.text = self.video_path
                                self._refresh_video_queue_ui()
                            Clock.schedule_once(lambda *_, f=_append: f())
                            added += 1
                    except Exception as err:
                        errors.append(str(err))

                if added:
                    self._set_status_threadsafe(f"Added {added} video(s) from Gallery/Photos!")
                if errors:
                    self._show_popup("Import Warning", "Some video(s) could not be imported:\n" + "\n".join(errors[:3]))

            threading.Thread(target=_import_worker, daemon=True).start()
        except Exception as e:
            self._show_popup("Import Error", str(e))

    def _show_file_picker_popup(self):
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
            self.btn_split_now.disabled = busy
            self.btn_dl_url.disabled = busy
            self.btn_stop.disabled = not busy
            if busy:
                self.keep_alive.acquire()
            else:
                self.keep_alive.release()
        Clock.schedule_once(_apply)

    def _set_status_threadsafe(self, msg):
        Clock.schedule_once(lambda *_: setattr(self.status_label, "text", str(msg)))

    def _set_progress_range(self, start_pct, end_pct, prefix=""):
        self._prog_start = float(start_pct)
        self._prog_end = float(end_pct)
        self._prog_prefix = str(prefix or "")

    def _set_progress_threadsafe(self, pct, status_text=None):
        val = max(0.0, min(100.0, float(pct)))
        def _apply(*_):
            self.progress_bar.value = val
            self.progress_pct_label.text = f"{int(round(val))}%"
            if status_text is not None:
                self.status_label.text = str(status_text)
        Clock.schedule_once(_apply)

    def _on_engine_progress(self, local_pct, label=""):
        span = max(0.0, self._prog_end - self._prog_start)
        overall = self._prog_start + (max(0.0, min(100.0, float(local_pct))) / 100.0) * span
        if label:
            msg = f"{self._prog_prefix}{label} ({int(round(overall))}%)"
        else:
            msg = None
        self._set_progress_threadsafe(overall, msg)

    def _show_popup(self, title, message, video_uri=None):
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
            btn_row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(8))
            popup = Popup(title=str(title), content=box, size_hint=(0.92, 0.58))
            if video_uri and platform == "android":
                btn_play = Button(
                    text="Watch Video",
                    background_color=get_color_from_hex("#10b981"),
                    bold=True,
                )
                btn_play.bind(on_release=lambda *_: _open_video_uri(video_uri))
                btn_row.add_widget(btn_play)
            btn_ok = Button(
                text="OK",
                background_color=get_color_from_hex("#3b82f6"),
                bold=True,
            )
            btn_ok.bind(on_release=popup.dismiss)
            btn_row.add_widget(btn_ok)
            box.add_widget(btn_row)
            popup.open()
        Clock.schedule_once(_open)

    def _open_subtitle_preview(self, *_):
        videos = [p for p in self.video_paths if p and os.path.isfile(p)]
        manual = self.video_input.text.strip()
        vid = videos[0] if videos else (manual if manual and os.path.isfile(manual) else "")
        if not vid:
            self._show_popup("No Video", "Tap '+ Add' to select a video first before previewing subtitles.")
            return

        preview_jpg = os.path.join(self.user_data_dir, "preview_frame.jpg")
        st = dict(self.sub_style)
        lg = dict(self.logo_config)
        try:
            _, dur, cur_t = self.engine.extract_preview_frame(vid, preview_jpg, time_sec=None)
            vw, vh = self.engine.get_video_dimensions(vid)
        except Exception as e:
            self._show_popup("Preview Error", str(e))
            return

        root = BoxLayout(orientation="vertical", spacing=dp(6), padding=dp(6))

        # Preview stage with draggable Khmer subtitle overlay
        stage_wrap = BoxLayout(padding=dp(2))
        stage = FloatLayout()
        img_widget = Image(
            source=preview_jpg,
            fit_mode="contain" if hasattr(Image, "fit_mode") else "scale-down",
            pos_hint={"x": 0, "y": 0},
            size_hint=(1, 1),
        )
        stage.add_widget(img_widget)

        sample_text = "Subtitle Preview (Khmer)"
        sub_box = DraggableSubtitleBox(
            text=sample_text,
            color=get_color_from_hex(st.get("color_hex", "#FFFF00")),
            bold=True,
            halign="center",
            valign="middle",
            size_hint=(None, None),
            size=(dp(260), dp(46)),
            padding=(dp(8), dp(4)),
        )
        logo_box = DraggableLogoBox(
            source=lg["path"] if lg.get("enabled") and lg.get("path") and os.path.isfile(lg["path"]) else "",
            fit_mode="contain" if hasattr(Image, "fit_mode") else "scale-down",
            size_hint=(None, None),
            size=(dp(80), dp(80)),
            opacity=1.0 if (lg.get("enabled") and lg.get("path") and os.path.isfile(lg["path"])) else 0.0,
        )
        stage.add_widget(logo_box)
        stage.add_widget(sub_box)
        stage_wrap.add_widget(stage)
        root.add_widget(stage_wrap)

        info_lbl = Label(
            text=f"Drag subtitle to move • Size: {int(st['font_size'])} • Pos: ({int(st['pos_x']*100)}%, {int(st['pos_y']*100)}%)",
            size_hint_y=None,
            height=dp(20),
            font_size="11sp",
            color=get_color_from_hex("#93c5fd"),
        )
        root.add_widget(info_lbl)

        def _stage_rect():
            sw, sh = stage.width, stage.height
            if sw <= 1 or sh <= 1:
                return stage.x, stage.y, max(1.0, sw), max(1.0, sh)
            # Prefer the actual extracted preview JPEG texture aspect ratio (always matches FFmpeg display output!)
            tw, th = img_widget.texture_size
            eff_w = float(tw) if (tw and th and tw > 10 and th > 10) else float(vw)
            eff_h = float(th) if (tw and th and tw > 10 and th > 10) else float(vh)
            aspect = eff_w / max(1.0, eff_h)
            if sw / sh > aspect:
                rh = sh
                rw = rh * aspect
            else:
                rw = sw
                rh = rw / aspect
            rx = stage.x + (sw - rw) * 0.5
            ry = stage.y + (sh - rh) * 0.5
            return rx, ry, rw, rh

        def _update_info_and_save_pos():
            rx, ry, rw, rh = _stage_rect()
            # Keep inside exact video rect
            sub_box.center_x = max(rx + sub_box.width * 0.5, min(rx + rw - sub_box.width * 0.5, sub_box.center_x))
            sub_box.center_y = max(ry + sub_box.height * 0.5, min(ry + rh - sub_box.height * 0.5, sub_box.center_y))
            px = max(0.05, min(0.95, (sub_box.center_x - rx) / max(1.0, rw)))
            py = max(0.05, min(0.95, (ry + rh - sub_box.center_y) / max(1.0, rh)))
            st["pos_x"] = round(px, 3)
            st["pos_y"] = round(py, 3)
            info_lbl.text = f"Drag subtitle/logo • Sub: ({int(px*100)}%, {int(py*100)}%) • Logo: ({int(lg['pos_x']*100)}%, {int(lg['pos_y']*100)}%)"

        sub_box._on_move_cb = _update_info_and_save_pos

        def _apply_sub_visual(*_):
            rx, ry, rw, rh = _stage_rect()
            fs_px = max(dp(10), float(st["font_size"]) * (rh / 720.0))
            sub_box.font_size = fs_px
            sub_box.color = get_color_from_hex(st.get("color_hex", "#FFFF00"))
            sub_box.text_size = (max(dp(120), rw * 0.88), None)
            sub_box.texture_update()
            tw, th = sub_box.texture_size
            sub_box.size = (max(dp(80), min(rw * 0.96, tw + dp(16))), max(dp(26), th + dp(10)))
            sub_box.center_x = rx + st["pos_x"] * rw
            sub_box.center_y = ry + (1.0 - st["pos_y"]) * rh
            info_lbl.text = f"Drag subtitle to move • Size: {int(st['font_size'])} • Pos: ({int(st['pos_x']*100)}%, {int(st['pos_y']*100)}%)"

        def _update_logo_pos():
            rx, ry, rw, rh = _stage_rect()
            # Keep inside exact video rect
            logo_box.center_x = max(rx + logo_box.width * 0.5, min(rx + rw - logo_box.width * 0.5, logo_box.center_x))
            logo_box.center_y = max(ry + logo_box.height * 0.5, min(ry + rh - logo_box.height * 0.5, logo_box.center_y))
            lx = max(0.02, min(0.98, (logo_box.center_x - rx) / max(1.0, rw)))
            ly = max(0.02, min(0.98, (ry + rh - logo_box.center_y) / max(1.0, rh)))
            lg["pos_x"] = round(lx, 3)
            lg["pos_y"] = round(ly, 3)
            info_lbl.text = f"Drag subtitle/logo • Sub: ({int(st['pos_x']*100)}%, {int(st['pos_y']*100)}%) • Logo: ({int(lx*100)}%, {int(ly*100)}%)"

        logo_box._on_move_cb = _update_logo_pos

        def _apply_logo_visual(*_):
            has_lg = bool(lg.get("enabled") and lg.get("path") and os.path.isfile(lg["path"]))
            if not has_lg:
                logo_box.opacity = 0.0
                return
            rx, ry, rw, rh = _stage_rect()
            logo_box.opacity = 1.0
            if logo_box.source != lg["path"]:
                logo_box.source = lg["path"]
                logo_box.reload()
            lw = max(dp(24), rw * float(lg.get("size_frac", 0.16)))
            tex = logo_box.texture
            if tex and tex.width > 0 and tex.height > 0:
                lh = lw * (float(tex.height) / float(tex.width))
            else:
                lh = lw
            logo_box.size = (lw, lh)
            logo_box.center_x = rx + float(lg.get("pos_x", 0.85)) * rw
            logo_box.center_y = ry + (1.0 - float(lg.get("pos_y", 0.10))) * rh

        def _apply_all_visual(*_):
            _apply_sub_visual()
            _apply_logo_visual()

        stage.bind(size=lambda *_: Clock.schedule_once(_apply_all_visual, 0))
        stage.bind(pos=lambda *_: Clock.schedule_once(_apply_all_visual, 0))

        # Seek slider
        seek_row = BoxLayout(size_hint_y=None, height=dp(30), spacing=dp(6))
        seek_row.add_widget(Label(text="Frame", size_hint_x=None, width=dp(44), font_size="11sp"))
        seek_slider = Slider(min=0.0, max=max(1.0, dur), value=min(cur_t, max(1.0, dur)))
        btn_refresh = Button(text="Load", size_hint_x=None, width=dp(58), font_size="11sp", background_color=get_color_from_hex("#0284c7"))

        def _refresh_frame(*_):
            try:
                self.engine.extract_preview_frame(vid, preview_jpg, time_sec=seek_slider.value)
                img_widget.reload()
            except Exception as e:
                self._set_status_threadsafe(f"Preview frame error: {e}")

        btn_refresh.bind(on_release=_refresh_frame)
        seek_row.add_widget(seek_slider)
        seek_row.add_widget(btn_refresh)
        root.add_widget(seek_row)

        # Size slider
        size_row = BoxLayout(size_hint_y=None, height=dp(30), spacing=dp(6))
        size_row.add_widget(Label(text="Size", size_hint_x=None, width=dp(44), font_size="11sp"))
        size_slider = Slider(min=12, max=48, value=float(st["font_size"]), step=1)
        size_val = Label(text=str(int(st["font_size"])), size_hint_x=None, width=dp(34), font_size="12sp", bold=True)

        def _on_size(_inst, val):
            st["font_size"] = int(round(val))
            size_val.text = str(st["font_size"])
            _apply_sub_visual()

        size_slider.bind(value=_on_size)
        size_row.add_widget(size_slider)
        size_row.add_widget(size_val)
        root.add_widget(size_row)

        # Logo size slider + Pick / Remove buttons
        logo_row = BoxLayout(size_hint_y=None, height=dp(34), spacing=dp(5))
        logo_row.add_widget(Label(text="Logo", size_hint_x=None, width=dp(38), font_size="11sp"))
        logo_slider = Slider(min=6, max=45, value=round(float(lg.get("size_frac", 0.16)) * 100), step=1)
        logo_val = Label(text=f"{int(round(float(lg.get('size_frac', 0.16)) * 100))}%", size_hint_x=None, width=dp(36), font_size="11sp", bold=True)

        def _on_logo_size(_inst, val):
            lg["size_frac"] = round(float(val) / 100.0, 3)
            logo_val.text = f"{int(round(val))}%"
            _apply_logo_visual()

        logo_slider.bind(value=_on_logo_size)
        btn_pick_lg = Button(text="Pick Logo", size_hint_x=None, width=dp(78), font_size="11sp", background_color=get_color_from_hex("#d97706"), bold=True)
        btn_rm_lg = Button(text="Clear", size_hint_x=None, width=dp(50), font_size="11sp", background_color=get_color_from_hex("#b91c1c"), bold=True)

        def _on_logo_picked(lp):
            lg["path"] = lp
            lg["enabled"] = True
            Clock.schedule_once(_apply_logo_visual, 0.1)

        btn_pick_lg.bind(on_release=lambda *_: self._open_android_logo_picker(_on_logo_picked))
        btn_rm_lg.bind(on_release=lambda *_: (lg.__setitem__("enabled", False), lg.__setitem__("path", ""), _apply_logo_visual()))
        logo_row.add_widget(logo_slider)
        logo_row.add_widget(logo_val)
        logo_row.add_widget(btn_pick_lg)
        logo_row.add_widget(btn_rm_lg)
        root.add_widget(logo_row)

        # Color chips + Center button
        color_row = BoxLayout(size_hint_y=None, height=dp(34), spacing=dp(5))
        for label_c, hex_c in [("Yellow", "#FFFF00"), ("White", "#FFFFFF"), ("Cyan", "#00FFFF"), ("Green", "#00FF00")]:
            bc = Button(
                text=label_c,
                font_size="11sp",
                background_color=get_color_from_hex(hex_c),
                color=(0, 0, 0, 1),
                bold=True,
            )
            bc.bind(on_release=lambda _b, hc=hex_c: (st.__setitem__("color_hex", hc), _apply_sub_visual()))
            color_row.add_widget(bc)

        btn_center = Button(text="Center X", font_size="11sp", background_color=get_color_from_hex("#475569"), bold=True)
        btn_center.bind(on_release=lambda *_: (st.__setitem__("pos_x", 0.5), _apply_sub_visual()))
        color_row.add_widget(btn_center)
        root.add_widget(color_row)

        # Save / Close buttons
        act_row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(8))
        popup = Popup(title="Preview Video & Move/Resize Subtitles", content=root, size_hint=(0.96, 0.90))

        def _save_and_close(*_):
            self.sub_style = dict(st)
            self.logo_config = dict(lg)
            self.burn_sub_cb.active = True
            self._save_config()
            self._set_status_threadsafe(
                f"Subtitle saved: Size {st['font_size']}, Pos ({int(st['pos_x']*100)}%, {int(st['pos_y']*100)}%)"
            )
            popup.dismiss()

        btn_save = Button(text="Save & Enable Burn", background_color=get_color_from_hex("#10b981"), bold=True)
        btn_close = Button(text="Cancel", size_hint_x=None, width=dp(90), background_color=get_color_from_hex("#475569"))
        btn_save.bind(on_release=_save_and_close)
        btn_close.bind(on_release=popup.dismiss)
        act_row.add_widget(btn_save)
        act_row.add_widget(btn_close)
        root.add_widget(act_row)

        popup.open()
        Clock.schedule_once(_apply_all_visual, 0.15)

    def _open_download_url_popup(self, *_):
        if self.is_busy:
            self._set_status_threadsafe("Wait for current task to finish first.")
            return
        box = BoxLayout(orientation="vertical", spacing=dp(8), padding=dp(10))
        box.add_widget(Label(
            text="Paste YouTube or Bilibili video URL:",
            size_hint_y=None,
            height=dp(24),
            font_size="12sp",
            color=get_color_from_hex("#cbd5e1"),
            halign="left",
        ))
        url_row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(6))
        url_input = TextInput(
            text="",
            hint_text="https://youtu.be/... or https://b23.tv/...",
            multiline=False,
            background_color=get_color_from_hex("#0b1120"),
            foreground_color=get_color_from_hex("#f8fafc"),
        )
        btn_paste = Button(
            text="Paste",
            size_hint_x=None,
            width=dp(70),
            background_color=get_color_from_hex("#0284c7"),
            bold=True,
            font_size="12sp",
        )
        def _do_paste(*_):
            try:
                txt = (Clipboard.paste() or "").strip()
            except Exception:
                txt = ""
            if txt:
                url_input.text = txt
        btn_paste.bind(on_release=_do_paste)
        url_row.add_widget(url_input)
        url_row.add_widget(btn_paste)
        box.add_widget(url_row)

        act_row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(8))
        btn_dl = Button(
            text="Download & Add",
            background_color=get_color_from_hex("#10b981"),
            bold=True,
        )
        btn_cancel = Button(
            text="Cancel",
            size_hint_x=None,
            width=dp(90),
            background_color=get_color_from_hex("#475569"),
        )
        act_row.add_widget(btn_dl)
        act_row.add_widget(btn_cancel)
        box.add_widget(act_row)

        popup = Popup(title="Download YouTube / Bilibili", content=box, size_hint=(0.94, 0.36))

        def _go(*_):
            url = url_input.text.strip()
            if not url:
                self._set_status_threadsafe("Paste a YouTube or Bilibili URL first.")
                return
            popup.dismiss()
            self.engine.reset_cancel()
            self._set_progress_range(0, 100, "")
            self._set_progress_threadsafe(0, "Starting download...")
            self._set_busy(True)

            def _dl_worker():
                try:
                    out_dir = _picked_videos_dir(fallback_dir=self.user_data_dir)
                    mp4_path, title = self.engine.download_video_url(url, out_dir)
                    def _add_to_queue(*_):
                        if mp4_path not in self.video_paths:
                            self.video_paths.append(mp4_path)
                        self.video_path = self.video_paths[0]
                        self.video_input.text = self.video_path
                        self._refresh_video_queue_ui()
                    Clock.schedule_once(_add_to_queue, 0)
                    saved, warns, uris = _export_to_public_downloads([mp4_path])
                    msg = f"Downloaded: {title}\nAdded to queue ready to dub!"
                    if saved:
                        msg += f"\n\nSaved to Gallery / Movies:\n{saved[-1]}"
                    self._set_progress_threadsafe(100, "Download complete! Added to queue.")
                    self._show_popup("Download Done", msg, video_uri=uris[-1] if uris else None)
                except InterruptedError:
                    self._set_status_threadsafe("Download cancelled.")
                except Exception as e:
                    self._set_status_threadsafe("Download failed.")
                    self._show_popup("Download Error", str(e))
                finally:
                    self._set_busy(False)

            threading.Thread(target=_dl_worker, daemon=True).start()

        btn_dl.bind(on_release=_go)
        btn_cancel.bind(on_release=popup.dismiss)
        popup.open()

    def _start_check_update(self, *_):
        if self.is_busy:
            self._set_status_threadsafe("Wait for current task to finish first.")
            return
        self.btn_check_update.disabled = True
        self._set_status_threadsafe("Checking GitHub for updates...")

        def _worker():
            import ssl
            import urllib.request
            updated = []
            errors = []
            try:
                ca = certifi.where()
                ctx = ssl.create_default_context(cafile=ca)
            except Exception:
                ctx = None

            base_dir = os.environ.get("KHMERDUB_APP_DIR") or _APP_DIR
            remote_dir = None
            for cand in (
                os.path.join(base_dir, "remote_code"),
                os.path.join(os.path.expanduser("~"), "khmerdub_remote_code"),
            ):
                try:
                    os.makedirs(cand, exist_ok=True)
                    remote_dir = cand
                    break
                except Exception:
                    continue

            if not remote_dir:
                Clock.schedule_once(lambda *_: setattr(self.btn_check_update, "disabled", False))
                self._show_popup("Update Error", "Could not create writable folder for updates.")
                return

            for fname, url in (("dub_engine.py", GITHUB_ENGINE_URL), ("app_main.py", GITHUB_MAIN_URL)):
                try:
                    req = urllib.request.Request(
                        url,
                        headers={"User-Agent": "KhmerDubUpdater/1.0", "Cache-Control": "no-cache"},
                    )
                    if ctx is not None:
                        resp_ctx = urllib.request.urlopen(req, timeout=15, context=ctx)
                    else:
                        resp_ctx = urllib.request.urlopen(req, timeout=15)
                    with resp_ctx as resp:
                        new_code = resp.read().decode("utf-8")
                    if len(new_code.strip()) < 200:
                        errors.append(f"{fname}: empty response")
                        continue
                    compile(new_code, fname, "exec")

                    target_p = os.path.join(remote_dir, fname)
                    old_code = None
                    if os.path.isfile(target_p):
                        with open(target_p, "r", encoding="utf-8", errors="replace") as rf:
                            old_code = rf.read()
                    elif os.path.isfile(os.path.join(base_dir, fname)):
                        with open(os.path.join(base_dir, fname), "r", encoding="utf-8", errors="replace") as rf:
                            old_code = rf.read()

                    if old_code != new_code:
                        tmp_p = target_p + ".tmp"
                        with open(tmp_p, "w", encoding="utf-8") as wf:
                            wf.write(new_code)
                        os.replace(tmp_p, target_p)
                        updated.append(fname)
                except Exception as e:
                    errors.append(f"{fname}: {e}")

            Clock.schedule_once(lambda *_: setattr(self.btn_check_update, "disabled", False))
            if updated:
                if platform == "android":
                    self._set_status_threadsafe("Updated! Restarting app...")
                    Clock.schedule_once(lambda *_: _restart_android_app(), 1.2)
                else:
                    self._set_status_threadsafe("Update ready! Restart app to apply.")
                    self._show_popup(
                        "Update Downloaded",
                        "Updated from GitHub:\n- " + "\n- ".join(updated)
                        + "\n\nClose and reopen the app to apply the new version.",
                    )
            elif errors:
                self._set_status_threadsafe("Update check failed.")
                self._show_popup("Update Error", "\n".join(errors))
            else:
                self._set_status_threadsafe("Already up to date!")
                self._show_popup("Up to Date", "You already have the latest version from GitHub.")

        threading.Thread(target=_worker, daemon=True).start()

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
        self._set_progress_range(0, 100, "")
        self._set_progress_threadsafe(0, "Starting Whisper model download...")
        self._set_busy(True)

        def _worker():
            try:
                path = self.engine.download_whisper_model(w_model, model_dir=model_dir)
                self._set_progress_threadsafe(100, "Whisper model downloaded! (100%)")
                self._show_popup("Model Ready", f"Saved offline model:\n{path}")
            except InterruptedError:
                self._set_status_threadsafe("Cancelled.")
            except Exception as e:
                self._set_status_threadsafe("Model download failed.")
                self._show_popup("Download Error", str(e))
            finally:
                self._set_busy(False)

        threading.Thread(target=_worker, daemon=True).start()

    def _start_split_now(self, *_):
        if self.is_busy:
            return
        videos = [p for p in self.video_paths if p and os.path.isfile(p)]
        manual = self.video_input.text.strip()
        if not videos and manual and os.path.isfile(manual):
            videos = [manual]
        if not videos:
            self._show_popup("No Videos", "Tap '+ Add' to select 1 or more videos first.")
            return
        chunk_mins = parse_split_minutes(self.split_video_spinner.text)
        if chunk_mins <= 0:
            self._show_popup("Select Split Duration", "Choose 1 min, 3 min, 5 min, 10 min, 15 min, or 20 min first.")
            return

        out_dir = _app_writable_output_dir(fallback_dir=self.user_data_dir)
        self._save_config()
        self.engine.reset_cancel()
        self._set_progress_range(0, 100, "")
        self._set_progress_threadsafe(0, f"Splitting {len(videos)} video(s) every {chunk_mins} min...")
        self._set_busy(True)

        def _worker():
            all_parts = []
            exported = []
            warns_all = []
            uris_all = []
            try:
                total = len(videos)
                for idx, vid in enumerate(videos, start=1):
                    vname = os.path.basename(vid)
                    p0 = ((idx - 1) / total) * 90.0
                    p1 = (idx / total) * 90.0
                    self._set_progress_range(p0, p1, f"[{idx}/{total}] ")
                    self._set_progress_threadsafe(p0, f"[{idx}/{total}] Splitting {vname}...")
                    parts = self.engine.split_video(vid, out_dir, chunk_minutes=chunk_mins)
                    # Only export newly created split files (skip if already shorter than chunk)
                    new_parts = [p for p in parts if os.path.abspath(p) != os.path.abspath(vid)]
                    all_parts.extend(new_parts if new_parts else parts)
                    if new_parts:
                        saved, warns, uris = _export_to_public_downloads(new_parts)
                        exported.extend(saved)
                        warns_all.extend(warns)
                        uris_all.extend(uris)

                lines = [f"Split complete ({chunk_mins} min parts): {len(all_parts)} file(s)"]
                if exported:
                    lines.append("\nSaved to Gallery / Movies:\n" + "\n".join(exported[-10:]))
                if warns_all:
                    lines.append("\nNotes:\n" + "\n".join(warns_all[-3:]))
                self._set_progress_threadsafe(100, f"Split done! ({len(all_parts)} part(s)) — 100%")
                self._show_popup(
                    "Split Done",
                    "\n".join(lines),
                    video_uri=uris_all[0] if uris_all else None,
                )
            except InterruptedError:
                self._set_status_threadsafe("Split cancelled.")
            except Exception as e:
                self._set_status_threadsafe("Split failed.")
                self._show_popup("Split Error", f"ERROR Split: {e}\n{traceback.format_exc()[-350:]}")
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
        style = self.default_style
        key = self.api_key_input.text.strip()
        model = self.gemini_model
        voice_mode = self.default_voice_mode
        smart_rate_mode = self.default_smart_rate
        orig_volume, duck_mute_pad = parse_orig_duck_mode(self.default_orig_duck)
        split_mins = parse_split_minutes(self.split_video_spinner.text)
        burn = bool(self.burn_sub_cb.active)
        merge_all = bool(self.merge_all_cb.active)
        out_dir = _app_writable_output_dir(fallback_dir=self.user_data_dir)

        self._save_config()
        self.engine.reset_cancel()
        self._set_progress_range(0, 100, "")
        self._set_progress_threadsafe(0, f"Auto Batch started ({len(videos)} video(s))...")
        self._set_busy(True)

        def _worker():
            rendered_mp4s = []
            exported_all = []
            export_warnings = []
            exported_video_uris = []
            split_input_parts = []
            try:
                # If a split duration is selected, split FIRST and run batch ONLY on the split parts
                # (do NOT run Auto Batch on the original unsplit video).
                run_videos = list(videos)
                if split_mins > 0:
                    pre_span = 12.0
                    work_videos = []
                    for s_idx, orig_vid in enumerate(run_videos, start=1):
                        s_name = os.path.basename(orig_vid)
                        p0 = ((s_idx - 1) / max(1, len(run_videos))) * pre_span
                        p1 = (s_idx / max(1, len(run_videos))) * pre_span
                        self._set_progress_range(p0, p1, f"Split [{s_idx}/{len(run_videos)}] ")
                        self._set_progress_threadsafe(p0, f"Splitting {s_name} ({split_mins} min)...")
                        parts = self.engine.split_video(orig_vid, out_dir, chunk_minutes=split_mins)
                        new_parts = [p for p in parts if os.path.abspath(p) != os.path.abspath(orig_vid)]
                        if new_parts:
                            split_input_parts.extend(new_parts)
                            work_videos.extend(new_parts)
                        else:
                            work_videos.append(orig_vid)
                    run_videos = work_videos
                    base_offset = pre_span
                else:
                    base_offset = 0.0

                total = len(run_videos)
                will_merge = merge_all and total >= 2
                end_cap = 92.0 if will_merge else 100.0
                batch_span = end_cap - base_offset
                per_vid = batch_span / max(1, total)

                for idx, vid in enumerate(run_videos, start=1):
                    vname = os.path.basename(vid)
                    v_base = base_offset + (idx - 1) * per_vid
                    prefix = f"[{idx}/{total}] "

                    # 1. Transcribe (0% - 30% of this video)
                    t_start = v_base
                    t_end = v_base + per_vid * 0.30
                    self._set_progress_range(t_start, t_end, prefix)
                    self._set_progress_threadsafe(t_start, f"{prefix}Transcribing {vname}... ({int(round(t_start))}%)")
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

                    # 2. Translate (30% - 55% of this video)
                    tr_start = t_end
                    tr_end = v_base + per_vid * 0.55
                    self._set_progress_range(tr_start, tr_end, prefix)
                    self._set_progress_threadsafe(tr_start, f"{prefix}Translating {vname}... ({int(round(tr_start))}%)")
                    km = self.engine.translate_with_google(
                        orig,
                        engine_name=trans_eng,
                        api_key=key,
                        model_name=model,
                        style_name=style,
                    )

                    # 3. Render (55% - 95% of this video)
                    r_start = tr_end
                    r_end = v_base + per_vid * 0.95
                    self._set_progress_range(r_start, r_end, prefix)
                    self._set_progress_threadsafe(r_start, f"{prefix}Rendering {vname}... ({int(round(r_start))}%)")
                    res = self.engine.render_dub(
                        video_path=vid,
                        khmer_text=km,
                        out_dir=out_dir,
                        voice_mode=voice_mode,
                        burn_subtitles=burn,
                        smart_rate_mode=smart_rate_mode,
                        orig_volume=orig_volume,
                        duck_mute_pad=duck_mute_pad,
                        sub_style=dict(self.sub_style),
                        logo_config=dict(self.logo_config),
                    )
                    if res.get("video"):
                        rendered_mp4s.append(res["video"])

                    # 4. Export to Gallery / Downloads (95% - 100% of this video)
                    e_start = r_end
                    e_end = v_base + per_vid
                    self._set_progress_range(e_start, e_end, prefix)
                    self._set_progress_threadsafe(e_start, f"{prefix}Exporting {vname}... ({int(round(e_start))}%)")
                    saved, warns, uris = _export_to_public_downloads(
                        [res.get("video")],
                    )
                    exported_all.extend(saved)
                    export_warnings.extend(warns)
                    exported_video_uris.extend(uris)

                merged_path = None
                if merge_all and len(rendered_mp4s) >= 2:
                    self._set_progress_range(92, 98, "")
                    self._set_progress_threadsafe(92, f"Merging all {len(rendered_mp4s)} videos... (92%)")
                    first_stem = os.path.splitext(os.path.basename(run_videos[0]))[0]
                    merged_target = os.path.join(out_dir, f"{first_stem}_merged_{len(rendered_mp4s)}vids_khmer.mp4")
                    merged_path = self.engine.merge_videos(rendered_mp4s, merged_target)
                    self._set_progress_threadsafe(98, "Exporting merged video... (98%)")
                    saved, warns, uris = _export_to_public_downloads([merged_path])
                    exported_all.extend(saved)
                    export_warnings.extend(warns)
                    exported_video_uris.extend(uris)

                summary_lines = [f"Completed {len(rendered_mp4s)}/{total} video(s)!"]
                if split_input_parts:
                    summary_lines.append(f"Auto-split first into {len(split_input_parts)} part(s) ({split_mins} min each) and dubbed only the parts.")
                if exported_all:
                    summary_lines.append("\nSaved to Gallery / Movies:\n" + "\n".join(exported_all[-8:]))
                elif rendered_mp4s:
                    summary_lines.append("\nSaved in app folder:\n" + "\n".join(rendered_mp4s[-4:]))
                if merged_path:
                    summary_lines.append(f"\nMerged video:\n{os.path.basename(merged_path)}")
                if export_warnings:
                    summary_lines.append("\nNotes:\n" + "\n".join(export_warnings[-3:]))

                last_video_uri = exported_video_uris[-1] if exported_video_uris else None
                self._set_progress_threadsafe(100, f"Done! ({len(rendered_mp4s)}/{total}) — 100%")
                self._show_popup("Auto Batch Done", "\n".join(summary_lines), video_uri=last_video_uri)
            except InterruptedError:
                self._set_status_threadsafe("Auto Batch cancelled.")
            except Exception as e:
                err = f"ERROR Auto Batch: {e}\n{traceback.format_exc()[-400:]}"
                self._set_status_threadsafe("Auto Batch failed.")
                self._show_popup("Auto Batch Error", err)
            finally:
                for sp in split_input_parts:
                    try:
                        if sp and os.path.isfile(sp):
                            os.remove(sp)
                    except OSError:
                        pass
                self._set_busy(False)

        threading.Thread(target=_worker, daemon=True).start()


if __name__ == "__main__":
    KhmerDubApp().run()