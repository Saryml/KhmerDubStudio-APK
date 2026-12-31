"""
Online GitHub Auto-Updater Launcher for Video Translator AI by SARY
Repo: https://github.com/Saryml/KhmerDubStudio-APK/tree/main

How it works:
- On every app launch, checks GitHub for updated app_main.py and dub_engine.py.
- Only saves a downloaded file if Python compile() succeeds (never breaks the app).
- Falls back cleanly to the cached/bundled APK files if offline or GitHub is unreachable.
"""

import os
import ssl
import sys
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("KHMERDUB_APP_DIR", BASE_DIR)

MAIN_URL = "https://raw.githubusercontent.com/Saryml/KhmerDubStudio-APK/main/app_main.py"
ENGINE_URL = "https://raw.githubusercontent.com/Saryml/KhmerDubStudio-APK/main/dub_engine.py"

try:
    import certifi
    _ca = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", _ca)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", _ca)
    _SSL_CTX = ssl.create_default_context(cafile=_ca)
except Exception:
    _SSL_CTX = None


def _pick_remote_dir():
    for cand in (
        os.path.join(BASE_DIR, "remote_code"),
        os.path.join(os.path.expanduser("~"), "khmerdub_remote_code"),
    ):
        try:
            os.makedirs(cand, exist_ok=True)
            test_f = os.path.join(cand, ".write_test")
            with open(test_f, "w", encoding="utf-8") as tf:
                tf.write("ok")
            os.remove(test_f)
            return cand
        except Exception:
            continue
    return None


def _fetch_if_valid(url, target_path, timeout=8):
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "KhmerDubUpdater/1.0", "Cache-Control": "no-cache"},
        )
        if _SSL_CTX is not None:
            resp_ctx = urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX)
        else:
            resp_ctx = urllib.request.urlopen(req, timeout=timeout)
        with resp_ctx as resp:
            code = resp.read().decode("utf-8")
        if len(code.strip()) < 200:
            return False
        compile(code, os.path.basename(target_path), "exec")
        tmp = target_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(code)
        os.replace(tmp, target_path)
        return True
    except Exception:
        return False


def _load_and_run():
    remote_dir = _pick_remote_dir()
    if remote_dir:
        _fetch_if_valid(ENGINE_URL, os.path.join(remote_dir, "dub_engine.py"))
        _fetch_if_valid(MAIN_URL, os.path.join(remote_dir, "app_main.py"))
        if remote_dir not in sys.path:
            sys.path.insert(0, remote_dir)

    import app_main
    app_main.KhmerDubApp().run()


if __name__ == "__main__":
    _load_and_run()