[app]

title = KhmerDub Studio Mobile
package.name = khmerdubstudio
package.domain = com.khmerdub

source.dir = .
source.include_exts = py,png,jpg,kv,atlas,json,ttf,so
version = 1.1.4

requirements = python3,kivy,requests,urllib3,certifi,idna,aiohttp,aiohappyeyeballs,aiosignal,async-timeout,attrs,frozenlist,multidict,propcache,yarl,edge-tts>=7.3.1,tabulate,typing_extensions,pyjnius,yt-dlp
orientation = portrait
fullscreen = 0
android.permissions = INTERNET,ACCESS_NETWORK_STATE,WAKE_LOCK,READ_EXTERNAL_STORAGE,WRITE_EXTERNAL_STORAGE,READ_MEDIA_VIDEO,READ_MEDIA_AUDIO,READ_MEDIA_VISUAL_USER_SELECTED
android.api = 35
android.minapi = 24
android.ndk = 27d
android.archs = arm64-v8a, armeabi-v7a
android.sdk_path = /usr/local/lib/android/sdk
android.ndk_path = /usr/local/lib/android/sdk/ndk/27.3.13750724
android.skip_update = True
android.accept_sdk_license = True
android.allow_backup = True

# Keep p4a explicitly on master so cached builds aren't wiped
p4a.branch = master

# Override p4a's outdated aiohttp 3.8.3 C-extension recipe with pure-Python aiohttp 3.14.5
p4a.local_recipes = ./p4a_recipes

# Bundle prebuilt FFmpeg as a native .so so Android 10+ allows executing it (no Termux needed)
android.add_libs_arm64_v8a = libs/arm64-v8a/*.so
android.add_libs_armeabi_v7a = libs/armeabi-v7a/*.so
android.extract_native_libs = True

[buildozer]
log_level = 2
warn_on_root = 1
