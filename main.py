[app]

# (str) Title of your application
title = Quantum Turf V9

# (str) Package name
package.name = quantumturfv9

# (str) Package domain (needed for android packaging)
package.domain = org.aziztred.quantumturf

# (str) Source code where the main.py live
source.dir = .

# (list) Source files to include (let empty to include all the files)
source.include_exts = py,png,jpg,kv,atlas,json,csv,db,sqlite,sqlite3,pkl

# (str) Application versioning (method 1)
version = 9.0

# (str) Application versioning (method 2)
# version.regex = __version__ = ['"](.*)['"]
# version.filename = %(source.dir)s/main.py

# (list) Application requirements
# comma separated e.g. requirements = sqlite3,kivy
requirements = python3,kivy,flask,scikit-learn,pandas,numpy,requests,urllib3,pyjnius,certifi,charset-normalizer,idna,joblib,threadpoolctl,scipy

# (str) Custom source folders for requirements
# requirements.source.kivy = ../../kivy

# (list) Garden requirements
#garden_requirements =

# (str) Presplash of the application
#presplash.filename = %(source.dir)s/data/presplash.png

# (str) Icon of the application
#icon.filename = %(source.dir)s/data/icon.png

# (str) Supported orientation (one of landscape, sensorLandscape, portrait or all)
orientation = portrait

# (list) List of service to declare
#services = NAME:PATH_TO_FILE

#
# OSX Specific
#

#
# Android specific
#

# (bool) Indicate if the application should be fullscreen or not
fullscreen = 0

# (string) Presplash background color (for android presplash)
# Supported formats are #RRGGBB #AARRGGBB or one of the following names:
# red, blue, green, black, white, gray, cyan, magenta, yellow, lightgray,
# darkgray, grey, lightgrey, darkgrey, aqua, fuchsia, lime, maroon, navy,
# purple, silver, teal.
android.presplash_color = #0f172a

# (string)染 Background color for notification (Android 5.0+)
# android.presplash_color = #0f172a

# (list) Permissions
android.permissions = INTERNET,ACCESS_NETWORK_STATE,READ_EXTERNAL_STORAGE,WRITE_EXTERNAL_STORAGE

# (int) Target Android API, should be as high as possible.
android.api = 33

# (int) Minimum API your APK will support.
android.minapi = 21

# (int) Android SDK version to use
#android.sdk = 20

# (str) Android NDK version to use
#android.ndk = 25b

# (bool) Use --private data storage (True) or --dir public storage (False)
#android.private_storage = True

# (str) Android NDK directory (if empty, it will be automatically downloaded.)
#android.ndk_path =

# (str) Android SDK directory (if empty, it will be automatically downloaded.)
#android.sdk_path =

# (str) Android ant directory (if empty, it will be automatically downloaded.)
#android.ant_path =

# (bool) If True, then skip trying to update the Android sdk
# This can be useful to avoid Internet access or save time
# android.skip_update = False

# (bool) If True, then automatically accept SDK license
# agreements. This is intended for automation only.
android.accept_sdk_license = True

# (str) Android entry point, default is ok for Kivy-based app
#android.entrypoint = org.kivy.android.PythonActivity

# (list) Pattern to allow for the app to load from
# android.allow_class_aars =

# (list) The Android archs to build for, choices: armeabi-v7a, arm64-v8a, x86, x86_64
android.archs = arm64-v8a

# (bool) enables Android auto backup feature (Android API >=23)
android.allow_backup = True

# (str) XML file for custom manifest additions
# android.add_manifest_xml =

# (str) XML file for custom build.gradle additions
# android.add_gradle_dependencies =

# (str) Java class to add as an Android Activity lifecycle listener.
#android.add_activity_lifecycle_listener =

# (str) Python for android branch to use, checkoutMaster or checkoutDevelop
#p4a.branch = master

# (str) The format used to package the app for release mode (aab or apk or aar)
android.release_artifact = apk

# (str) The format used to package the app for debug mode (apk or aar)
android.debug_artifact = apk

#
# iOS specific
#

# (str) Path to a custom iphoneos Provisioning Profile
#ios.codesign.allowed = false

[buildozer]

# (int) Log level (0 = error only, 1 = info, 2 = debug (with command output))
log_level = 2

# (int) Display warning if buildozer is run as root (0 = no, 1 = yes)
warn_on_root = 1

# (str) Path to build directory (eg. /tmp/buildozer)
#build_dir = ./.buildozer

# (str) Path to build output (eg. ./bin)
#bin_dir = ./bin
