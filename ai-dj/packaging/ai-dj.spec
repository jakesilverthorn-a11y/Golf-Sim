# PyInstaller recipe for the AI DJ desktop app.
# Build from the ai-dj folder:  pyinstaller packaging/ai-dj.spec --noconfirm
# Produces dist/AI DJ/ (Windows, Linux) or dist/AI DJ.app (macOS).

import sys

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

datas = collect_data_files("djai")
datas += collect_data_files("librosa")
datas += collect_data_files("imageio_ffmpeg")
datas += collect_data_files("faster_whisper")  # its voice detector
datas += copy_metadata("librosa") + copy_metadata("imageio_ffmpeg")

binaries = collect_dynamic_libs("onnxruntime") + collect_dynamic_libs("pedalboard") + collect_dynamic_libs("ctranslate2")

hiddenimports = collect_submodules("librosa") + collect_submodules("djai") + collect_submodules("pedalboard") + ["faster_whisper", "ctranslate2"]
hiddenimports += ["sklearn.utils._typedefs", "sklearn.neighbors._partition_nodes"]

excludes = ["torch", "transformers", "tensorflow", "matplotlib", "IPython", "pytest", "tkinter"]
if sys.platform != "linux":
    excludes += ["PyQt5", "PyQt6", "PySide2", "PySide6", "qtpy"]

icon = {"win32": "icon.ico", "darwin": "icon.icns"}.get(sys.platform, "icon.png")

a = Analysis(
    ["launch.py"],
    pathex=[".."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AI DJ",
    console=False,
    icon=icon,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="AI DJ", upx=False)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="AI DJ.app",
        icon=icon,
        bundle_identifier="app.aidj.desktop",
        info_plist={
            "CFBundleShortVersionString": "0.2.0",
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "12.0",
        },
    )
