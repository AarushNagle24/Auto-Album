# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent
SRC = ROOT / "src"

hiddenimports = []
for package in ("PIL", "transformers"):
    try:
        hiddenimports += collect_submodules(package)
    except Exception:
        pass
hiddenimports += [
    "pillow_heif",
    "imagehash",
    "einops",
    "timm",
    "torchvision",
]

datas = []
for package in ("transformers", "torch"):
    try:
        datas += collect_data_files(package)
        datas += copy_metadata(package)
    except Exception:
        pass

a = Analysis(
    [str(SRC / "image_sorter" / "main.py")],
    pathex=[str(SRC)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ImageSorter",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="ImageSorter",
)
