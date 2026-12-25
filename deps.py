"""Hiányzó csomagok telepítése, látható haladással. 'build' esetén PyInstaller is."""
import importlib, subprocess, sys

DEPS = [("PySide6.QtWidgets", "PySide6>=6.5"), ("rawpy", "rawpy>=0.20"), ("numpy", "numpy>=1.26"),
        ("cv2", "opencv-python-headless>=4.8"), ("scipy", "scipy>=1.11"), ("PIL", "Pillow>=10.2"),
        ("pillow_heif", "pillow-heif>=0.16"), ("tifffile", "tifffile>=2024.2")]
if "build" in sys.argv:
    DEPS.append(("PyInstaller", "pyinstaller>=6"))

for i, (module, package) in enumerate(DEPS, 1):
    head = f"[{i}/{len(DEPS)}] {package}"
    try:
        importlib.import_module(module)
        print(head, "- már megvan", flush=True)
        continue
    except ImportError:
        print(head, "- telepítés...", flush=True)
    code = subprocess.call([sys.executable, "-m", "pip", "install", "--only-binary=:all:",
                            "--progress-bar", "on", package])
    if code:
        sys.exit(f"HIBA: {package} telepítése nem sikerült (lásd a fenti pip kimenetet).")
print("Minden csomag kész.", flush=True)
