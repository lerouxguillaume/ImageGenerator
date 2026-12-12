#!/usr/bin/env python3
"""Make the folder a Qt Quick program for Windows runs from, on Linux.

Qt's own tool for this (windeployqt) is a Windows program, and Qt's CMake
deploy script asks for it: neither runs in a cross-build. This does the same
three things by reading the files:

  1. the QML modules the program's .qml files import (asked of the host kit's
     qmlimportscanner), copied to qml/ as they lie in the Windows kit;
  2. the plugins Qt loads by name and no import table shows: the Windows
     platform plugin, the image formats;
  3. every DLL the program, those modules and those plugins import, and the
     DLLs these import, found in the kit's bin/ or beside the compiler
     (libstdc++, libgcc, winpthread). A DLL found in neither is the system's.

  deploy_qt_windows.py EXE QML_SOURCE_DIR WINDOWS_KIT HOST_KIT OUT_DIR

OUT_DIR is made anew and gets the program too (tools/qt_probe), unless it is
the program's own folder (the app: build-windows/), which is then completed in
place: qml/ and plugins/ are made again, and a DLL that is there stays.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

COMPILER = "x86_64-w64-mingw32-g++-posix"
OBJDUMP = "x86_64-w64-mingw32-objdump"
PLUGINS = ["platforms/qwindows.dll", "imageformats"]
# Beside a module's own files: what a program never loads.
NOT_COPIED = (".debug", ".pdb", ".prl", ".a")


def imports_of(binary: Path) -> list[str]:
    out = subprocess.run([OBJDUMP, "-p", str(binary)], capture_output=True, text=True, check=True).stdout
    return [line.split("DLL Name:")[1].strip() for line in out.splitlines() if "DLL Name:" in line]


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> int:
    exe, qml_src, win_kit, host_kit, out = (Path(a) for a in sys.argv[1:6])
    in_place = out.resolve() == exe.parent.resolve()
    if in_place:
        # Only what this script makes: the rest of the folder is the build's.
        for made in ("qml", "plugins"):
            if (out / made).exists():
                shutil.rmtree(out / made)
    else:
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        copy_file(exe, out / exe.name)
    binaries = [out / exe.name]

    # 1. The QML modules.
    scan = subprocess.run(
        [str(host_kit / "libexec/qmlimportscanner"), "-rootPath", str(qml_src), "-importPath", str(win_kit / "qml")],
        capture_output=True, text=True, check=True).stdout
    modules = []
    for entry in json.loads(scan):
        if entry.get("type") != "module" or "path" not in entry:
            continue   # a module compiled into the program, or one that was not found
        src = Path(entry["path"])
        rel = src.relative_to(win_kit / "qml")
        modules.append(str(rel))
        # Its own files only: a module below it is another entry when imported.
        for f in src.iterdir():
            if f.is_file() and not f.name.endswith(NOT_COPIED):
                copy_file(f, out / "qml" / rel / f.name)
                if f.suffix == ".dll":
                    binaries.append(out / "qml" / rel / f.name)

    # 2. The plugins.
    for item in PLUGINS:
        src = win_kit / "plugins" / item
        for f in ([src] if src.is_file() else sorted(src.glob("*.dll"))):
            dst = out / "plugins" / f.relative_to(win_kit / "plugins")
            copy_file(f, dst)
            binaries.append(dst)

    # 3. The DLLs, and theirs.
    def compiler_file(name: str) -> Path | None:
        p = Path(subprocess.run([COMPILER, f"-print-file-name={name}"], capture_output=True, text=True).stdout.strip())
        return p if p.is_absolute() and p.is_file() else None

    copied, system = [], set()
    queue = list(binaries)
    while queue:
        for name in imports_of(queue.pop()):
            if (out / name).exists() or name.lower() in system:
                continue
            src = win_kit / "bin" / name
            if not src.is_file():
                src = compiler_file(name)
            if src is None:
                system.add(name.lower())
                continue
            copy_file(src, out / name)
            copied.append(name)
            queue.append(out / name)

    made = [out] if not in_place else [out / "qml", out / "plugins"] + [out / name for name in copied]
    size = sum(f.stat().st_size for m in made for f in ([m] if m.is_file() else m.rglob("*")) if f.is_file())
    print(f"{out}: {size / 1e6:.1f} MB" + (" added" if in_place else ""))
    print(f"  QML modules ({len(modules)}): {', '.join(sorted(modules))}")
    print(f"  DLLs ({len(copied)}): {', '.join(sorted(copied))}")
    print(f"  left to the system ({len(system)}): {', '.join(sorted(system))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
