#!/usr/bin/env bash
# Fetch the Qt kits the builds use, into ~/libs/qt/<version>/ (or $QT_ROOT):
#   gcc_64/     the Linux kit: the Linux build's libraries, and the host tools
#               (moc, rcc, the QML tools) the Windows cross-build runs
#   mingw_64/   the Windows kit (MinGW, msvcrt): the cross-build's libraries
# The two must be the same version. A kit that is there is left as it is.
#   bash scripts/fetch_qt.sh
#
# Only the base packages: Qt Base, Declarative (QML, Qt Quick), SVG, Tools. No
# add-on is fetched, and none of the GPL-only ones may ever be (roadmap_ui.md,
# "The toolkit").
#
# The Linux kit comes through aqtinstall, kept in a Python environment of its
# own beside the kits. The Windows kit is read from Qt's repository by this
# script: aqtinstall 3.3.0 looks for it where the kits were before 6.11
# (qt6_NNN/, now qt6_NNN/qt6_NNN_mingw/) and does not find it. Each archive is
# checked against the SHA-1 the repository gives for it.
set -e

QT_VERSION="6.12.1"
QT_ROOT="${QT_ROOT:-$HOME/libs/qt}"
VENV="$QT_ROOT/.aqt_venv"

mkdir -p "$QT_ROOT"
if [ ! -x "$VENV/bin/aqt" ]; then
    echo "Installing aqtinstall in $VENV..."
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q aqtinstall
fi

# ── The Linux kit ─────────────────────────────────────────────────────────────
if [ ! -x "$QT_ROOT/$QT_VERSION/gcc_64/bin/qmake" ]; then
    echo "Fetching Qt $QT_VERSION for Linux..."
    # aqt writes its log in the current folder.
    (cd "$QT_ROOT" && "$VENV/bin/aqt" install-qt linux desktop "$QT_VERSION" linux_gcc_64 -O "$QT_ROOT")
fi

# ── The Windows kit ───────────────────────────────────────────────────────────
WIN_KIT="$QT_ROOT/$QT_VERSION/mingw_64"
if [ ! -f "$WIN_KIT/bin/Qt6Core.dll" ]; then
    echo "Fetching Qt $QT_VERSION for Windows (MinGW)..."
    rm -rf "$WIN_KIT.part"
    mkdir -p "$WIN_KIT.part"
    "$VENV/bin/python" - "$QT_VERSION" "$WIN_KIT.part" <<'EOF'
import hashlib, os, sys, tempfile, urllib.request
import xml.etree.ElementTree as ET
import py7zr

version, out = sys.argv[1], sys.argv[2]
tag = version.replace(".", "")
base = ("https://download.qt.io/online/qtsdkrepository/windows_x86/desktop/"
        f"qt6_{tag}/qt6_{tag}_mingw/")
package = f"qt.qt6.{tag}.win64_mingw"
# Not the documentation, the translations, or the MinGW runtime of Qt's own
# installer (the build copies the cross-compiler's).
skipped = ("qtdoc", "qttranslations")

root = ET.fromstring(urllib.request.urlopen(base + "Updates.xml", timeout=120).read())
entry = next((p for p in root.findall("PackageUpdate") if p.findtext("Name") == package), None)
if entry is None:
    sys.exit(f"{package} is not in {base}Updates.xml")
stamp = entry.findtext("Version")
archives = [a.strip() for a in entry.findtext("DownloadableArchives").split(",") if a.strip()]
with tempfile.TemporaryDirectory() as tmp:
    for name in archives:
        if name.startswith(skipped) or name.endswith("-runtime.7z"):
            continue
        url = f"{base}{package}/{stamp}{name}"
        path = os.path.join(tmp, name)
        urllib.request.urlretrieve(url, path)
        wanted = urllib.request.urlopen(url + ".sha1", timeout=120).read().decode().split()[0]
        with open(path, "rb") as f:
            got = hashlib.sha1(f.read()).hexdigest()
        if got != wanted:
            sys.exit(f"{name}: SHA-1 {got}, the repository says {wanted}")
        with py7zr.SevenZipFile(path) as z:
            z.extractall(out)
        print(f"  {name} ({os.path.getsize(path) // 1000000} MB)")
EOF
    mv "$WIN_KIT.part" "$WIN_KIT"
fi

echo "Qt $QT_VERSION:"
echo "  Linux   : $QT_ROOT/$QT_VERSION/gcc_64"
echo "  Windows : $WIN_KIT"
grep -E 'QT_GCC_(MAJOR|MINOR)_VERSION' "$WIN_KIT/mkspecs/qconfig.pri" | tr -d ' ' | tr '\n' ' '
echo "(the compiler the Windows kit was built with)"
