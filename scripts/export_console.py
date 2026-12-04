"""
Console output of the export scripts: a character the console cannot encode is
replaced instead of stopping the run. Imported by every export module.
"""

import sys


for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")
