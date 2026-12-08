"""
Console output of the export scripts: a character the console cannot encode is
replaced instead of stopping the run. Imported by every export module.
"""

import os
import sys

# The Python onnxruntime sends usage data to Microsoft by default since 1.31
# (Linux package). The variable is read when the library starts, so it is set
# here, in the module every export module imports first. An import started by
# the app already has it from the app's own environment; a script run by hand
# has it from this line.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")


for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")
