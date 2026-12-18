"""Puts the app's folder (the one that holds scripts/ and engine/) on the path:
the scripts take from the engine package what it shares with them
(engine/convert). Imported for that effect, before the first `engine` import."""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
