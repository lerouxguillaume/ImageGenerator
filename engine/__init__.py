"""The engine: the app's second program, which makes the images.

One process per app process, started by the app as `python -m engine`. It
loads one model at a time, runs the jobs the app sends and gives back images;
it reads no setting and decides no plan. How the two talk is protocol.md.

`engine.convert` is the import's conversion of a checkpoint to the folder the
engine loads; it is run by scripts/import_model.py, not by the engine.
"""

# The version of protocol.md. The app refuses an engine of another one
# (kProtocolVersion in src/engine/EngineMessages.hpp is the same number): changed with every change of a message
# that an older reader would misread.
PROTOCOL_VERSION = 3
