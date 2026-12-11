#pragma once

// "delete --in FILE...": images of the output folder moved to its trash, as
// Delete in the window does (gallery::deleteImage: only a direct child of the
// output folder, a line in the record of deletions, back with Undo for 30
// days). "delete --undo": the last deletion back in the output folder, as the
// window's Undo (gallery::restoreLastDeleted). It never empties the trash.
// The output folder is the one of the settings, or --output-dir DIR.
// `argv` is the command's own (the program, then the flags).
//
// One line per image ("Deleted: ...", "NOT DELETED: ... (why)"), then
// "delete OK: N" or "delete FAILED: ..." (exit code 1 when one image or more
// was not deleted; those that could be are).
int runDelete(int argc, char** argv);
