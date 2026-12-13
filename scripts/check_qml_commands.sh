#!/usr/bin/env bash
# A command a page of the window names is one of the table
# (src/command/CommandTable.hpp): a name written wrong would be a button that
# does nothing, found only by pressing it. This script reads, in the .qml
# files of the folder it is given (src/window/qml by default):
#
#   - a command given to a control: `command: "nav.train"`, and any property
#     whose name ends in Command (`cancelCommand: "create.cancel"`);
#   - a list of them: `commands: ["nav.assistant", "nav.create", ...]`, on one
#     line or several, to its closing bracket;
#   - a command asked for: `Commands.run("activity.close")`;
#
# and refuses a name that is not an id of the table. A name given to
# `controlName` alone is not a command (a sample of the components' page) and
# is not read. Run by ctest (qml_commands) and by hand.
set -u

dir="${1:-$(dirname "$0")/../src/window/qml}"
table="${2:-$(dirname "$0")/../src/command/CommandTable.hpp}"
if ! ls "$dir"/*.qml >/dev/null 2>&1; then
    echo "check_qml_commands: no .qml file in $dir" >&2
    exit 2
fi

# The ids: the first text of each line of the table.
ids=$(sed -n '/kCommands\[\] = {/,/^};/p' "$table" | grep -oE '^[[:space:]]*\{"[a-z]+\.[a-z]+"' | grep -oE '[a-z]+\.[a-z]+')
if [ -z "$ids" ]; then
    echo "check_qml_commands: no command read from $table" >&2
    exit 2
fi

found=0
named=0
for file in "$dir"/*.qml; do
    # Without the comments; each name with its line's number.
    names=$(sed -E 's://.*$::' "$file" | awk '
        {
            line = $0
            if (inList || line ~ /(^|[^A-Za-z])commands[[:space:]]*:[[:space:]]*\[/) {
                rest = line
                while (match(rest, /"[^"]*"/)) {
                    print NR ":" substr(rest, RSTART + 1, RLENGTH - 2)
                    rest = substr(rest, RSTART + RLENGTH)
                }
                inList = (line !~ /\]/)
                next
            }
            rest = line
            while (match(rest, /([A-Za-z]*Command|(^|[^A-Za-z])command)[[:space:]]*:[[:space:]]*"[^"]*"|Commands\.run\("[^"]*"/)) {
                found = substr(rest, RSTART, RLENGTH)
                sub(/^[^"]*"/, "", found)
                sub(/"$/, "", found)
                print NR ":" found
                rest = substr(rest, RSTART + RLENGTH)
            }
        }')
    [ -z "$names" ] && continue
    while IFS=: read -r number name; do
        named=$((named + 1))
        if ! grep -qxF "$name" <<< "$ids"; then
            found=1
            echo "$file:$number: \"$name\"  <- not a command of the table"
        fi
    done <<< "$names"
done

if [ "$named" -eq 0 ]; then
    echo "check_qml_commands: no page names a command; the patterns of this script no longer match" >&2
    exit 2
fi
if [ "$found" -ne 0 ]; then
    echo "check_qml_commands: a page names a command that $table does not have" >&2
    exit 1
fi
echo "check_qml_commands: $named names of commands in the pages, all in the table"
