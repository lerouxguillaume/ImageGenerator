#!/usr/bin/env bash
# No colour and no size is written in a page of the window: each is a token of
# src/window/tokens.json, read as Theme.<name>. This script refuses, in the
# .qml files of the folder it is given (src/window/qml by default):
#
#   - a colour written as "#..." or made by Qt.rgba and the like, on any line;
#   - a colour given by its name ("red") to a property whose name ends in
#     "color"; "transparent" is not a colour and passes;
#   - a number given to a property of size, text size, weight or time (width,
#     height, radius, spacing, margins, padding, pixelSize, weight, duration,
#     interval, delay, blur, spread, offset...), but for 0, and for 2 as a factor
#     (half of, twice);
#   - a number given to opacity, scale, or the from and to of an animation,
#     but for 0 and 1 (not there, whole).
#
# It reads a line at a time: a number on the second line of a binding that
# spans several is not seen. Run by ctest (qml_tokens) and by hand.
set -u

dir="${1:-$(dirname "$0")/../src/window/qml}"
if ! ls "$dir"/*.qml >/dev/null 2>&1; then
    echo "check_qml_tokens: no .qml file in $dir" >&2
    exit 2
fi

sized='(width|height|radius|spacing|margins|margin|padding|pixelSize|pointSize|weight|duration|interval|delay|size|blur|spread|offset|offset\.[xy])'
parts='(opacity|scale|from|to)'
found=0

report() {  # what, then the lines as grep -n gives them
    local what="$1" lines="$2"
    [ -z "$lines" ] && return
    found=1
    while IFS= read -r line; do
        echo "$line  <- $what"
    done <<< "$lines"
}

for file in "$dir"/*.qml; do
    # Without the comments, and with each line's number kept.
    code=$(sed -E 's://.*$::' "$file" | grep -n '' | sed "s|^|$file:|")

    report "a colour written in a page" \
        "$(grep -E '"#[0-9a-fA-F]{3,8}"|Qt\.(rgba|hsla|hsva|color|lighter|darker|tint)\(' <<< "$code")"

    report "a colour given by its name" \
        "$(grep -E -i '^[^:]+:[0-9]+:[[:space:]]*[A-Za-z.]*color[[:space:]]*:' <<< "$code" \
            | sed 's/"transparent"//g' | grep '"')"

    # A property of size, its value without the factors of 2 and the token
    # names (a digit in "Theme.space8" is not a number written here).
    report "a size, a weight or a time written in a page" \
        "$(grep -E -i "^[^:]+:[0-9]+:[[:space:]]*[A-Za-z.]*$sized[[:space:]]*:" <<< "$code" \
            | awk '{
                  line = $0
                  value = $0
                  sub(/^[^:]+:[0-9]+:[^:]*:/, "", value)
                  gsub(/[A-Za-z_][A-Za-z0-9_.]*/, "", value)
                  gsub(/[*\/][[:space:]]*2([^0-9.]|$)/, " ", value)
                  gsub(/(^|[^0-9.])2[[:space:]]*\*/, " ", value)
                  gsub(/(^|[^0-9.])0([^0-9.]|$)/, " ", value)
                  if (value ~ /[0-9]/) print line
              }')"

    report "an opacity, a scale or an end of an animation written in a page" \
        "$(grep -E -i "^[^:]+:[0-9]+:[[:space:]]*[A-Za-z.]*$parts[[:space:]]*:" <<< "$code" \
            | awk '{
                  line = $0
                  value = $0
                  sub(/^[^:]+:[0-9]+:[^:]*:/, "", value)
                  gsub(/[A-Za-z_][A-Za-z0-9_.]*/, "", value)
                  gsub(/(^|[^0-9.])[01]([^0-9.]|$)/, " ", value)
                  if (value ~ /[0-9]/) print line
              }')"
done

if [ "$found" -ne 0 ]; then
    echo "check_qml_tokens: use a token of src/window/tokens.json (Theme.<name>)" >&2
    exit 1
fi
echo "check_qml_tokens: no colour and no size written in $(ls "$dir"/*.qml | wc -l) pages"
