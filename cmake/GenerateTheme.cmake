# The window's tokens (src/window/tokens.json) written as the QML singleton
# Theme, which every page reads. The JSON file is the one source: a colour or
# a size is changed there and nowhere else (scripts/check_qml_tokens.sh
# refuses one written in a page).
#
#   generate_theme(<tokens.json> <Theme.qml to write>)
#
# Called at configure time; the caller makes the configure depend on the JSON
# file, so a build after a change of a token writes the theme again. The file
# is written only when its text changes, so that an unchanged theme rebuilds
# nothing. A token that is not what its group says (a colour that is not
# #rrggbb or #aarrggbb, a size that is not a whole number), or a name used
# twice, stops the configure.
function(generate_theme tokens_file theme_file)
    file(READ "${tokens_file}" _json)
    set(_qml "// Written by cmake/GenerateTheme.cmake from src/window/tokens.json.\n")
    string(APPEND _qml "// Not to be edited: change the token there.\n")
    string(APPEND _qml "pragma Singleton\nimport QtQuick\n\nQtObject {\n")
    set(_seen "")

    string(JSON _group_count LENGTH "${_json}" groups)
    math(EXPR _last_group "${_group_count} - 1")
    foreach(_g RANGE ${_last_group})
        string(JSON _name GET "${_json}" groups ${_g} name)
        string(JSON _type GET "${_json}" groups ${_g} type)
        if(NOT _type MATCHES "^(color|int|real)$")
            message(FATAL_ERROR "${tokens_file}: group \"${_name}\" has the type \"${_type}\" (color, int or real)")
        endif()
        if(_g GREATER 0)
            string(APPEND _qml "\n")
        endif()
        string(APPEND _qml "    // ${_name}\n")

        string(JSON _token_count LENGTH "${_json}" groups ${_g} tokens)
        math(EXPR _last_token "${_token_count} - 1")
        foreach(_t RANGE ${_last_token})
            string(JSON _token MEMBER "${_json}" groups ${_g} tokens ${_t})
            string(JSON _value GET "${_json}" groups ${_g} tokens "${_token}")
            if(NOT _token MATCHES "^[a-z][A-Za-z0-9]*$")
                message(FATAL_ERROR "${tokens_file}: \"${_token}\" is not a name QML takes for a property")
            endif()
            if(_token IN_LIST _seen)
                message(FATAL_ERROR "${tokens_file}: the token \"${_token}\" is there twice")
            endif()
            list(APPEND _seen "${_token}")

            if(_type STREQUAL "color")
                if(NOT _value MATCHES "^#([0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]|[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f])$")
                    message(FATAL_ERROR "${tokens_file}: ${_token} is \"${_value}\", not a colour (#rrggbb or #aarrggbb, lower case)")
                endif()
                string(APPEND _qml "    readonly property color ${_token}: \"${_value}\"\n")
            elseif(_type STREQUAL "int")
                if(NOT _value MATCHES "^[0-9]+$")
                    message(FATAL_ERROR "${tokens_file}: ${_token} is \"${_value}\", not a whole number")
                endif()
                string(APPEND _qml "    readonly property int ${_token}: ${_value}\n")
            else()
                if(NOT _value MATCHES "^[0-9]+(\\.[0-9]+)?$")
                    message(FATAL_ERROR "${tokens_file}: ${_token} is \"${_value}\", not a number")
                endif()
                string(APPEND _qml "    readonly property real ${_token}: ${_value}\n")
            endif()
        endforeach()
    endforeach()
    string(APPEND _qml "}\n")

    set(_old "")
    if(EXISTS "${theme_file}")
        file(READ "${theme_file}" _old)
    endif()
    if(NOT _old STREQUAL _qml)
        file(WRITE "${theme_file}" "${_qml}")
    endif()
endfunction()

# The window's icons (src/window/icons.json: a name, and the path of its
# strokes on the grid of the token iconGrid) written as the QML singleton
# Icons: a page draws one with Icon { path: Icons.check }. `names` lists them,
# for the page that shows them all. Under the same rules as the theme.
#
#   generate_icons(<icons.json> <Icons.qml to write>)
function(generate_icons icons_file qml_file)
    file(READ "${icons_file}" _json)
    set(_qml "// Written by cmake/GenerateTheme.cmake from src/window/icons.json.\n")
    string(APPEND _qml "// Not to be edited: change the icon there.\n")
    string(APPEND _qml "pragma Singleton\nimport QtQuick\n\nQtObject {\n")
    set(_names "")

    string(JSON _count LENGTH "${_json}" icons)
    math(EXPR _last "${_count} - 1")
    foreach(_i RANGE ${_last})
        string(JSON _icon MEMBER "${_json}" icons ${_i})
        string(JSON _path GET "${_json}" icons "${_icon}")
        if(NOT _icon MATCHES "^[a-z][A-Za-z0-9]*$" OR _icon STREQUAL "names")
            message(FATAL_ERROR "${icons_file}: \"${_icon}\" is not a name an icon can have")
        endif()
        if(NOT _path MATCHES "^[MmLlHhVvCcSsQqTtAaZz0-9 .,-]+$")
            message(FATAL_ERROR "${icons_file}: the path of ${_icon} has something that is not of an SVG path")
        endif()
        string(APPEND _qml "    readonly property string ${_icon}: \"${_path}\"\n")
        list(APPEND _names "\"${_icon}\"")
    endforeach()
    list(JOIN _names ", " _names)
    string(APPEND _qml "\n    readonly property list<string> names: [${_names}]\n}\n")

    set(_old "")
    if(EXISTS "${qml_file}")
        file(READ "${qml_file}" _old)
    endif()
    if(NOT _old STREQUAL _qml)
        file(WRITE "${qml_file}" "${_qml}")
    endif()
endfunction()
