import QtQuick

// A field of several lines, with its name shown while it is empty. Its border
// says where the keyboard is. With a name for the assistant, it can be typed
// into (AssistantTyping).
Rectangle {
    id: box

    property alias text: edit.text
    property string name
    // Its name for the assistant ("create.prompt"); empty: it has none.
    property string controlName

    // One line high at first, and as high as its text then, to a field's usual
    // height.
    property bool grows: false

    // A text written by the window. One that only goes on is typed at the end,
    // so that an undo takes back what was added.
    function put(text) {
        if (text === edit.text) return
        if (edit.text.length > 0 && text.startsWith(edit.text)) edit.insert(edit.length, text.slice(edit.length))
        else edit.text = text
    }

    // A text written by the window in place of the field's, as a change an
    // undo takes back.
    function replace(text) {
        if (text === edit.text) return
        edit.remove(0, edit.length)
        edit.insert(0, text)
    }
    // The keyboard in the field, at the end of its text.
    function takeKeyboard() {
        edit.forceActiveFocus()
        edit.cursorPosition = edit.length
    }

    implicitHeight: grows ? Math.min(Theme.promptHeight, Math.max(Theme.controlField, edit.contentHeight + 2 * Theme.space8))
                          : Theme.promptHeight
    radius: Theme.radiusField
    color: Theme.field
    border.color: assist.active ? Theme.accentLit : edit.activeFocus ? Theme.accentFocus : Theme.line
    border.width: assist.active ? Theme.litBorder : Theme.hairline
    opacity: enabled ? 1 : Theme.offOpacity

    Behavior on border.color { ColorAnimation { duration: Theme.focusMs } }

    Text {
        anchors.fill: view
        visible: edit.text.length === 0
        text: box.name
        elide: Text.ElideRight
        color: Theme.textDim
        font.pixelSize: Theme.textBody
    }
    // A text longer than the field follows the cursor, and the wheel. Not a
    // drag, which selects.
    Flickable {
        id: view
        anchors.fill: parent
        anchors.margins: box.grows ? Theme.space8 : Theme.space12
        // The text is cut at the field's edge; the tag, on that edge, is not.
        clip: true
        interactive: false
        contentHeight: edit.height
        onHeightChanged: show(edit.cursorRectangle)

        function show(line) {
            const lowest = Math.max(0, edit.height - height)
            if (line.y < contentY) contentY = line.y
            else if (line.y + line.height > contentY + height) contentY = line.y + line.height - height
            contentY = Math.max(0, Math.min(lowest, contentY))
        }

        TextEdit {
            id: edit
            width: view.width
            height: Math.max(view.height, contentHeight)
            color: Theme.text
            selectionColor: Theme.selected
            selectedTextColor: Theme.textBright
            font.pixelSize: Theme.textBody
            wrapMode: TextEdit.Wrap
            selectByMouse: true
            activeFocusOnTab: true
            Accessible.name: box.name
            onCursorRectangleChanged: view.show(cursorRectangle)
            // Tab goes to the next control, as from any other: a prompt holds no
            // tab character (QA pass 37: the keyboard could not leave the field).
            Keys.onTabPressed: nextItemInFocusChain(true).forceActiveFocus(Qt.TabFocusReason)
            Keys.onBacktabPressed: nextItemInFocusChain(false).forceActiveFocus(Qt.BacktabFocusReason)
        }
    }
    WheelHandler {
        // A text that fits leaves the wheel to the panel.
        enabled: edit.height > view.height
        onWheel: (event) => {
            view.contentY = Math.max(0, Math.min(edit.height - view.height, view.contentY - event.angleDelta.y / 2))
        }
    }
    // A click on the box's margin, around the text, takes the keyboard too
    // (QA pass 38: the bottom of the box took nothing).
    TapHandler {
        onTapped: (point) => {
            if (edit.contains(edit.mapFromItem(box, point.position))) return
            edit.forceActiveFocus(Qt.MouseFocusReason)
            edit.cursorPosition = edit.length
        }
    }
    AssistantTyping {
        id: assist
        name: box.controlName
        corner: box.radius
        onTyped: (text) => {
            edit.text = text
            edit.cursorPosition = edit.length
        }
    }
}
