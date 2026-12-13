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

    radius: Theme.radiusField
    color: Theme.field
    border.color: assist.active ? Theme.accentLit : edit.activeFocus ? Theme.accentFocus : Theme.line
    border.width: assist.active ? Theme.litBorder : Theme.hairline
    opacity: enabled ? 1 : Theme.offOpacity

    Behavior on border.color { ColorAnimation { duration: Theme.focusMs } }

    Text {
        anchors.fill: edit
        visible: edit.text.length === 0
        text: box.name
        color: Theme.textDim
        font.pixelSize: Theme.textBody
    }
    TextEdit {
        id: edit
        anchors.fill: parent
        anchors.margins: Theme.space12
        // The text is cut at the field's edge; the tag, on that edge, is not.
        clip: true
        color: Theme.text
        selectionColor: Theme.selected
        selectedTextColor: Theme.textBright
        font.pixelSize: Theme.textBody
        wrapMode: TextEdit.Wrap
        selectByMouse: true
        activeFocusOnTab: true
        Accessible.name: box.name
        // Tab goes to the next control, as from any other: a prompt holds no
        // tab character (QA pass 37: the keyboard could not leave the field).
        Keys.onTabPressed: nextItemInFocusChain(true).forceActiveFocus(Qt.TabFocusReason)
        Keys.onBacktabPressed: nextItemInFocusChain(false).forceActiveFocus(Qt.BacktabFocusReason)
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
