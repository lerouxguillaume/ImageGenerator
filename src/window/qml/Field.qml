import QtQuick
import QtQuick.Templates as T

// A field of one line, with its name shown while it is empty. Enter gives its
// text (`committed`), and so does the keyboard leaving it when the text is
// not the one it came to; Escape puts back the
// text it had when the keyboard came, or the one it gave last. With a name
// for the assistant, it can be typed into (AssistantTyping), and what was
// typed is given when the typing ends. One that acts as it is typed (`live`)
// has nothing to put back: Escape empties it, and once empty leaves it (`dismissed`).
// One given as it is typed (`asTyped`: what the typing changes is worked out
// after a pause, the Train step's checks) gives each change, and Escape gives
// back the text it puts back.
T.TextField {
    id: field

    // What the field is for, shown while it is empty and read by a screen
    // reader.
    property string name
    // The smaller one, for a tight row.
    property bool small: false
    // Its name for the assistant; empty: it has none.
    property string controlName
    property bool live: false
    property bool asTyped: false
    signal committed(string text)
    signal dismissed()
    // Escape, on one that is not live, once the text is put back.
    signal escaped()

    // What it held when the keyboard came, or what it gave last: for Escape.
    property string before

    implicitWidth: Theme.menuWidth
    implicitHeight: small ? Theme.controlSmall : Theme.controlField
    leftPadding: small ? Theme.space6 : Theme.space10
    rightPadding: leftPadding
    topPadding: 0
    bottomPadding: 0
    verticalAlignment: TextInput.AlignVCenter
    color: Theme.text
    selectionColor: Theme.selected
    selectedTextColor: Theme.textBright
    font.pixelSize: small ? Theme.textLabel : Theme.textBody
    selectByMouse: true
    opacity: enabled ? 1 : Theme.offOpacity
    Accessible.name: name

    function give() {
        before = text
        committed(text)
    }
    // What was typed and not given yet.
    function giveTyped() { if (text !== before) give() }

    onActiveFocusChanged: {
        if (activeFocus) before = text
        else giveTyped()
    }
    onAccepted: give()
    onTextEdited: if (asTyped) committed(text)
    Keys.onEscapePressed: {
        if (live) {
            if (text.length > 0) clear()
            else dismissed()
            return
        }
        text = before
        selectAll()
        if (asTyped) committed(text)
        escaped()
    }

    background: Rectangle {
        radius: Theme.radiusControl
        color: Theme.field
        border.color: assist.active ? Theme.accentLit : field.activeFocus ? Theme.accentFocus : Theme.line
        border.width: assist.active ? Theme.litBorder : Theme.hairline

        Behavior on border.color { ColorAnimation { duration: Theme.focusMs } }
    }
    Text {
        anchors.fill: parent
        anchors.leftMargin: field.leftPadding
        anchors.rightMargin: field.rightPadding
        visible: field.text.length === 0 && field.preeditText.length === 0
        text: field.name
        verticalAlignment: Text.AlignVCenter
        color: Theme.textDim
        font.pixelSize: field.font.pixelSize
        elide: Text.ElideRight
    }
    AssistantTyping {
        id: assist
        name: field.controlName
        corner: Theme.radiusControl
        onTyped: (text) => {
            field.text = text
            field.cursorPosition = field.length
        }
        onEnded: field.give()
    }
}
