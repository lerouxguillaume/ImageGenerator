import QtQuick

// A text that is read and can be selected and copied, not written.
TextEdit {
    color: Theme.textSoft
    selectionColor: Theme.selected
    selectedTextColor: Theme.textBright
    font.pixelSize: Theme.textBody
    readOnly: true
    selectByMouse: true
    wrapMode: TextEdit.Wrap
    textFormat: TextEdit.PlainText
    activeFocusOnTab: false
    Accessible.role: Accessible.StaticText
    Accessible.name: text

    HoverHandler { cursorShape: Qt.IBeamCursor }
}
