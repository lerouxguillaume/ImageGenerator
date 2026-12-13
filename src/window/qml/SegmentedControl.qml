pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Templates as T

// A few choices side by side, one of them chosen. It holds no choice of its
// own: `current` is given, and `picked` says which one was asked for.
Rectangle {
    id: control

    property list<string> choices
    property int current: 0
    // Its name for the assistant: its choices are NAME.0, NAME.1...; empty:
    // they have none.
    property string controlName
    signal picked(int index)

    implicitWidth: row.implicitWidth + 2 * Theme.space2 + 2 * Theme.hairline
    implicitHeight: Theme.controlChip + 2 * Theme.space2 + 2 * Theme.hairline
    radius: Theme.radiusControl
    color: Theme.field
    border.width: Theme.hairline
    border.color: Theme.line
    opacity: enabled ? 1 : Theme.offOpacity

    Row {
        id: row
        anchors.centerIn: parent
        spacing: Theme.space2

        Repeater {
            model: control.choices

            T.Button {
                id: choice

                required property int index
                required property string modelData
                readonly property bool chosen: index === control.current

                implicitWidth: words.implicitWidth + 2 * Theme.space10
                implicitHeight: Theme.controlChip
                // Every choice as wide as the control lets it be, when the
                // control is given a width.
                width: Math.max(implicitWidth,
                                (control.width - 2 * Theme.space2 - 2 * Theme.hairline
                                 - (control.choices.length - 1) * row.spacing) / control.choices.length)
                padding: 0
                hoverEnabled: true
                focusPolicy: Qt.StrongFocus
                text: modelData
                onClicked: control.picked(index)
                // Enter presses as Space does, on every system (Qt asks the system which
                // keys press a button, and Windows says Space alone).
                Keys.onReturnPressed: click()
                Keys.onEnterPressed: click()

                background: Rectangle {
                    radius: Theme.radiusSmall
                    color: choice.chosen || choice.down || assist.active ? Theme.selected : "transparent"

                    Behavior on color { ColorAnimation { duration: Theme.hoverMs } }
                }
                contentItem: Text {
                    id: words
                    text: choice.text
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                    color: choice.chosen || (choice.enabled && choice.hovered) ? Theme.textBright : Theme.textMuted
                    font.pixelSize: Theme.textLabel
                }

                HoverHandler { cursorShape: Qt.PointingHandCursor }
                FocusRing {
                    visible: choice.visualFocus && !assist.active
                    corner: Theme.radiusSmall
                }
                AssistantPress {
                    id: assist
                    name: control.controlName.length > 0 ? control.controlName + "." + choice.index : ""
                    corner: Theme.radiusSmall
                    onFired: choice.clicked()
                }
            }
        }
    }
}
