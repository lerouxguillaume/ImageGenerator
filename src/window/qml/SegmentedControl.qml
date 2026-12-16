pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Templates as T

// A few choices side by side, one of them chosen. It holds no choice of its
// own: `current` is given, and `picked` says which one was asked for.
Rectangle {
    id: control

    property list<string> choices
    property int current: 0
    // Its name for the assistant: its choices are NAME.0, NAME.1..., and NAME
    // is the whole control, shown pressed when a command chooses; empty: none.
    property string controlName
    // The command each choice runs, of the window's table, which is its name
    // for the assistant too; empty: `picked` says what was asked for.
    property list<string> commands
    // Which can be chosen, in their order; empty: all of them.
    property list<bool> offered
    signal picked(int index)

    implicitWidth: textsWidth + around
    implicitHeight: Theme.controlChip + 2 * Theme.space2 + 2 * Theme.hairline
    radius: Theme.radiusControl
    color: Theme.field
    border.width: Theme.hairline
    border.color: Theme.line
    opacity: enabled ? 1 : Theme.offOpacity

    // What the choices are given beyond their texts when the control is given a
    // width: each as wide as the others while the texts allow it, else the
    // same room around each text ("Landscape" is longer than a fifth).
    property real textsWidth: 0
    property real widest: 0
    // The border, the margins and the gaps between the choices.
    readonly property real around: (choices.length + 1) * Theme.space2 + 2 * Theme.hairline
    readonly property real room: width - around
    readonly property bool even: widest * choices.length <= room

    function measure() {
        let sum = 0
        let most = 0
        for (let i = 0; i < cells.count; ++i) {
            const cell = cells.itemAt(i) as T.Button
            if (!cell) continue
            sum += cell.implicitWidth
            most = Math.max(most, cell.implicitWidth)
        }
        textsWidth = sum
        widest = most
    }

    AssistantPress {
        name: control.controlName
        corner: control.radius
        own: false
    }
    Row {
        id: row
        anchors.centerIn: parent
        spacing: Theme.space2

        Repeater {
            id: cells
            model: control.choices
            onItemAdded: control.measure()
            onItemRemoved: control.measure()

            T.Button {
                id: choice

                required property int index
                required property string modelData
                readonly property bool chosen: index === control.current

                enabled: control.offered[index] ?? true
                opacity: enabled ? 1 : Theme.offOpacity
                implicitWidth: words.implicitWidth + 2 * Theme.space10
                implicitHeight: Theme.controlChip
                width: control.even ? control.room / control.choices.length
                                    : implicitWidth + (control.room - control.textsWidth) / control.choices.length
                onImplicitWidthChanged: control.measure()
                padding: 0
                hoverEnabled: true
                focusPolicy: Qt.StrongFocus
                text: modelData
                onClicked: {
                    if (control.commands.length > 0) Commands.run(control.commands[index])
                    else control.picked(index)
                }
                // Enter presses as Space does, on every system (Qt asks the system which
                // keys press a button, and Windows says Space alone).
                Keys.onReturnPressed: (event) => { if (!event.isAutoRepeat) click() }
                Keys.onEnterPressed: (event) => { if (!event.isAutoRepeat) click() }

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
                    name: control.commands[choice.index] ?? (control.controlName.length > 0 ? control.controlName + "." + choice.index : "")
                    own: control.commands.length === 0
                    corner: Theme.radiusSmall
                    onFired: choice.clicked()
                }
            }
        }
    }
}
