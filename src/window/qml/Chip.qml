import QtQuick
import ImageGenerator
import QtQuick.Shapes
import QtQuick.Templates as T

// A small pill with a text: a choice that is on or off (`checked`), or, with
// its arrow, the name of what a menu would change.
T.Button {
    id: chip

    // A small arrow after the text: the chip opens a menu.
    property bool arrow: false
    // A cross after the text: a click takes the chip away.
    property bool cross: false
    // A value after the text, in the accent's colour ("0.8"); empty: none.
    property string value
    // Its border is dashed: it adds one to the chips beside it ("+ LoRA").
    property bool dashed: false
    // The assistant's press of it is a click. False: the command of its name
    // takes a value, and acts by itself.
    property bool acts: command.length === 0
    // The command it runs when clicked ("create.generate"), of the window's
    // table; empty: it has none, and its page says what a click does. With
    // one it is offered when the command is.
    property string command
    // Its name for the assistant's hand: its command's id, or a name of its
    // own for a control without a command; empty: it has none.
    property string controlName: command
    readonly property string whyNot: command.length > 0 ? (Commands.why[command] ?? "") : ""
    // Under the mouse, for one that is offered: Qt says `hovered` of the
    // others too.
    readonly property bool lit: enabled && hovered

    // What is beside the text; in a chip made narrower than its text, the text
    // is what is cut.
    readonly property real beside: (figure.visible ? figure.implicitWidth + row.spacing : 0)
                                   + (pointer.visible ? pointer.width + row.spacing : 0) + 2 * Theme.space10

    implicitWidth: words.implicitWidth + beside
    implicitHeight: Theme.controlChip
    padding: 0
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    opacity: enabled ? 1 : Theme.offOpacity
    enabled: whyNot.length === 0
    onClicked: if (command.length > 0) Commands.run(command)
    // Enter presses as Space does, on every system (Qt asks the system which
    // keys press a button, and Windows says Space alone).
    Keys.onReturnPressed: (event) => { if (!event.isAutoRepeat) click() }
    Keys.onEnterPressed: (event) => { if (!event.isAutoRepeat) click() }

    background: Rectangle {
        radius: height / 2
        color: chip.checked ? Theme.navOn : chip.down || assist.active ? Theme.selected : Theme.card
        border.width: chip.dashed ? 0 : Theme.hairline
        border.color: chip.checked ? Theme.accentLine : chip.lit ? Theme.lineStrong : Theme.line

        Behavior on color { ColorAnimation { duration: Theme.hoverMs } }

        Shape {
            visible: chip.dashed
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer

            ShapePath {
                strokeColor: chip.lit ? Theme.textDim : Theme.lineStrong
                strokeWidth: Theme.hairline
                strokeStyle: ShapePath.DashLine
                dashPattern: [Theme.space4, Theme.space4]
                fillColor: "transparent"

                PathRectangle {
                    x: Theme.hairline / 2
                    y: Theme.hairline / 2
                    width: chip.width - Theme.hairline
                    height: chip.height - Theme.hairline
                    radius: height / 2
                }
            }
        }
    }
    contentItem: Item {
        Row {
            id: row
            anchors.centerIn: parent
            spacing: Theme.space6

            Text {
                id: words
                anchors.verticalCenter: parent.verticalCenter
                width: Math.min(implicitWidth, chip.width - chip.beside)
                elide: Text.ElideMiddle
                text: chip.text
                color: chip.checked ? Theme.textBright : Theme.textSoft
                font.pixelSize: Theme.textLabel
            }
            Text {
                id: figure
                anchors.verticalCenter: parent.verticalCenter
                visible: text.length > 0
                text: chip.value
                color: Theme.accentText
                font.pixelSize: Theme.textLabel
            }
            Icon {
                id: pointer
                anchors.verticalCenter: parent.verticalCenter
                visible: chip.arrow || chip.cross
                path: chip.cross ? Icons.x : Icons.down
                color: Theme.textSoft
                size: Theme.iconTiny
            }
        }
    }

    HoverHandler { cursorShape: Qt.PointingHandCursor }
    FocusRing {
        visible: chip.visualFocus && !assist.active
        corner: chip.height / 2
    }
    AssistantPress {
        id: assist
        name: chip.controlName
        corner: chip.height / 2
        own: chip.acts
        onFired: chip.clicked()
    }
}
