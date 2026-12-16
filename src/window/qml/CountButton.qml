import QtQuick
import ImageGenerator
import QtQuick.Templates as T

// How many images a press of Generate makes, joined to its right: a click
// opens the counts, and under them the tick of the sheet. It holds no choice:
// `picked` says which count was asked for, `sheetAsked` that the tick was
// pressed.
T.Button {
    id: button

    property int count: 1
    property int most: 1
    // The counts of the list, from 1; another one, up to `most`, is typed.
    property int listed: most
    property bool sheet: false
    // The button it is joined to is not offered: its ground is faint as that
    // one's, and its text is not, for a count can still be chosen.
    property bool faint: false
    // Its name for the assistant, who chooses by a command: the press shows
    // the button, and the list is not opened.
    property string controlName
    signal picked(int count)
    signal sheetAsked()

    readonly property bool lit: enabled && hovered

    text: "×" + count
    // Why no count can be chosen now; empty when one can.
    readonly property string whyNot: controlName.length > 0 ? (Commands.why[controlName] ?? "") : ""

    enabled: whyNot.length === 0
    implicitWidth: Theme.countWidth
    implicitHeight: Theme.controlHero
    padding: 0
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    Accessible.name: "Images per press: " + count
    onClicked: list.toggle()
    // Enter presses as Space does, on every system (Qt asks the system which
    // keys press a button, and Windows says Space alone).
    Keys.onReturnPressed: (event) => { if (!event.isAutoRepeat) click() }
    Keys.onEnterPressed: (event) => { if (!event.isAutoRepeat) click() }

    background: Rectangle {
        opacity: button.faint ? Theme.offOpacity : 1
        topRightRadius: Theme.radiusField
        bottomRightRadius: Theme.radiusField
        color: button.down || assist.active ? Theme.accentPressed : button.lit ? Theme.accentHover : Theme.accent

        Behavior on color { ColorAnimation { duration: Theme.hoverMs } }

        Rectangle {
            width: Theme.hairline
            height: parent.height
            color: Theme.accentPressed
        }
    }
    contentItem: Item {
        Row {
            anchors.centerIn: parent
            spacing: Theme.space4

            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: button.text
                color: Theme.textBright
                opacity: button.enabled ? 1 : Theme.offOpacity
                font.pixelSize: Theme.textTitle
                font.weight: Theme.weightStrong
            }
            Icon {
                anchors.verticalCenter: parent.verticalCenter
                path: Icons.down
                color: Theme.textBright
                opacity: button.enabled ? 1 : Theme.offOpacity
                size: Theme.iconTiny
            }
        }
    }

    Menu {
        id: list
        x: button.width - width
        width: Theme.menuWidth
        above: true
        choices: Array.from({ length: button.listed }, (_, i) => i === 0 ? "1 image" : (i + 1) + " images")
        current: button.count <= button.listed ? button.count - 1 : -1
        entry: button.most > button.listed ? "Other" : ""
        entryName: "1 to " + button.most
        entryText: button.count > button.listed ? String(button.count) : ""
        // What is no number is 0, which is refused: the count stays.
        onEntered: (typed) => button.picked(parseInt(typed) || 0)
        tick: "One sheet of them"
        ticked: button.sheet
        tickOffered: button.count > 1
        onPicked: (index) => button.picked(index + 1)
        onTickPressed: button.sheetAsked()
    }
    Tooltip {
        visible: button.lit && !list.visible && !button.down
        text: "Images per press"
    }
    HoverHandler { cursorShape: Qt.PointingHandCursor }
    FocusRing {
        visible: button.visualFocus && !assist.active
        corner: Theme.radiusField
    }
    AssistantPress {
        id: assist
        name: button.controlName
        corner: Theme.radiusField
        own: false
    }
}
