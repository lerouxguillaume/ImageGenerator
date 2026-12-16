import QtQuick
import ImageGenerator
import QtQuick.Templates as T

// A square button with an icon and no text: what it does is its tip, shown
// under the mouse and read by a screen reader. `checked` is its "on" (a tool
// that is chosen, a panel that is open). It can carry a count on its corner.
T.Button {
    id: button

    property string path
    // What the button does, in a few words.
    property string tip
    property int tipSide: Tooltip.Side.Above
    // The square's side: Theme.controlField, or a smaller control height.
    property int side: Theme.controlField
    // A count shown on its corner (the jobs that run, what is to be seen);
    // none at 0. `alert` makes it red.
    property int count: 0
    property bool alert: false
    // Its icon is whole and in the colour of a favourite: a heart that is on.
    property bool favourite: false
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
    // Pressed since the mouse came: no tip until it has left, as a tip
    // leaves at a press everywhere (QA pass 38: the Activity button's came
    // back over the panel it had opened).
    property bool pressedSince: false

    onPressed: pressedSince = true
    onHoveredChanged: if (!hovered) pressedSince = false

    implicitWidth: side
    implicitHeight: side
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
    Accessible.name: tip
    Accessible.description: count > 0 ? String(count) : ""

    background: Rectangle {
        radius: Theme.radiusControl
        color: button.down || button.checked || assist.active ? Theme.selected
             : button.lit ? Theme.raised : "transparent"

        Behavior on color { ColorAnimation { duration: Theme.hoverMs } }
    }
    contentItem: Item {
        Icon {
            anchors.centerIn: parent
            path: button.path
            filled: button.favourite
            color: button.favourite ? Theme.favourite : button.lit || button.checked ? Theme.textBright : Theme.textMuted
            size: button.side < Theme.controlField ? Theme.iconSmall : Theme.icon
        }
    }

    Rectangle {
        visible: button.count > 0
        // On the corner, a little out of the square: the icon stays whole.
        anchors.top: parent.top
        anchors.topMargin: -Theme.space4
        anchors.right: parent.right
        anchors.rightMargin: -Theme.space4
        width: Math.max(height, digits.implicitWidth + 2 * Theme.space4)
        height: Theme.badgeSize
        radius: height / 2
        color: button.alert ? Theme.badgeAlert : Theme.accent

        Text {
            id: digits
            anchors.centerIn: parent
            text: button.count
            color: Theme.textBright
            font.pixelSize: Theme.textMicro
            font.weight: Theme.weightBold
        }
    }
    HoverHandler { cursorShape: Qt.PointingHandCursor }
    Tooltip {
        text: button.tip
        side: button.tipSide
        visible: button.lit && !button.pressedSince && button.tip.length > 0
    }
    FocusRing { visible: button.visualFocus && !assist.active }
    AssistantPress {
        id: assist
        name: button.controlName
        own: button.command.length === 0
        onFired: button.clicked()
    }
}
