import QtQuick
import QtQuick.Templates as T

// A square button with an icon and no text: what it does is its tip, shown
// under the mouse and read by a screen reader. `checked` is its "on" (a tool
// that is chosen, a panel that is open).
T.Button {
    id: button

    property string path
    // What the button does, in a few words.
    property string tip
    property int tipSide: Tooltip.Side.Above
    // The square's side: Theme.controlField, or a smaller control height.
    property int side: Theme.controlField
    // Its name for the assistant; empty: it has none.
    property string controlName
    // Under the mouse, for one that is offered: Qt says `hovered` of the
    // others too.
    readonly property bool lit: enabled && hovered

    implicitWidth: side
    implicitHeight: side
    padding: 0
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    opacity: enabled ? 1 : Theme.offOpacity
    // Enter presses as Space does, on every system (Qt asks the system which
    // keys press a button, and Windows says Space alone).
    Keys.onReturnPressed: click()
    Keys.onEnterPressed: click()
    Accessible.name: tip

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
            color: button.lit || button.checked ? Theme.textBright : Theme.textMuted
            size: button.side < Theme.controlField ? Theme.iconSmall : Theme.icon
        }
    }

    HoverHandler { cursorShape: Qt.PointingHandCursor }
    Tooltip {
        text: button.tip
        side: button.tipSide
        visible: button.lit && button.tip.length > 0
    }
    FocusRing { visible: button.visualFocus && !assist.active }
    AssistantPress {
        id: assist
        name: button.controlName
        onFired: button.clicked()
    }
}
