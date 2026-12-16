import QtQuick
import ImageGenerator
import QtQuick.Templates as T

// A tool of the image's toolbar: an icon, and for some a word after it. Its
// tip says what it does, or why it is not offered now. `checked` is its "on".
Item {
    id: tool

    property string path
    property string text
    property string tip
    property bool checked: false
    // Its icon is whole and in the colour of a favourite: a heart that is on.
    property bool favourite: false
    // The command it runs, of the window's table; a sample has none.
    property string command
    property string controlName: command
    // One whose click its page answers (a list opened), offered as a command is.
    property string offeredAs: command
    // Joined to the tool before it.
    property bool slim: false
    signal clicked()
    readonly property string whyNot: offeredAs.length > 0 ? (Commands.why[offeredAs] ?? "") : ""

    implicitWidth: text.length > 0 ? words.implicitWidth + 2 * Theme.space10
                 : slim ? Theme.toolSlimWidth : Theme.controlField
    implicitHeight: Theme.controlField

    // Of the item, not of the button: one that is not offered says why.
    HoverHandler {
        id: mouse
        cursorShape: button.enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
        onHoveredChanged: if (!hovered) button.pressedSince = false
    }
    Tooltip {
        text: tool.whyNot.length > 0 ? tool.whyNot : tool.tip
        visible: mouse.hovered && !button.pressedSince && text.length > 0
    }
    T.Button {
        id: button

        // No tip after a press until the mouse has left.
        property bool pressedSince: false
        readonly property bool lit: enabled && hovered

        anchors.fill: parent
        padding: 0
        hoverEnabled: true
        focusPolicy: Qt.StrongFocus
        enabled: tool.whyNot.length === 0
        opacity: enabled ? 1 : Theme.offOpacity
        onPressed: pressedSince = true
        onClicked: {
            if (tool.command.length > 0) Commands.run(tool.command)
            else tool.clicked()
        }
        // Enter presses as Space does, on every system (Qt asks the system
        // which keys press a button, and Windows says Space alone).
        Keys.onReturnPressed: (event) => { if (!event.isAutoRepeat) click() }
        Keys.onEnterPressed: (event) => { if (!event.isAutoRepeat) click() }
        Accessible.name: tool.text.length > 0 ? tool.text : tool.tip
        Accessible.description: tool.whyNot.length > 0 ? tool.whyNot : tool.tip
        Accessible.checked: tool.checked

        background: Rectangle {
            radius: Theme.radiusControl
            color: button.down || tool.checked || assist.active ? Theme.selected
                 : button.lit ? Theme.hover : "transparent"

            Behavior on color { ColorAnimation { duration: Theme.hoverMs } }
        }
        contentItem: Item {
            Row {
                id: words
                anchors.centerIn: parent
                spacing: Theme.space6

                Icon {
                    anchors.verticalCenter: parent.verticalCenter
                    path: tool.path
                    size: tool.slim ? Theme.iconTiny : Theme.icon
                    filled: tool.favourite
                    color: tool.favourite ? Theme.favourite : tool.checked ? Theme.accentText : Theme.text
                }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    visible: tool.text.length > 0
                    text: tool.text
                    color: tool.checked ? Theme.accentText : Theme.text
                    font.pixelSize: Theme.textBody
                }
            }
        }

        FocusRing { visible: button.visualFocus && !assist.active }
        AssistantPress {
            id: assist
            name: tool.controlName
            own: tool.offeredAs.length === 0
            onFired: button.clicked()
        }
    }
}
