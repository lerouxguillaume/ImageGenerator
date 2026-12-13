import QtQuick
import ImageGenerator
import QtQuick.Templates as T

// A button with a text: four looks, three sizes. Under the mouse and held
// down it changes colour; it takes the keyboard (Tab, then Space or Enter);
// not offered, it is faint and answers nothing. With a command, a click runs
// it through the window's Commands, and the assistant's press of it too
// (AssistantPress).
T.Button {
    id: button

    enum Look { Plain, Primary, Danger, Ghost }
    enum Size { Small, Normal, Large }

    property int look: PushButton.Look.Plain
    property int size: PushButton.Size.Normal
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
    readonly property bool filled: look === PushButton.Look.Primary || look === PushButton.Look.Danger
    readonly property color atRest: look === PushButton.Look.Primary ? Theme.accent
                                  : look === PushButton.Look.Danger ? Theme.danger
                                  : look === PushButton.Look.Ghost ? "transparent" : Theme.raised
    readonly property color underMouse: look === PushButton.Look.Primary ? Theme.accentHover
                                      : look === PushButton.Look.Danger ? Theme.dangerHover
                                      : look === PushButton.Look.Ghost ? Theme.raised : Theme.hover
    readonly property color heldDown: look === PushButton.Look.Primary ? Theme.accentPressed
                                    : look === PushButton.Look.Danger ? Theme.dangerPressed : Theme.selected
    readonly property int sidePadding: size === PushButton.Size.Small ? Theme.space8
                                     : size === PushButton.Size.Large ? Theme.space16 : Theme.space12
    readonly property int corner: size === PushButton.Size.Large ? Theme.radiusField : Theme.radiusControl

    implicitWidth: label.implicitWidth + 2 * sidePadding
    implicitHeight: size === PushButton.Size.Small ? Theme.controlChip
                  : size === PushButton.Size.Large ? Theme.controlHero : Theme.control
    padding: 0
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    opacity: enabled ? 1 : Theme.offOpacity
    // Enter presses as Space does, on every system (Qt asks the system which
    // keys press a button, and Windows says Space alone).
    enabled: whyNot.length === 0
    onClicked: if (command.length > 0) Commands.run(command)
    Keys.onReturnPressed: click()
    Keys.onEnterPressed: click()

    background: Rectangle {
        radius: button.corner
        color: button.down || assist.active ? button.heldDown : button.lit ? button.underMouse : button.atRest
        border.width: Theme.hairline
        border.color: button.look !== PushButton.Look.Plain ? "transparent"
                    : button.lit ? Theme.lineStrong : Theme.line

        Behavior on color { ColorAnimation { duration: Theme.hoverMs } }
    }
    contentItem: Text {
        id: label
        text: button.text
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        color: button.filled ? Theme.textBright
             : button.look === PushButton.Look.Ghost && !button.lit ? Theme.textMuted : Theme.text
        font.pixelSize: button.size === PushButton.Size.Small ? Theme.textLabel
                      : button.size === PushButton.Size.Large ? Theme.textTitle : Theme.textBody
        font.weight: button.look === PushButton.Look.Primary ? Theme.weightStrong : Theme.weightRegular
    }

    HoverHandler { cursorShape: Qt.PointingHandCursor }
    FocusRing {
        visible: button.visualFocus && !assist.active
        corner: button.corner
    }
    AssistantPress {
        id: assist
        name: button.controlName
        corner: button.corner
        own: button.command.length === 0
        onFired: button.clicked()
    }
}
