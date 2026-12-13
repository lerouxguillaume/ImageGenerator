import QtQuick
import QtQuick.Effects

// One notice: a round mark that says its kind (done, or an error), its title
// and its text, a cross to close it. What it says and how long it stays are
// not its business (notice::List).
Rectangle {
    id: card

    property bool error: false
    property string title
    property string text
    signal closed()

    width: Theme.noticeWidth
    height: Math.max(words.implicitHeight, mark.height) + 2 * Theme.space10
    radius: Theme.radiusCard
    color: error ? Theme.noticeErrorBack : Theme.raised
    border.width: Theme.hairline
    border.color: error ? Theme.noticeErrorLine : Theme.line
    Accessible.role: Accessible.AlertMessage
    Accessible.name: title + ". " + text

    RectangularShadow {
        anchors.fill: parent
        z: -1
        offset.y: Theme.shadowDrop
        radius: card.radius
        blur: Theme.shadowBlur
        color: Theme.shadow
    }
    Rectangle {
        id: mark
        anchors.left: parent.left
        anchors.leftMargin: Theme.space12
        anchors.top: parent.top
        anchors.topMargin: Theme.space10
        width: Theme.noticeIcon
        height: Theme.noticeIcon
        radius: height / 2
        color: card.error ? Theme.errorIconBack : Theme.okBack

        Icon {
            anchors.centerIn: parent
            path: card.error ? Icons.alert : Icons.check
            color: card.error ? Theme.errorText : Theme.okText
            size: Theme.iconTiny
            stroke: Theme.iconStrokeBold
        }
    }
    Column {
        id: words
        anchors.left: mark.right
        anchors.leftMargin: Theme.space10
        anchors.right: closer.left
        anchors.rightMargin: Theme.space6
        anchors.top: parent.top
        anchors.topMargin: Theme.space10
        spacing: Theme.space2

        Text {
            width: parent.width
            text: card.title
            color: Theme.text
            font.pixelSize: Theme.textBody
            font.weight: Theme.weightStrong
            wrapMode: Text.Wrap
        }
        Text {
            width: parent.width
            visible: text.length > 0
            text: card.text
            color: Theme.textSoft
            font.pixelSize: Theme.textBody
            wrapMode: Text.Wrap
        }
    }
    Rectangle {
        id: closer
        anchors.right: parent.right
        anchors.rightMargin: Theme.space8
        anchors.top: parent.top
        anchors.topMargin: Theme.space8
        width: Theme.controlChip
        height: Theme.controlChip
        radius: Theme.radiusControl
        color: closePointer.pressed ? Theme.selected : closePointer.containsMouse ? Theme.hover : "transparent"
        Accessible.role: Accessible.Button
        Accessible.name: "Close"

        Icon {
            anchors.centerIn: parent
            path: Icons.x
            color: closePointer.containsMouse ? Theme.textBright : Theme.textMuted
            size: Theme.iconTiny
        }
        MouseArea {
            id: closePointer
            anchors.fill: parent
            hoverEnabled: true
            cursorShape: Qt.PointingHandCursor
            onClicked: card.closed()
        }
    }
}
