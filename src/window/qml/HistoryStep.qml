import QtQuick
import QtQuick.Templates as T

// An image another one was made from, and how it was made itself: a click
// opens it. One that is not in the folder any more, and the image that is open
// (`here`), open nothing.
T.Button {
    id: step

    property string what
    property string file
    property url thumb
    property bool here: false

    implicitWidth: Theme.infoWidth
    implicitHeight: words.implicitHeight + 2 * Theme.space6
    padding: 0
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    enabled: !here && thumb.toString().length > 0
    Keys.onReturnPressed: (event) => { if (!event.isAutoRepeat) click() }
    Keys.onEnterPressed: (event) => { if (!event.isAutoRepeat) click() }
    Accessible.name: what + ", " + file

    background: Rectangle {
        radius: Theme.radiusControl
        color: step.here ? Theme.navOn : step.enabled && step.hovered ? Theme.raised : "transparent"
    }
    contentItem: Item {
        Rectangle {
            id: square
            anchors.left: parent.left
            anchors.leftMargin: Theme.space6
            anchors.verticalCenter: parent.verticalCenter
            width: Theme.controlField
            height: width
            color: Theme.card

            Image {
                anchors.fill: parent
                source: step.thumb
                fillMode: Image.PreserveAspectCrop
                asynchronous: true
                mipmap: true
            }
        }
        Column {
            id: words
            anchors.left: square.right
            anchors.leftMargin: Theme.space10
            anchors.right: parent.right
            anchors.rightMargin: Theme.space6
            anchors.verticalCenter: parent.verticalCenter
            spacing: Theme.space2

            Text {
                width: parent.width
                text: step.what
                color: Theme.text
                font.pixelSize: Theme.textBody
                wrapMode: Text.Wrap
            }
            Text {
                width: parent.width
                text: step.file
                color: Theme.textDim
                font.pixelSize: Theme.textCaption
                elide: Text.ElideMiddle
            }
        }
    }

    HoverHandler { cursorShape: step.enabled ? Qt.PointingHandCursor : Qt.ArrowCursor }
    FocusRing { visible: step.visualFocus }
}
