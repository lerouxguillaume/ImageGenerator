import QtQuick
import ImageGenerator

// The frame's notices, one card each: what stays and what leaves is decided
// in C++ (notice::List); this only draws what is shown now.
Column {
    spacing: Theme.gapSmall

    Repeater {
        model: Notices.shown

        Rectangle {
            id: card

            required property var modelData

            width: Theme.noticeWidth
            height: words.implicitHeight + 2 * Theme.gap
            radius: Theme.radius
            color: Theme.panel
            border.color: modelData.error ? Theme.error : Theme.line
            Accessible.role: Accessible.AlertMessage
            Accessible.name: modelData.title + ". " + modelData.text

            Column {
                id: words
                anchors.left: parent.left
                anchors.right: closer.left
                anchors.top: parent.top
                anchors.margins: Theme.gap
                spacing: Theme.gapSmall / 2

                Text {
                    width: parent.width
                    text: card.modelData.title
                    color: card.modelData.error ? Theme.error : Theme.text
                    font.pixelSize: Theme.textSize
                    font.bold: true
                    wrapMode: Text.Wrap
                }
                Text {
                    width: parent.width
                    text: card.modelData.text
                    color: Theme.text
                    font.pixelSize: Theme.textSize
                    wrapMode: Text.Wrap
                }
            }
            Rectangle {
                id: closer
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: Theme.gapSmall
                width: Theme.controlHeight * 2 / 3
                height: width
                radius: Theme.radius
                color: closePointer.containsMouse ? Theme.line : "transparent"
                Accessible.role: Accessible.Button
                Accessible.name: "Close"

                Text {
                    anchors.centerIn: parent
                    text: "×"
                    color: Theme.textDim
                    font.pixelSize: Theme.titleSize
                }
                MouseArea {
                    id: closePointer
                    anchors.fill: parent
                    hoverEnabled: true
                    onClicked: Notices.close(card.modelData.id)
                }
            }
        }
    }
}
