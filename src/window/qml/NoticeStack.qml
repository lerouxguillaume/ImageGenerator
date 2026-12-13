import QtQuick
import ImageGenerator

// The frame's notices, one card each: what stays and what leaves is decided
// in C++ (notice::List); this only draws what is shown now.
Column {
    spacing: Theme.space8

    Repeater {
        model: Notices.shown

        Rectangle {
            id: card

            required property var modelData

            width: Theme.noticeWidth
            height: words.implicitHeight + 2 * Theme.space12
            radius: Theme.radiusField
            color: modelData.error ? Theme.errorBack : Theme.raised
            border.color: modelData.error ? Theme.errorLine : Theme.line
            Accessible.role: Accessible.AlertMessage
            Accessible.name: modelData.title + ". " + modelData.text

            Column {
                id: words
                anchors.left: parent.left
                anchors.right: closer.left
                anchors.top: parent.top
                anchors.margins: Theme.space12
                spacing: Theme.space4

                Text {
                    width: parent.width
                    text: card.modelData.title
                    color: card.modelData.error ? Theme.errorText : Theme.text
                    font.pixelSize: Theme.textBody
                    font.weight: Theme.weightStrong
                    wrapMode: Text.Wrap
                }
                Text {
                    width: parent.width
                    text: card.modelData.text
                    color: Theme.text
                    font.pixelSize: Theme.textBody
                    wrapMode: Text.Wrap
                }
            }
            Rectangle {
                id: closer
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: Theme.space6
                width: Theme.controlChip
                height: width
                radius: Theme.radiusSmall
                color: closePointer.containsMouse ? Theme.hover : "transparent"
                Accessible.role: Accessible.Button
                Accessible.name: "Close"

                Text {
                    anchors.centerIn: parent
                    text: "×"
                    color: Theme.textDim
                    font.pixelSize: Theme.textTitle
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
