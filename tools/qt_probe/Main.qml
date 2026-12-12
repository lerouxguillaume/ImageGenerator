import QtQuick

// The probe's one page: shapes, text with accents, a field to type in, and
// something that moves (so a stuck or stuttering frame shows).
Window {
    width: 720
    height: 440
    visible: true
    title: "qt_probe"
    color: "#17110e"

    Rectangle {
        id: card
        anchors.centerIn: parent
        width: 520
        height: 260
        radius: 14
        color: "#241a15"
        border.color: "#4a362b"

        Column {
            anchors.centerIn: parent
            spacing: 16

            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                text: "Fenêtre d'essai — Qt Quick"
                color: "#f1e6dc"
                font.pixelSize: 26
            }
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                text: "éàçùœ ÉÀÇ  ·  1234567890  ·  " + Qt.platform.os
                color: "#b79f8e"
                font.pixelSize: 15
            }
            Rectangle {
                anchors.horizontalCenter: parent.horizontalCenter
                width: 360
                height: 36
                radius: 8
                color: "#17110e"
                border.color: field.activeFocus ? "#e08a4a" : "#4a362b"

                TextInput {
                    id: field
                    anchors.fill: parent
                    anchors.margins: 9
                    color: "#f1e6dc"
                    selectionColor: "#e08a4a"
                    font.pixelSize: 15
                    clip: true
                    text: "tapez ici : é, ñ, 日本"
                }
            }
            Rectangle {
                id: bar
                width: 360
                height: 6
                radius: 3
                color: "#33251d"
                anchors.horizontalCenter: parent.horizontalCenter

                Rectangle {
                    width: 60
                    height: parent.height
                    radius: 3
                    color: "#e08a4a"
                    SequentialAnimation on x {
                        loops: Animation.Infinite
                        NumberAnimation { from: 0; to: 300; duration: 1400; easing.type: Easing.InOutCubic }
                        NumberAnimation { from: 300; to: 0; duration: 1400; easing.type: Easing.InOutCubic }
                    }
                }
            }
        }
    }
}
