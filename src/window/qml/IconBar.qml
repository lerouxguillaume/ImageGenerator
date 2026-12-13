import QtQuick

// The left bar: one entry per screen. Letters stand for the icons until the
// design system has them.
Rectangle {
    id: bar

    property int current: 1
    readonly property var screens: ["Assistant", "Create", "Train", "Library", "Models", "Settings"]

    width: Theme.iconBarWidth
    color: Theme.bar

    Column {
        anchors.top: parent.top
        anchors.topMargin: Theme.space12
        anchors.horizontalCenter: parent.horizontalCenter
        spacing: Theme.space6

        Repeater {
            model: bar.screens

            Rectangle {
                id: entry

                required property int index
                required property string modelData
                readonly property bool lit: bar.current === index

                width: Theme.controlLarge
                height: Theme.controlLarge
                radius: Theme.radiusField
                color: lit ? Theme.navOn : (pointer.containsMouse ? Theme.raised : "transparent")
                Accessible.role: Accessible.Button
                Accessible.name: modelData

                Behavior on color { ColorAnimation { duration: Theme.hoverMs } }

                Text {
                    anchors.centerIn: parent
                    text: entry.modelData.charAt(0)
                    color: entry.lit ? Theme.accentLit : Theme.textDim
                    font.pixelSize: Theme.textTitle
                }
                MouseArea {
                    id: pointer
                    anchors.fill: parent
                    hoverEnabled: true
                    onClicked: bar.current = entry.index
                }
            }
        }
    }
}
