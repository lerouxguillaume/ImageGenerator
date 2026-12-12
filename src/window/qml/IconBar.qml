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
        anchors.topMargin: Theme.gapSmall
        anchors.horizontalCenter: parent.horizontalCenter
        spacing: Theme.gapSmall

        Repeater {
            model: bar.screens

            Rectangle {
                id: entry

                required property int index
                required property string modelData
                readonly property bool lit: bar.current === index

                width: Theme.iconSize
                height: Theme.iconSize
                radius: Theme.radius
                color: lit ? Theme.panel : (pointer.containsMouse ? Theme.window : "transparent")
                border.color: lit ? Theme.accent : "transparent"
                Accessible.role: Accessible.Button
                Accessible.name: modelData

                Behavior on color { ColorAnimation { duration: Theme.pressMs } }

                Text {
                    anchors.centerIn: parent
                    text: entry.modelData.charAt(0)
                    color: entry.lit ? Theme.accent : Theme.textDim
                    font.pixelSize: Theme.titleSize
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
