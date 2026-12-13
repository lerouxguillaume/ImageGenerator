import QtQuick
import ImageGenerator

// The bar across the top of the window: the app's mark and name, and at the
// right the graphics card's memory. The search with its commands (step 3)
// and Activity come to it with what they open (roadmap_ui.md).
Rectangle {
    id: bar

    height: Theme.topBarHeight
    color: Theme.bar

    // The line between the bar and the page.
    Rectangle {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        height: Theme.hairline
        color: Theme.lineSoft
    }
    Row {
        anchors.left: parent.left
        anchors.leftMargin: Theme.topBarLeft
        anchors.verticalCenter: parent.verticalCenter
        spacing: Theme.space10

        Rectangle {
            anchors.verticalCenter: parent.verticalCenter
            width: Theme.markSize
            height: Theme.markSize
            radius: Theme.markRadius
            color: Theme.accent

            Icon {
                anchors.centerIn: parent
                path: Icons.create
                size: Theme.iconSmall
                color: Theme.textBright
            }
        }
        Text {
            anchors.verticalCenter: parent.verticalCenter
            text: "Image generator"
            color: Theme.text
            font.pixelSize: Theme.textTitle
            font.weight: Theme.weightStrong
        }
    }
    MemoryMeter {
        anchors.right: parent.right
        anchors.rightMargin: Theme.space16 + Theme.space4
        anchors.verticalCenter: parent.verticalCenter
        used: GpuMeter.used
        level: GpuMeter.level
        tip: GpuMeter.tip
    }
}
