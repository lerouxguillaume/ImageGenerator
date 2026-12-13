import QtQuick
import ImageGenerator

// The bar across the top of the window: the app's mark and name, and at the
// right the graphics card's memory and the button of the Activity panel,
// with its count; in the middle the search, which opens over the page.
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
        id: name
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
    SearchButton {
        anchors.centerIn: parent
        // Narrower in a window that has no room for it between the two sides.
        width: Math.min(implicitWidth, sides.x - name.x - name.width - 2 * Theme.space16)
        visible: width > Theme.menuWidth / 2
        command: "frame.search"
    }
    Row {
        id: sides
        anchors.right: parent.right
        anchors.rightMargin: Theme.space16
        anchors.verticalCenter: parent.verticalCenter
        spacing: Theme.space12

        MemoryMeter {
            anchors.verticalCenter: parent.verticalCenter
            used: GpuMeter.used
            level: GpuMeter.level
            tip: GpuMeter.tip
        }
        IconButton {
            path: Icons.activity
            tip: "Activity"
            tipSide: Tooltip.Side.Below
            checked: Activity.open
            count: Activity.count
            alert: Activity.alert
            command: "frame.activity"
        }
    }
}
