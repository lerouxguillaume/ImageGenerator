import QtQuick
import ImageGenerator

// The tools beside the image, one of them in hand. Each is a command.
Rectangle {
    id: column

    // The one in hand, by its name.
    property string tool

    width: tools.implicitWidth + 2 * Theme.space6
    height: tools.implicitHeight + 2 * Theme.space6
    radius: Theme.radiusCard
    color: Theme.card
    border.width: Theme.hairline
    border.color: Theme.line

    Column {
        id: tools
        anchors.centerIn: parent
        spacing: Theme.space4

        IconButton {
            path: Icons.select
            tip: "Select"
            tipSide: Tooltip.Side.Right
            checked: column.tool === "select"
            command: "create.select"
        }
        IconButton {
            path: Icons.brush
            tip: whyNot.length > 0 ? whyNot : "Paint the area to redraw"
            tipSide: Tooltip.Side.Right
            checked: column.tool === "paint"
            command: "create.paint"
        }
        IconButton {
            path: Icons.extend
            tip: whyNot.length > 0 ? whyNot : "Extend the image"
            tipSide: Tooltip.Side.Right
            checked: column.tool === "extend"
            command: "create.extend"
        }
        IconButton {
            path: Icons.pose
            tip: whyNot.length > 0 ? whyNot : "Guide: pose, edges or depth from a picture"
            tipSide: Tooltip.Side.Right
            checked: column.tool === "guide"
            command: "create.guide"
        }
        IconButton {
            path: Icons.regions
            tip: "Regions: a text for each part of the image"
            tipSide: Tooltip.Side.Right
            checked: column.tool === "regions"
            command: "create.regions"
        }
    }
}
