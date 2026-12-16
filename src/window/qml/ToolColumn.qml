import QtQuick
import ImageGenerator

// The tools beside the image, one of them in hand or none. Each is a command;
// the one in hand, pressed again, is put down.
Rectangle {
    id: column

    // The one in hand, by its name; empty: none.
    property string tool

    width: tools.implicitWidth + 2 * Theme.space6
    height: tools.implicitHeight + 2 * Theme.space6
    radius: Theme.radiusCard
    color: Theme.card
    border.width: Theme.hairline
    border.color: Theme.line

    component Tool: IconButton {
        property string name
        // What it is for, when it is not in hand.
        property string does
        // Its name for the assistant, whatever a press does: it asks for the
        // tool, and never puts it down by that.
        property string takesCommand

        tipSide: Tooltip.Side.Right
        checked: column.tool.length > 0 && takesCommand === "create." + column.tool
        command: checked ? "create.putdown" : takesCommand
        controlName: takesCommand
        tip: checked ? "Put " + name + " down" : whyNot.length > 0 ? whyNot : does
    }

    Column {
        id: tools
        anchors.centerIn: parent
        spacing: Theme.space4

        Tool { path: Icons.brush; name: "Paint"; does: "Paint the area to redraw"; takesCommand: "create.paint" }
        Tool { path: Icons.extend; name: "Extend"; does: "Extend the image"; takesCommand: "create.extend" }
        Tool { path: Icons.pose; name: "Guide"; does: "Guide: pose, edges or depth from a picture"; takesCommand: "create.guide" }
        Tool { path: Icons.regions; name: "Regions"; does: "Regions: a text for each part of the image"; takesCommand: "create.regions" }
    }
}
