import QtQuick
import ImageGenerator

// What can be done with the image shown, over its foot. Each tool is a
// command, offered or not with its reason.
Rectangle {
    id: bar

    // The composition of an image is kept for the next runs.
    property bool keeps: false

    width: tools.implicitWidth + 2 * Theme.space4
    height: tools.implicitHeight + 2 * Theme.space4
    radius: Theme.radiusCard
    color: Theme.glass
    border.width: Theme.hairline
    border.color: Theme.line

    Row {
        id: tools
        anchors.centerIn: parent
        spacing: Theme.space2

        ImageTool {
            text: "Vary"
            path: Icons.vary
            tip: "Another of this image: its settings, a new seed"
            command: "create.vary"
        }
        ImageTool {
            text: "Keep"
            path: Icons.lock
            tip: "Keep the composition: change the prompt, then Generate"
            command: "create.keep"
            checked: bar.keeps
        }
        Item {
            width: Theme.space8
            height: Theme.controlField

            Rectangle {
                anchors.centerIn: parent
                width: Theme.hairline
                height: Theme.iconNav
                color: Theme.line
            }
        }
        ImageTool { path: Icons.copy; tip: "Copy"; command: "create.copy" }
        ImageTool { path: Icons.trash; tip: "Delete"; command: "create.delete" }
    }
}
