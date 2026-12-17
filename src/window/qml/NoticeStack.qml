import QtQuick
import ImageGenerator

// The frame's notices, one card each, the oldest at the top: what stays and
// what leaves is decided in C++ (notice::List); this only draws what is shown
// now.
Column {
    spacing: Theme.space8

    // A notice under the mouse does not leave: its Undo can be reached.
    HoverHandler { onHoveredChanged: Notices.hold(hovered) }

    Repeater {
        model: Notices.shown

        NoticeCard {
            required property var modelData

            error: modelData.error
            title: modelData.title
            text: modelData.text
            action: modelData.action
            actionCommand: modelData.command
            onClosed: Commands.run("notice.close", String(modelData.id))
        }
    }
}
