import QtQuick
import ImageGenerator

// The frame's notices, one card each, the oldest at the top: what stays and
// what leaves is decided in C++ (notice::List); this only draws what is shown
// now.
Column {
    spacing: Theme.space8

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
