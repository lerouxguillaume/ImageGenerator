import QtQuick
import ImageGenerator

// What can be done with the image shown, over its foot. Each tool is a
// command, offered or not with its reason.
Rectangle {
    id: bar

    // The composition of an image is kept for the next runs.
    property bool keeps: false
    // The runs start from the image shown.
    property bool redraws: false
    // How wide it may be: past that the tools go on a second line.
    property real room: Infinity
    required property UpscaleChoice upscale
    required property ImageActions actions

    width: tools.width + 2 * Theme.space4
    height: tools.implicitHeight + 2 * Theme.space4
    radius: Theme.radiusCard
    color: Theme.glass
    border.width: Theme.hairline
    border.color: Theme.line

    Flow {
        id: tools

        readonly property real oneLine: {
            let sum = -spacing
            for (const tool of children) sum += tool.width + spacing
            return sum
        }

        anchors.centerIn: parent
        width: Math.min(oneLine, bar.room - 2 * Theme.space4)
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
        ImageTool {
            path: Icons.redraw
            tip: "Redraw from this image"
            command: "create.redraw"
            checked: bar.redraws
        }
        ImageTool { path: Icons.sharpen; tip: bar.actions.sharpenSaid; command: "create.sharpen" }
        ImageTool { path: Icons.face; tip: "Fix faces"; command: "create.faces" }
        ImageTool { id: enlarge; path: Icons.upscale; tip: bar.upscale.said; command: "create.upscale" }
        ImageTool {
            path: Icons.down
            slim: true
            tip: upscalers.visible ? "" : "Upscaler and size"
            offeredAs: "create.upscaler"
            controlName: "create.upscaler"
            onClicked: upscalers.toggle()

            Menu {
                id: upscalers
                x: parent.width - width
                width: Theme.menuWideWidth
                above: true
                segments: bar.upscale.factors
                segment: bar.upscale.factorAt
                choices: bar.upscale.names
                notes: bar.upscale.notes
                current: bar.upscale.current
                onPicked: (index) => Commands.run("create.upscaler", bar.upscale.idAt(index))
                onSegmentPicked: (index) => Commands.run("create.upscalefactor", bar.upscale.factorValueAt(index))
            }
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
