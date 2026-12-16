pragma ComponentBehavior: Bound
import QtQuick
import ImageGenerator

// The boxes of the Regions tool over the image, and the mouse that draws,
// moves and sizes them. It lies exactly on what a run will make; what a press
// takes is region::Boxes's to say.
Item {
    id: layer

    required property RegionBoxes regions
    // How far from an edge the mouse still takes it, as shares.
    readonly property real nearX: Theme.space8 / Math.max(width, 1)
    readonly property real nearY: Theme.space8 / Math.max(height, 1)

    Repeater {
        model: layer.regions.count

        // Dark around light, to be seen on any image.
        Rectangle {
            id: box

            required property int index
            readonly property rect at: layer.regions.rects[index] ?? Qt.rect(0, 0, 0, 0)
            readonly property bool chosen: layer.regions.selected === index

            x: at.x * layer.width
            y: at.y * layer.height
            z: chosen ? 1 : 0
            width: at.width * layer.width
            height: at.height * layer.height
            color: "transparent"
            border.width: Theme.hairline + Theme.litBorder
            border.color: Theme.window

            Rectangle {
                anchors.fill: parent
                anchors.margins: Theme.hairline
                color: "transparent"
                border.width: box.chosen ? Theme.litBorder : Theme.hairline
                border.color: box.chosen ? Theme.accentLit : Theme.textBright
            }
            // Its number and its text, as wide as there is room.
            Rectangle {
                x: Theme.space6
                y: Theme.space6
                width: Math.min(words.implicitWidth + 2 * Theme.space6, box.width - 2 * Theme.space6)
                height: words.implicitHeight + 2 * Theme.space2
                radius: Theme.radiusTiny
                color: box.chosen ? Theme.accent : Theme.glass

                Text {
                    id: words
                    anchors.fill: parent
                    anchors.leftMargin: Theme.space6
                    anchors.rightMargin: Theme.space6
                    verticalAlignment: Text.AlignVCenter
                    text: {
                        const said = layer.regions.texts[box.index] ?? ""
                        return (box.index + 1) + (said.trim().length > 0 ? "  " + said : "")
                    }
                    textFormat: Text.PlainText
                    elide: Text.ElideRight
                    maximumLineCount: 1
                    color: Theme.textBright
                    font.pixelSize: Theme.textLabel
                }
            }
        }
    }
    MouseArea {
        id: mouse
        // A little out of the image: an edge on its border can be taken too.
        anchors.fill: parent
        anchors.margins: -Theme.space6
        hoverEnabled: true
        preventStealing: true

        function across(x) { return (x - Theme.space6) / Math.max(layer.width, 1) }
        function down(y) { return (y - Theme.space6) / Math.max(layer.height, 1) }

        onPressed: (event) => {
            // A text that had the keyboard leaves it: Delete is the box's now.
            mouse.forceActiveFocus(Qt.MouseFocusReason)
            layer.regions.press(across(event.x), down(event.y), layer.nearX, layer.nearY)
        }
        onPositionChanged: (event) => {
            if (pressed) layer.regions.dragTo(across(event.x), down(event.y))
            else cursorShape = layer.regions.cursorAt(across(event.x), down(event.y), layer.nearX, layer.nearY)
        }
        onReleased: layer.regions.release()
        onCanceled: layer.regions.release()
    }
}
