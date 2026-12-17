pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Templates as T
import ImageGenerator

// The Pick the best step of the Train screen: a training's files side by side,
// each the same prompt and seed (its sheet). Above, the training (a menu when
// the dataset has several), the sheet's prompt and seed, Make the sheet or
// Stop, and what the images are made with; the grid, "In use" on the file the
// LoRA list has, a click picks one and a double click opens it large (Escape,
// or a click, closes it; the arrows go to the next); under it which file the
// list has, Use this one (asked once more when the LoRA there is none of the
// training's files) and Try it in Create. Layout only: what is made, read and
// written is PickPage's.
Item {
    id: step

    required property PickPage pick

    // The image opened large; -1: none.
    property int large: -1

    readonly property string whyNotMake: Commands.why["train.makesheet"] ?? ""
    readonly property bool going: step.pick.making || step.pick.sheetWaits

    Keys.onEscapePressed: step.large = -1
    Keys.onLeftPressed: if (step.large > 0) step.large -= 1
    Keys.onRightPressed: if (step.large >= 0 && step.large < step.pick.count - 1) step.large += 1
    onVisibleChanged: if (!visible) step.large = -1

    // No training with files.
    Text {
        anchors.centerIn: parent
        visible: step.pick.name.length === 0
        text: "No training of this dataset has files yet"
        color: Theme.textDim
        font.pixelSize: Theme.textLead
    }

    // ── The training, the prompt and seed, Make ─────────────────────────────
    Column {
        id: top
        visible: step.pick.name.length > 0
        anchors.left: parent.left
        anchors.leftMargin: Theme.space24
        anchors.right: parent.right
        anchors.rightMargin: Theme.space24
        anchors.top: parent.top
        anchors.topMargin: Theme.space16
        spacing: Theme.space10

        Row {
            spacing: Theme.space12

            Chip {
                id: runChip
                anchors.verticalCenter: parent.verticalCenter
                text: step.pick.name
                arrow: step.pick.runNames.length > 1
                checked: true
                acts: false
                onClicked: if (step.pick.runNames.length > 1) runs.toggle()

                Menu {
                    id: runs
                    width: Theme.menuWidth
                    choices: step.pick.runNames
                    current: step.pick.runIndex
                    onPicked: (index) => Qt.callLater(runs.pick, index)
                    function pick(index: int) { Commands.run("train.pickrun", step.pick.runAt(index)) }
                }
            }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: step.pick.facts
                color: Theme.textDim
                font.pixelSize: Theme.textLabel
                textFormat: Text.PlainText
            }
        }
        Item {
            width: parent.width
            height: make.height

            Field {
                id: promptField
                anchors.left: parent.left
                anchors.right: seedField.left
                anchors.rightMargin: Theme.space8
                anchors.verticalCenter: parent.verticalCenter
                name: "The sheet's prompt"
                controlName: "train.sheetprompt"
                text: step.pick.prompt
                enabled: !step.going
                onCommitted: (typed) => step.pick.setPrompt(typed)
            }
            Field {
                id: seedField
                anchors.right: make.left
                anchors.rightMargin: Theme.space12
                anchors.verticalCenter: parent.verticalCenter
                width: Theme.sliderFieldWidth * 2
                name: "Seed"
                controlName: "train.sheetseed"
                text: step.pick.seed
                enabled: !step.going
                onCommitted: (typed) => step.pick.setSeed(typed)
            }
            PushButton {
                id: make
                visible: !step.going
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                look: PushButton.Look.Primary
                path: Icons.compare
                text: "Make the sheet"
                command: "train.makesheet"
            }
            PushButton {
                visible: step.going
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                path: Icons.stop
                text: step.pick.making ? "Stop" : "Take it out of the line"
                command: "train.stopsheet"
            }
        }
        // How far the sheet is.
        Rectangle {
            visible: step.pick.making
            width: parent.width
            height: Theme.progressBarHeight
            radius: height / 2
            color: Theme.raised

            Rectangle {
                width: step.pick.sheetShare < 0 ? parent.width : parent.width * step.pick.sheetShare
                height: parent.height
                radius: parent.radius
                color: Theme.accent
                opacity: step.pick.sheetShare < 0 ? Theme.pulseLow : 1
            }
        }
        Text {
            width: parent.width
            text: step.going ? step.pick.sheetLine
                  : step.whyNotMake.length > 0 ? step.whyNotMake
                  : step.pick.willLine
            color: step.going ? Theme.textSoft : Theme.textDim
            font.pixelSize: Theme.textLabel
            wrapMode: Text.Wrap
            textFormat: Text.PlainText
        }
        Text {
            width: parent.width
            visible: text.length > 0 && !step.going
            text: step.pick.endLine.length > 0 ? step.pick.endLine : step.pick.madeLine
            color: Theme.textDim
            font.pixelSize: Theme.textLabel
            wrapMode: Text.Wrap
            textFormat: Text.PlainText
        }
    }

    // ── The images ──────────────────────────────────────────────────────────
    GridView {
        id: grid

        readonly property int gap: Theme.space10
        readonly property int columns: Math.max(1, Math.floor(width / (Theme.sheetTile + gap)))

        visible: step.pick.name.length > 0
        anchors.left: parent.left
        anchors.leftMargin: Theme.space24
        anchors.right: parent.right
        anchors.rightMargin: Theme.space24 - gap
        anchors.top: top.bottom
        anchors.topMargin: Theme.space16
        anchors.bottom: bottom.top
        anchors.bottomMargin: Theme.space12
        cellWidth: Math.floor(width / columns)
        cellHeight: (cellWidth - gap) * Theme.sheetTileHeight / Theme.sheetTile + Theme.control + gap
        boundsBehavior: Flickable.StopAtBounds
        clip: true
        model: step.pick.cells

        delegate: Item {
            id: cell

            required property int index
            required property var modelData
            readonly property bool picked: index === step.pick.picked

            width: grid.cellWidth
            height: grid.cellHeight

            Rectangle {
                id: frame
                width: parent.width - grid.gap
                height: parent.height - grid.gap - Theme.control
                radius: Theme.radiusSmall
                color: Theme.card
                border.width: cell.picked ? Theme.litBorder : Theme.hairline
                border.color: cell.picked ? Theme.accentLit : cellMouse.hovered ? Theme.textDim : Theme.line

                Image {
                    anchors.fill: parent
                    anchors.margins: Theme.space4
                    source: cell.modelData.source
                    fillMode: Image.PreserveAspectFit
                    asynchronous: true
                    mipmap: true
                    cache: false
                    retainWhileLoading: false
                    sourceSize.width: Theme.sheetTile * 2
                    sourceSize.height: Theme.sheetTileHeight * 2
                }
                Text {
                    anchors.centerIn: parent
                    visible: cell.modelData.source.length === 0
                    text: step.pick.making ? "Being made…" : "No image yet"
                    color: Theme.textDim
                    font.pixelSize: Theme.textLabel
                }
                HoverHandler {
                    id: cellMouse
                    cursorShape: Qt.PointingHandCursor
                }
                TapHandler {
                    onTapped: Commands.run("train.pickimage", String(cell.index))
                    onDoubleTapped: if (cell.modelData.source.length > 0) {
                        step.large = cell.index
                        step.forceActiveFocus()
                    }
                }
            }
            Row {
                anchors.top: frame.bottom
                anchors.left: frame.left
                height: Theme.control
                spacing: Theme.space8

                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: cell.modelData.label
                    color: cell.picked ? Theme.text : Theme.textDim
                    font.pixelSize: Theme.textLabel
                    font.weight: cell.picked ? Theme.weightStrong : Theme.weightRegular
                }
                Rectangle {
                    visible: cell.modelData.inUse
                    anchors.verticalCenter: parent.verticalCenter
                    width: inUse.implicitWidth + 2 * Theme.space6
                    height: inUse.implicitHeight + Theme.space2 * 2
                    radius: height / 2
                    color: Theme.okBack

                    Text {
                        id: inUse
                        anchors.centerIn: parent
                        text: "In use"
                        color: Theme.okText
                        font.pixelSize: Theme.textCaption
                        font.weight: Theme.weightStrong
                    }
                }
            }
        }
        T.ScrollBar.vertical: gridMark
    }
    ScrollMark {
        id: gridMark
        visible: grid.visible && size < 1
        anchors.right: parent.right
        anchors.top: grid.top
        anchors.bottom: grid.bottom
    }

    // ── Which file the list has, Use this one, Try it ───────────────────────
    Item {
        id: bottom
        visible: step.pick.name.length > 0
        anchors.left: parent.left
        anchors.leftMargin: Theme.space24
        anchors.right: parent.right
        anchors.rightMargin: Theme.space24
        anchors.bottom: parent.bottom
        anchors.bottomMargin: Theme.space16
        height: use.height

        Text {
            anchors.left: parent.left
            anchors.right: buttons.left
            anchors.rightMargin: Theme.space12
            anchors.verticalCenter: parent.verticalCenter
            readonly property string whyNot: Commands.why["train.use"] ?? ""
            text: use.asking ? step.pick.useAsk
                  : step.pick.keptLine + (whyNot.length > 0 ? "  ·  " + whyNot : "")
            color: use.asking ? Theme.errorText : Theme.textDim
            font.pixelSize: Theme.textLabel
            wrapMode: Text.Wrap
            textFormat: Text.PlainText
        }
        Row {
            id: buttons
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            spacing: Theme.space8

            PushButton {
                visible: use.asking
                text: "Keep it"
                onClicked: use.asking = false
            }
            PushButton {
                id: use
                // The LoRA there is none of the training's files: once more.
                property bool asking: false

                look: asking ? PushButton.Look.Danger : PushButton.Look.Primary
                path: Icons.check
                text: asking ? "Replace it" : "Use this one"
                controlName: "train.use"
                enabled: (Commands.why["train.use"] ?? "") === ""
                onClicked: {
                    if (step.pick.useAsk.length > 0 && !asking) {
                        asking = true
                        useAgain.restart()
                        return
                    }
                    asking = false
                    Commands.run("train.use")
                }

                Timer {
                    id: useAgain
                    interval: Theme.askAgainMs
                    // Not while the mouse is on it: "Try it in Create" would come under it (QA pass 44).
                    onTriggered: use.hovered ? restart() : use.asking = false
                }
            }
            PushButton {
                visible: !use.asking
                path: Icons.create
                text: "Try it in Create"
                command: "train.tryit"
            }
        }
    }

    // ── One image large ─────────────────────────────────────────────────────
    Rectangle {
        anchors.fill: parent
        visible: step.large >= 0
        color: Theme.window

        Image {
            anchors.fill: parent
            anchors.margins: Theme.space24
            anchors.bottomMargin: Theme.space24 + Theme.control
            source: step.pick.sourceAt(step.large)
            fillMode: Image.PreserveAspectFit
            asynchronous: true
            mipmap: true
            cache: false
            sourceSize.width: Theme.captionImageMax
            sourceSize.height: Theme.captionImageMax
        }
        Text {
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.bottom: parent.bottom
            anchors.bottomMargin: Theme.space16
            text: step.large >= 0 ? step.pick.labelAt(step.large) + "  ·  ← → the others  ·  Escape closes" : ""
            color: Theme.textDim
            font.pixelSize: Theme.textLabel
        }
        TapHandler { onTapped: step.large = -1 }
    }
}
