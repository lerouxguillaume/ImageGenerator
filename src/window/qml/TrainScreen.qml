pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Dialogs
import QtQuick.Templates as T
import ImageGenerator

// The Train screen: a header of four steps (Images, Captions, Train, Pick the
// best) with the dataset's chip, and under it the step shown. Images: what the
// dataset holds, as many in a row as the window has room for, a tick on each
// that has a caption (ticked: it goes into the training), files dropped on it
// copied in, a click on one its caption. Captions: CaptionsStep. Train:
// TrainStep. Pick the best: PickStep. Layout only: what is read and written,
// and what an image says, are DatasetImages', CaptionPage's, TrainPage's and
// PickPage's.
Item {
    id: page

    required property DatasetImages dataset
    required property CaptionPage captions
    required property TrainPage training
    required property PickPage pick

    // ── The header ──────────────────────────────────────────────────────────
    Item {
        id: header
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        height: Theme.controlLarge + 2 * Theme.space16

        Row {
            id: title
            anchors.left: parent.left
            anchors.leftMargin: Theme.space24
            anchors.verticalCenter: parent.verticalCenter
            spacing: Theme.space12

            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: "Train a LoRA"
                color: Theme.text
                font.pixelSize: Theme.textHeading
                font.weight: Theme.weightStrong
                Accessible.role: Accessible.Heading
                Accessible.name: text
            }
            Chip {
                id: datasetChip
                anchors.verticalCenter: parent.verticalCenter
                width: Math.min(implicitWidth, Theme.menuWidth)
                text: page.dataset.open ? page.dataset.name : "No dataset"
                arrow: true
                checked: page.dataset.open
                acts: false
                onClicked: datasets.toggle()

                // The datasets opened last, each with its folder; then a
                // folder chosen, the open one's folder shown, a new one.
                Menu {
                    id: datasets
                    width: Theme.menuWideWidth
                    readonly property int recent: page.dataset.recentNames.length
                    choices: page.dataset.recentNames.concat(["Open a folder…", "New dataset…"])
                                                     .concat(page.dataset.open ? ["Show the folder"] : [])
                    notes: page.dataset.recentFolders
                    current: page.dataset.recentRow
                    // After the menu has closed: opening one puts it first,
                    // and rows that change under the press keep the menu open.
                    onPicked: (index) => Qt.callLater(datasets.pick, index)
                    function pick(index: int) {
                        if (index < recent) Commands.run("train.dataset", page.dataset.recentFolderAt(index))
                        else if (index === recent) Commands.run("train.openfolder")
                        else if (index === recent + 1) making.open()
                        else Commands.run("train.showfolder")
                    }
                }
                // A new dataset: its name; where it goes is said under it.
                Popover {
                    id: making
                    width: Theme.menuWideWidth
                    onOpened: {
                        typedName.text = ""
                        typedName.forceActiveFocus()
                    }

                    Text {
                        width: parent.width
                        text: "New dataset"
                        color: Theme.text
                        font.pixelSize: Theme.textBody
                        font.weight: Theme.weightStrong
                    }
                    Field {
                        id: typedName
                        width: parent.width
                        name: "Its name"
                        onAccepted: making.make()
                    }
                    Text {
                        width: parent.width
                        text: page.dataset.newWhere.length > 0 ? "Made in " + page.dataset.newWhere
                              : "You choose the folder it goes in next."
                        color: Theme.textDim
                        font.pixelSize: Theme.textCaption
                        wrapMode: Text.Wrap
                        textFormat: Text.PlainText
                    }
                    PushButton {
                        look: PushButton.Look.Primary
                        text: "Make"
                        enabled: typedName.text.trim().length > 0
                        onClicked: making.make()
                    }

                    function make() {
                        const typed = typedName.text.trim()
                        if (typed.length === 0) return
                        making.close()
                        Commands.run("train.newdataset", typed)
                    }
                }
            }
        }
        // The steps: the one shown lit, those not built yet not offered.
        Row {
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.verticalCenter: parent.verticalCenter
            spacing: Theme.space4
            // Not over the title in a narrow window.
            visible: x > title.x + title.width + Theme.space16

            Repeater {
                model: ["Images", "Captions", "Train", "Pick the best"]

                Rectangle {
                    id: step
                    required property int index
                    required property string modelData
                    readonly property bool on: index === page.dataset.step
                    readonly property bool offered: page.dataset.open
                                                    && (index !== 1 || page.dataset.count > 0)
                                                    && (index !== 3 || page.pick.offered)

                    width: stepRow.implicitWidth + 2 * Theme.space10
                    height: Theme.controlSmall
                    radius: height / 2
                    color: on ? Theme.navOn : stepMouse.hovered && offered ? Theme.hover : "transparent"
                    opacity: on || offered ? 1 : Theme.offOpacity
                    Accessible.role: Accessible.Button
                    Accessible.name: modelData

                    HoverHandler {
                        id: stepMouse
                        enabled: step.offered && !step.on
                        cursorShape: Qt.PointingHandCursor
                    }
                    TapHandler {
                        enabled: step.offered && !step.on
                        onTapped: {
                            if (step.index === 0) Commands.run("train.images")
                            else if (step.index === 1) Commands.run("train.captions")
                            else if (step.index === 2) Commands.run("train.train")
                            else Commands.run("train.pick")
                        }
                    }

                    Row {
                        id: stepRow
                        anchors.centerIn: parent
                        spacing: Theme.space6

                        Rectangle {
                            anchors.verticalCenter: parent.verticalCenter
                            width: Theme.stepNumber
                            height: width
                            radius: width / 2
                            color: step.on ? Theme.accent : "transparent"
                            border.width: step.on ? 0 : Theme.hairline
                            border.color: Theme.line

                            Text {
                                anchors.centerIn: parent
                                text: step.index + 1
                                color: step.on ? Theme.textBright : Theme.textDim
                                font.pixelSize: Theme.textCaption
                                font.weight: Theme.weightStrong
                            }
                        }
                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            text: step.modelData
                            color: step.on ? Theme.text : Theme.textDim
                            font.pixelSize: Theme.textBody
                            font.weight: step.on ? Theme.weightStrong : Theme.weightRegular
                        }
                    }
                }
            }
        }
        PushButton {
            visible: page.dataset.step === DatasetImages.Images
            anchors.right: parent.right
            anchors.rightMargin: Theme.space24
            anchors.verticalCenter: parent.verticalCenter
            look: PushButton.Look.Primary
            path: Icons.right
            text: "Next: Captions"
            command: "train.captions"
            controlName: ""
        }
        PushButton {
            visible: page.dataset.step === DatasetImages.Captions
            anchors.right: parent.right
            anchors.rightMargin: Theme.space24
            anchors.verticalCenter: parent.verticalCenter
            look: PushButton.Look.Primary
            path: Icons.right
            text: "Next: Train"
            command: "train.train"
            controlName: ""
        }
        PushButton {
            visible: page.dataset.step === DatasetImages.Train
            anchors.right: parent.right
            anchors.rightMargin: Theme.space24
            anchors.verticalCenter: parent.verticalCenter
            look: PushButton.Look.Primary
            path: Icons.right
            text: "Next: Pick the best"
            command: "train.pick"
            controlName: ""
        }
        Rectangle {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            height: Theme.hairline
            color: Theme.lineSoft
        }
    }

    // ── Images ──────────────────────────────────────────────────────────────
    Item {
        id: imagesStep
        visible: page.dataset.step === DatasetImages.Images
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: header.bottom
        anchors.bottom: parent.bottom

        // No dataset open.
        Column {
            anchors.centerIn: grid
            visible: !page.dataset.open
            spacing: Theme.space16

            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                text: "A dataset is a folder of images, each with its caption"
                color: Theme.textDim
                font.pixelSize: Theme.textLead
            }
            Row {
                anchors.horizontalCenter: parent.horizontalCenter
                spacing: Theme.space8

                PushButton {
                    look: PushButton.Look.Primary
                    text: "Open a folder…"
                    command: "train.openfolder"
                    controlName: ""
                }
                PushButton {
                    text: "New dataset…"
                    onClicked: making.open()
                }
            }
        }
        Item {
            id: counts
            visible: page.dataset.open
            anchors.left: parent.left
            anchors.leftMargin: Theme.space24
            anchors.right: parent.right
            anchors.rightMargin: Theme.space24
            anchors.top: parent.top
            anchors.topMargin: Theme.space16
            height: add.height

            Text {
                anchors.left: parent.left
                anchors.right: hint.left
                anchors.rightMargin: Theme.space12
                anchors.verticalCenter: parent.verticalCenter
                text: page.dataset.countsText
                color: page.dataset.countsWarn ? Theme.warn : Theme.text
                font.pixelSize: Theme.textBody
                elide: Text.ElideRight
            }
            Text {
                id: hint
                visible: page.dataset.count > 0
                anchors.right: add.left
                anchors.rightMargin: Theme.space12
                anchors.verticalCenter: parent.verticalCenter
                text: "Untick an image to leave it out · drop files to add them"
                color: Theme.textDim
                font.pixelSize: Theme.textLabel
            }
            PushButton {
                id: add
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                path: Icons.plus
                text: "Add images…"
                command: "train.add"
            }
        }
        Text {
            anchors.centerIn: grid
            visible: page.dataset.open && page.dataset.count === 0
            text: "No image yet: add some, or drop them here"
            color: Theme.textDim
            font.pixelSize: Theme.textLead
        }
        GridView {
            id: grid

            readonly property int gap: Theme.space10
            readonly property int columns: Math.max(1, Math.floor(width / (Theme.libraryTile + gap)))

            visible: page.dataset.open
            anchors.left: parent.left
            anchors.leftMargin: Theme.space24
            anchors.right: parent.right
            // Each tile has its gap at its right and under it, the last ones too.
            anchors.rightMargin: Theme.space24 - gap
            anchors.top: counts.bottom
            anchors.topMargin: Theme.space16
            anchors.bottom: parent.bottom
            cellWidth: Math.floor(width / columns)
            cellHeight: cellWidth + Theme.textLabel + 2 * Theme.space6
            bottomMargin: Theme.space16
            boundsBehavior: Flickable.StopAtBounds
            clip: true
            reuseItems: true
            model: page.dataset

            delegate: Item {
                id: cell

                required property string name
                required property string thumb
                required property string caption
                required property int mark

                width: grid.cellWidth
                height: grid.cellHeight

                DatasetTile {
                    width: parent.width - grid.gap
                    name: cell.name
                    thumb: cell.thumb
                    caption: cell.caption
                    mark: cell.mark
                    onTickClicked: Commands.run("train.leaveout", cell.name)
                    onClicked: Commands.run("train.caption", cell.name)
                }
            }
            T.ScrollBar.vertical: scrollMark
        }
        ScrollMark {
            id: scrollMark
            visible: grid.visible && size < 1
            anchors.right: parent.right
            anchors.top: grid.top
            anchors.bottom: parent.bottom
        }
        // Files from outside, copied into the open dataset.
        DropArea {
            anchors.fill: parent
            enabled: page.dataset.open
            onEntered: (drag) => { drag.accepted = drag.hasUrls }
            onDropped: (drop) => {
                if (!drop.hasUrls) return
                drop.accept()
                Commands.run("train.addfiles", page.dataset.pathsOf(drop.urls))
            }
        }
    }

    // ── Captions ────────────────────────────────────────────────────────────
    CaptionsStep {
        visible: page.dataset.step === DatasetImages.Captions
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: header.bottom
        anchors.bottom: parent.bottom
        captions: page.captions
        trigger: page.training.trigger
    }

    // ── Train ───────────────────────────────────────────────────────────────
    TrainStep {
        visible: page.dataset.step === DatasetImages.Train
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: header.bottom
        anchors.bottom: parent.bottom
        training: page.training
        pick: page.pick
    }

    // ── Pick the best ───────────────────────────────────────────────────────
    PickStep {
        visible: page.dataset.step === DatasetImages.Pick
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: header.bottom
        anchors.bottom: parent.bottom
        pick: page.pick
    }

    // The system's choosers, when DatasetImages says one is open: a folder
    // (a dataset's, where a new one goes, the one the Library's selection goes
    // into), or the images to add.
    FolderDialog {
        id: folderChooser
        title: page.dataset.choosing === "where" ? "Choose where the new dataset goes"
               : page.dataset.choosing === "library" ? "Choose the dataset to add the images to"
               : "Choose the folder of a dataset"
        currentFolder: page.dataset.chooserStart
        onAccepted: page.dataset.chosenFolder(selectedFolder)
        onRejected: page.dataset.chosenFolder("")
    }
    FileDialog {
        id: filesChooser
        title: "Add images to " + page.dataset.name
        fileMode: FileDialog.OpenFiles
        nameFilters: ["Images and captions (*.png *.jpg *.jpeg *.webp *.txt)"]
        currentFolder: page.dataset.chooserStart
        onAccepted: page.dataset.chosenFiles(selectedFiles)
        onRejected: page.dataset.chosenFiles([])
    }
    Connections {
        target: page.dataset
        function onChoosingChanged() {
            if (page.dataset.choosing === "files") filesChooser.open()
            else if (page.dataset.choosing.length > 0) folderChooser.open()
        }
    }
}
