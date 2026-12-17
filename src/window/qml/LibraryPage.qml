pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Templates as T
import ImageGenerator

// The Library: the images of the output folder, the newest first, as many in
// a row as the window has room for; and over them the one that is open
// (LibraryLarge), under which nothing takes the mouse or a key.
// Over the grid the search, which acts as it is typed, and the filters: which
// images they leave is library::Filter's. Space ticks the marked image, Escape
// lets go of the ticks; while there are some, what is done with them is in a
// bar over the bottom (SelectionBar).
// The arrows, Home and End move the mark in the grid, Enter opens its image.
// The trash takes the place of all this while it is open (LibraryTrash),
// and so do two images side by side (LibraryCompare).
Item {
    id: page

    required property LibraryImages images
    required property LibraryView view
    required property TrashImages trash
    required property CompareImages pair
    // Train's: the datasets the selection can be copied into.
    required property DatasetImages dataset
    readonly property bool atGrid: !trash.open && !pair.open
    // An image is open over it.
    readonly property bool under: view.large
    // What is above the grid keeps its place but is not seen then: the name of
    // the image is written there.
    readonly property real headOpacity: under ? 0 : 1

    function takeKeyboard() {
        if (view.large) open.takeKeyboard()
        else if (pair.open) beside.takeKeyboard()
        else if (trash.open) bin.takeKeyboard()
        else grid.forceActiveFocus()
    }
    onVisibleChanged: if (visible) takeKeyboard()

    // What had the keys went with them (the Undo of a notice, a button of the
    // bar): they are the page's again, and not nobody's. Looked at a little
    // later: the keys may be on their way to another.
    readonly property Item focused: Window.activeFocusItem
    onFocusedChanged: Qt.callLater(keepKeyboard)
    function keepKeyboard() {
        if (visible && Window.active && (focused === null || focused === Window.contentItem)) takeKeyboard()
    }

    // A click beside everything takes the keys from a text or a button: they
    // are the page's again.
    TapHandler { onTapped: page.takeKeyboard() }

    Connections {
        target: page.view

        // The page that is seen has the keys, also after an image opened by a
        // control of the other one.
        function onLargeSwitched() { if (page.visible) page.takeKeyboard() }
        function onChosen() { grid.positionViewAtIndex(page.view.row, GridView.Contain) }
    }
    Connections {
        target: page.images

        function onFilterChanged() {
            // Let go by a chip: the field says so too.
            if (search.text !== page.images.searched) search.text = page.images.searched
            if (page.view.row >= 0) grid.positionViewAtIndex(page.view.row, GridView.Contain)
            else grid.positionViewAtBeginning()
        }
        function onSearchAsked() {
            search.forceActiveFocus()
            search.selectAll()
        }
    }

    Text {
        id: heading
        opacity: page.headOpacity
        visible: page.atGrid
        x: Theme.space24
        y: Theme.space24
        text: "Library"
        color: Theme.text
        font.pixelSize: Theme.textHeading
        font.weight: Theme.weightStrong
        Accessible.role: Accessible.Heading
        Accessible.name: text
    }
    Text {
        anchors.left: heading.right
        anchors.leftMargin: Theme.space12
        anchors.right: toTrash.left
        anchors.rightMargin: Theme.space12
        anchors.baseline: heading.baseline
        opacity: page.headOpacity
        visible: page.atGrid && page.images.ready && page.images.total > 0
        text: [page.images.countText, page.images.readingText].filter(part => part.length > 0).join("  ·  ")
        color: Theme.textDim
        font.pixelSize: Theme.textBody
        elide: Text.ElideRight
    }
    // While it holds something; beside the search, which does not move for it.
    IconButton {
        id: toTrash
        opacity: page.headOpacity
        visible: page.atGrid && page.trash.count > 0
        anchors.right: search.left
        anchors.rightMargin: Theme.space8
        anchors.verticalCenter: search.verticalCenter
        path: Icons.trash
        tip: "Trash"
        tipSide: Tooltip.Side.Below
        command: "library.trash"
        enabled: !page.under && whyNot.length === 0
    }
    Field {
        id: search
        opacity: page.headOpacity
        enabled: !page.under
        visible: page.atGrid
        anchors.right: parent.right
        anchors.rightMargin: Theme.space24
        anchors.verticalCenter: heading.verticalCenter
        width: Theme.librarySearchWidth
        name: "Search prompts"
        controlName: "library.search"
        live: true
        onTextChanged: page.images.search(text)
        onDismissed: page.takeKeyboard()
        onAccepted: page.takeKeyboard()
        Keys.onDownPressed: page.takeKeyboard()
    }
    Flow {
        id: filters
        opacity: page.headOpacity
        enabled: !page.under
        visible: page.atGrid
        anchors.left: parent.left
        anchors.leftMargin: Theme.space24
        anchors.right: parent.right
        anchors.rightMargin: Theme.space24
        anchors.top: heading.bottom
        anchors.topMargin: Theme.space16
        spacing: Theme.space8

        Chip {
            text: "All"
            checked: !page.images.filtered
            command: "library.showall"
        }
        Chip {
            width: Math.min(implicitWidth, Theme.menuWidth)
            text: page.images.model.length > 0 ? page.images.model : "Any model"
            arrow: true
            checked: page.images.model.length > 0
            controlName: "library.model"
            acts: false
            onClicked: models.toggle()

            Menu {
                id: models
                choices: page.images.models
                notes: page.images.modelNotes
                current: page.images.modelRow
                onPicked: (index) => Commands.run("library.model", page.images.modelAt(index))
            }
        }
        Chip {
            width: Math.min(implicitWidth, Theme.menuWidth)
            text: page.images.lora.length > 0 ? page.images.lora : "Any LoRA"
            arrow: true
            checked: page.images.lora.length > 0
            controlName: "library.lora"
            acts: false
            onClicked: loras.toggle()

            Menu {
                id: loras
                choices: page.images.loras
                notes: page.images.loraNotes
                current: page.images.loraRow
                onPicked: (index) => Commands.run("library.lora", page.images.loraAt(index))
            }
        }
        Chip {
            text: "Favourites"
            checked: page.images.favouritesOnly
            command: "library.favourites"
        }
        Chip {
            text: "From other tools"
            checked: page.images.otherToolsOnly
            command: "library.othertools"
        }
    }
    Column {
        anchors.centerIn: grid
        enabled: !page.under
        visible: page.atGrid && page.images.ready && page.images.count === 0
        spacing: Theme.space16

        Text {
            anchors.horizontalCenter: parent.horizontalCenter
            text: page.images.total === 0 ? "The images you make are kept here"
                  : page.images.readingText.length > 0 ? "No image found yet" : "No image matches"
            color: Theme.textDim
            font.pixelSize: Theme.textLead
        }
        PushButton {
            anchors.horizontalCenter: parent.horizontalCenter
            visible: page.images.filtered && page.images.total > 0
            text: "Show all images"
            command: "library.showall"
            controlName: ""
        }
    }
    GridView {
        id: grid

        enabled: !page.under
        visible: page.atGrid
        activeFocusOnTab: true
        // The mark is the view's, known by its image and not by its row.
        keyNavigationEnabled: false
        Keys.onLeftPressed: page.view.move("left", columns)
        Keys.onRightPressed: page.view.move("right", columns)
        Keys.onUpPressed: page.view.move("up", columns)
        Keys.onDownPressed: page.view.move("down", columns)
        Keys.onPressed: (event) => {
            if (event.key === Qt.Key_Home) page.view.move("home", columns)
            else if (event.key === Qt.Key_End) page.view.move("end", columns)
            else return
            event.accepted = true
        }
        Keys.onSpacePressed: {
            if (page.view.row >= 0) Commands.run("library.select", page.view.nameAt(page.view.row))
        }
        Keys.onEscapePressed: (event) => {
            if (page.images.selected > 0) Commands.run("library.unselect")
            else event.accepted = false
        }
        Keys.onReturnPressed: openMarked()
        Keys.onEnterPressed: openMarked()

        function openMarked() {
            if (page.view.row >= 0) Commands.run("library.open", page.view.nameAt(page.view.row))
        }

        readonly property int gap: Theme.space10
        readonly property int columns: Math.max(1, Math.floor(width / (Theme.libraryTile + gap)))

        anchors.left: parent.left
        anchors.leftMargin: Theme.space24
        anchors.right: parent.right
        // Each tile has its gap at its right and under it, the last ones too.
        anchors.rightMargin: Theme.space24 - gap
        anchors.top: filters.bottom
        anchors.topMargin: Theme.space16
        anchors.bottom: parent.bottom
        cellWidth: Math.floor(width / columns)
        cellHeight: cellWidth
        // The last row can be brought above the bar.
        bottomMargin: bar.visible ? bar.height + 2 * Theme.space16 : Theme.space16
        boundsBehavior: Flickable.StopAtBounds
        clip: true
        reuseItems: true
        model: page.images

        delegate: Item {
            id: cell

            required property int index
            required property string name
            required property bool favourite
            required property bool selected
            required property string thumb

            width: grid.cellWidth
            height: grid.cellHeight

            LibraryTile {
                width: parent.width - grid.gap
                height: parent.height - grid.gap
                name: cell.name
                thumb: cell.thumb
                current: cell.index === page.view.row
                favourite: cell.favourite
                selected: cell.selected
                selecting: page.images.selected > 0
                onTickClicked: {
                    grid.forceActiveFocus()
                    Commands.run("library.select", cell.name)
                }
                onRangeAsked: {
                    grid.forceActiveFocus()
                    Commands.run("library.selectto", cell.name)
                }
                onHeartClicked: Commands.run("library.heart", cell.name)
                onClicked: Commands.run("library.open", cell.name)
            }
        }
        T.ScrollBar.vertical: mark
    }
    ScrollMark {
        id: mark
        enabled: !page.under
        // Its own rule too: there is more than what is seen.
        visible: grid.visible && size < 1
        anchors.right: parent.right
        anchors.top: grid.top
        anchors.bottom: parent.bottom
    }
    SelectionBar {
        id: bar
        enabled: !page.under
        visible: grid.visible && page.images.selected > 0
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.bottom: parent.bottom
        anchors.bottomMargin: Theme.space16
        text: page.images.selectedText
        datasets: page.dataset.recentNames
        datasetFolders: page.dataset.recentFolders
        onDatasetPicked: (row) => row < datasets.length
                                  ? Commands.run("library.todataset", page.dataset.recentFolderAt(row))
                                  : Commands.run("library.todatasetchoose")
    }
    Connections {
        target: page.trash
        function onOpenChanged() { if (page.visible) page.takeKeyboard() }
    }
    Connections {
        target: page.pair
        function onOpenChanged() { if (page.visible) page.takeKeyboard() }
    }
    LibraryCompare {
        id: beside
        anchors.fill: parent
        enabled: !page.under
        visible: page.pair.open
        pair: page.pair
    }
    LibraryTrash {
        id: bin
        anchors.fill: parent
        enabled: !page.under
        visible: page.trash.open
        trash: page.trash
    }
    LibraryLarge {
        id: open
        anchors.fill: parent
        visible: page.view.large
        view: page.view
    }
}
