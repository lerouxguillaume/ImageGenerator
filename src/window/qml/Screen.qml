import QtQuick

// A screen of the frame that is not built yet: its title, at the place every
// screen has it. What it will hold comes with its step (roadmap_ui.md).
Item {
    property alias title: heading.text

    Text {
        id: heading
        x: Theme.space24
        y: Theme.space24
        color: Theme.text
        font.pixelSize: Theme.textHeading
        font.weight: Theme.weightStrong
        Accessible.role: Accessible.Heading
        Accessible.name: text
    }
}
