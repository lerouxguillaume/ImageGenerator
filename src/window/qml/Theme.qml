pragma Singleton
import QtQuick

// The tokens every page reads: no colour or size is written in a component.
// These values are a first set, to be replaced by the prototype's at the step
// of the design system (roadmap_ui.md, step 1).
QtObject {
    readonly property color window: "#17110e"
    readonly property color bar: "#1d1512"
    readonly property color panel: "#241a15"
    readonly property color line: "#4a362b"
    readonly property color text: "#f1e6dc"
    readonly property color textDim: "#b79f8e"
    readonly property color accent: "#e0a070"
    readonly property color error: "#e07a6a"

    readonly property int iconBarWidth: 56
    readonly property int iconSize: 40
    readonly property int panelWidth: 380
    readonly property int gap: 16
    readonly property int gapSmall: 8
    readonly property int radius: 10
    readonly property int textSize: 14
    readonly property int titleSize: 16
    readonly property int pressMs: 120
    readonly property int controlHeight: 36
    readonly property int fieldHeight: 160
    readonly property int fieldHeightSmall: 80
    readonly property int cardWidth: 360
    readonly property int barHeight: 6
    readonly property int litBorder: 2
    readonly property int tagSize: 11
    readonly property int noticeWidth: 340
}
