import QtQuick
import QtQuick.Shapes

// One icon: the strokes of a path of Icons (Icon { path: Icons.check }), in
// one colour, with round ends. The paths are drawn on a grid of
// Theme.iconGrid, and the stroke is given on that grid too, so that an icon
// shown smaller has thinner strokes, as in the prototype.
Shape {
    id: icon

    property string path
    property color color: Theme.text
    property int size: Theme.icon
    property real stroke: Theme.iconStroke
    // Its inside in the same colour: a heart that is on.
    property bool filled: false

    width: size
    height: size
    preferredRendererType: Shape.CurveRenderer

    ShapePath {
        strokeColor: icon.color
        strokeWidth: icon.stroke * icon.size / Theme.iconGrid
        fillColor: icon.filled ? icon.color : "transparent"
        capStyle: ShapePath.RoundCap
        joinStyle: ShapePath.RoundJoin
        scale: Qt.size(icon.size / Theme.iconGrid, icon.size / Theme.iconGrid)

        PathSvg { path: icon.path }
    }
}
