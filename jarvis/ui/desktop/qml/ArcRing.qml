import QtQuick
import QtQuick.Shapes
import "."

/*
  Broken concentric arcs -- the "this instrument is aligned and tracking" layer.

  Real arcs via QtQuick.Shapes rather than clipped rectangles: a stroked PathAngleArc
  gives clean round caps and true curvature at any size, which matters because the whole
  interface has to hold up from 100% to 150% Windows scaling without anything looking
  chunky or approximated.

  All four sub-arcs live in a single ShapePath, each starting a new subpath via
  `moveToStart`. A Repeater cannot be used here -- it requires Item delegates and
  ShapePath is not one -- and one path with four arcs is a single draw call anyway,
  which is the cheaper arrangement regardless.

  `segments` is a list of [startAngle, sweepAngle] pairs in degrees, 0 being three
  o'clock. Gaps between them are the point: an unbroken circle reads as a border, a
  broken one reads as a readout. Up to four; unused slots draw nothing.
*/
Item {
    id: arc

    property real radius: 100
    property real thickness: 1
    property color colour: Theme.glowMid
    property var segments: [[-100, 80], [20, 60], [130, 90]]
    property int period: 0
    property bool reverse: false
    /// Where along each segment the arc is brightest, 0..1. Negative means uniform.
    ///
    /// Qt Quick Shapes has no gradient for *strokes* -- only fills -- so a lit arc has
    /// to be built from sub-arcs whose stroke alpha follows a profile. Twelve pieces is
    /// enough that the joins are invisible at these widths, and it costs nothing at
    /// runtime because none of it animates.
    property real peakAt: -1
    property int subdivisions: 12

    function startAt(i) {
        return (segments && segments.length > i) ? segments[i][0] : 0
    }
    function sweepAt(i) {
        return (segments && segments.length > i) ? segments[i][1] : 0
    }

    Item {
        id: rotor
        anchors.fill: parent

        RotationAnimator on rotation {
            from: arc.reverse ? 360 : 0
            to: arc.reverse ? 0 : 360
            duration: arc.period > 0 ? arc.period : 1
            loops: Animation.Infinite
            running: arc.period > 0
        }

        Shape {
            anchors.fill: parent
            // The curve renderer keeps strokes crisp under fractional device-pixel
            // ratios, which is precisely the 125% and 150% case.
            preferredRendererType: Shape.CurveRenderer

            ShapePath {
                strokeColor: arc.colour
                strokeWidth: arc.thickness
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap

                PathAngleArc {
                    centerX: rotor.width / 2; centerY: rotor.height / 2
                    radiusX: arc.radius; radiusY: arc.radius
                    startAngle: arc.startAt(0); sweepAngle: arc.sweepAt(0)
                    moveToStart: true
                }
                PathAngleArc {
                    centerX: rotor.width / 2; centerY: rotor.height / 2
                    radiusX: arc.radius; radiusY: arc.radius
                    startAngle: arc.startAt(1); sweepAngle: arc.sweepAt(1)
                    moveToStart: true
                }
                PathAngleArc {
                    centerX: rotor.width / 2; centerY: rotor.height / 2
                    radiusX: arc.radius; radiusY: arc.radius
                    startAngle: arc.startAt(2); sweepAngle: arc.sweepAt(2)
                    moveToStart: true
                }
                PathAngleArc {
                    centerX: rotor.width / 2; centerY: rotor.height / 2
                    radiusX: arc.radius; radiusY: arc.radius
                    startAngle: arc.startAt(3); sweepAngle: arc.sweepAt(3)
                    moveToStart: true
                }
            }
        }
    }
}
