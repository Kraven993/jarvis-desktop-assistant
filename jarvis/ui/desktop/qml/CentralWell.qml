import QtQuick
import QtQuick.Shapes
import "."

/*
  The central well: a hole into the machine.

  Earlier versions put a luminous nucleus here, which had the lighting model exactly
  backwards. In the reference the middle is the *darkest* part of the reactor -- a void
  ringed by a bright hairline, with all the light coming from the aperture band that
  surrounds it. Light is annular, not central.

  Getting this right matters beyond the middle few pixels: a bright centre flattens the
  whole object, because it competes with the apertures and destroys the impression that
  the plates are being lit from a ring. Making the centre dark is what lets the
  emission read as emission.

  Structure is deliberately thin -- a void, a rim, one recessed bevel, and the wordmark.
*/
Item {
    id: well

    property color rim: Theme.glow
    property color hot: Theme.glowCore
    property real energy: 0
    property bool showMark: true
    /// Set while the system is reporting a fault; brightens the rim alone.
    property bool fault: false

    readonly property real cx: width / 2
    readonly property real cy: height / 2
    readonly property real rr: Math.min(width, height) / 2

    Shape {
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer

        // The void. Not merely dark -- actually darker than the interface background,
        // so it reads as depth rather than as an unpainted area.
        ShapePath {
            strokeWidth: 0
            fillGradient: RadialGradient {
                centerX: well.cx; centerY: well.cy
                centerRadius: well.rr
                focalX: well.cx; focalY: well.cy
                GradientStop { position: 0.00; color: "#01050A" }
                GradientStop { position: 0.72; color: "#020911" }
                // A faint lift right at the wall, where light from the apertures grazes
                // the inside of the bore.
                GradientStop { position: 1.00; color: "#07202B" }
            }
            PathAngleArc {
                centerX: well.cx; centerY: well.cy
                radiusX: well.rr; radiusY: well.rr
                startAngle: 0; sweepAngle: 360; moveToStart: true
            }
        }
    }

    // The rim: one bright hairline. This is the brightest continuous line in the
    // reactor and the only place a complete circle is allowed, because a machined bore
    // genuinely is one.
    Rectangle {
        anchors.centerIn: parent
        width: well.rr * 2
        height: width
        radius: width / 2
        color: "transparent"
        border.width: Math.max(1, well.rr * 0.022)
        border.color: well.rim
        opacity: well.fault ? 0.96 : (0.72 + 0.22 * well.energy)
        Behavior on opacity { NumberAnimation { duration: 600 } }
    }

    // A second, dimmer ring just inside it: the bevel between the rim and the bore.
    Rectangle {
        anchors.centerIn: parent
        width: well.rr * 1.80
        height: width
        radius: width / 2
        color: "transparent"
        border.width: 1
        border.color: well.rim
        opacity: 0.24
    }

    // The same designed mark, engraved into the bore. Kept well below the apertures
    // in brightness: this is a maker's mark on the inside of a machine, not a label.
    // The same mark, engraved into the bore. Well below the apertures in brightness,
    // and with the accent off: at this size it would be a stray cyan pixel competing
    // with the emitters rather than a detail.
    Wordmark {
        anchors.centerIn: parent
        visible: well.showMark
        capHeight: Math.max(5, well.rr * 0.098)
        opacity: 0.72
    }
}
