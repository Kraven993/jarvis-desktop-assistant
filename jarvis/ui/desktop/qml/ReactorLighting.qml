import QtQuick
import QtQuick.Shapes
import "."

/*
  Environmental light: the spill the reactor throws onto the darkness around it.

  A single filled circle with a radial gradient -- no blur pass, no offscreen texture,
  so it costs one draw call rather than a per-frame effect.

  The gradient peaks a little way *outside* the well rather than at the centre, because
  the light source is the ring of apertures and not the middle. An object lit from an
  annulus brightens the space just beyond the annulus and leaves its own core dark, and
  reproducing that is what makes the reactor sit *in* its environment instead of being
  pasted on top of it.
*/
Shape {
    id: lighting

    property color tint: Theme.glow
    property real strength: 1.0
    /// Where the spill peaks, as a fraction of this item's radius.
    property real peak: 0.52

    preferredRendererType: Shape.CurveRenderer

    readonly property real cx: width / 2
    readonly property real cy: height / 2
    readonly property real rr: Math.min(width, height) / 2

    ShapePath {
        strokeWidth: 0
        fillGradient: RadialGradient {
            centerX: lighting.cx
            centerY: lighting.cy
            centerRadius: lighting.rr
            focalX: lighting.cx
            focalY: lighting.cy

            // Dark at the very centre: the well is a hole, not a lamp.
            GradientStop {
                position: 0.00
                color: Qt.rgba(lighting.tint.r, lighting.tint.g, lighting.tint.b, 0.030 * lighting.strength)
            }
            GradientStop {
                position: lighting.peak * 0.55
                color: Qt.rgba(lighting.tint.r, lighting.tint.g, lighting.tint.b, 0.058 * lighting.strength)
            }
            GradientStop {
                position: lighting.peak
                color: Qt.rgba(lighting.tint.r, lighting.tint.g, lighting.tint.b, 0.080 * lighting.strength)
            }
            GradientStop {
                position: 0.74
                color: Qt.rgba(lighting.tint.r, lighting.tint.g, lighting.tint.b, 0.026 * lighting.strength)
            }
            GradientStop {
                position: 1.00
                color: Qt.rgba(lighting.tint.r, lighting.tint.g, lighting.tint.b, 0.0)
            }
        }

        PathAngleArc {
            centerX: lighting.cx
            centerY: lighting.cy
            radiusX: lighting.rr
            radiusY: lighting.rr
            startAngle: 0
            sweepAngle: 360
            moveToStart: true
        }
    }
}
