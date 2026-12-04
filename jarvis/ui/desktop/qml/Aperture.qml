import QtQuick
import QtQuick.Shapes
import "."

/*
  One emitting aperture: a light-bearing window cut into the housing.

  Drawn in local coordinates with the wide edge at the top; the ring rotates each
  instance into place, so nothing here needs to know its own bearing.

  Six elements, back to front, and the order is the whole illusion:

    1. spill     a soft cyan pool on the housing *around* the window, so the light
                 visibly lands on the material instead of stopping at the frame
    2. socket    a very dark trapezoid larger than the light -- the cut in the plate
    3. wall      dark saturated cyan just inside the socket: the depth of the bore,
                 lit by what sits inside it
    4. emission  strong cyan, running through pale blue to one narrow near-white band
    5. striation fine vertical lines, low contrast
    6. lip       a thin hot highlight on the outer edge alone

  Colour matters as much as geometry. The previous version ran the emission from white
  down to cyan, which made the windows read as silver tiles laid on top of the plate.
  Cyan has to dominate and near-white has to be a narrow band, or the aperture stops
  looking like light and starts looking like material.

  **Every gradient colour here is static.** `intensity` drives this item's opacity and
  nothing else. Animating gradient stops re-tessellates the Shape on every frame, and
  ten of these breathing at 60fps was the single largest contributor to idle CPU.
*/
Item {
    id: aperture

    property color emission: "#3ABFEA"
    property color pale: "#96DDF8"
    property color hot: "#E8FAFF"
    property color socketColour: "#02090F"
    property color wallColour: "#0B3243"
    /// 0..1. Scales this item's opacity; never touches geometry or gradients.
    property real intensity: 1.0
    /// Per-instance spill strength. Fixed at construction, never animated.
    property real spill: 1.0

    readonly property real wInner: width * 0.66

    opacity: intensity
    Behavior on opacity { NumberAnimation { duration: 240 } }

    Shape {
        id: body
        // Deliberately larger than the item, so the spill can fall outside the window.
        anchors.centerIn: parent
        width: aperture.width * 3.2
        height: aperture.height * 3.0
        preferredRendererType: Shape.CurveRenderer
        asynchronous: false

        // Rasterised once and composited thereafter. Every gradient in here is static,
        // so the only thing that changes per frame is the parent's opacity -- and
        // compositing a cached texture at a new opacity is far cheaper than re-running
        // four gradient fills through the curve renderer, ten times, every frame.
        layer.enabled: true
        layer.smooth: true

        readonly property real ox: (width - aperture.width) / 2
        readonly property real oy: (height - aperture.height) / 2

        // --- 1. light spill onto the surrounding housing.
        ShapePath {
            strokeWidth: 0
            fillGradient: RadialGradient {
                centerX: body.width / 2
                centerY: body.height / 2
                centerRadius: aperture.width * 1.35
                focalX: body.width / 2
                focalY: body.height / 2
                GradientStop { position: 0.00; color: Qt.rgba(0.24, 0.74, 0.94, 0.36 * aperture.spill) }
                GradientStop { position: 0.28; color: Qt.rgba(0.21, 0.66, 0.88, 0.16 * aperture.spill) }
                GradientStop { position: 0.60; color: Qt.rgba(0.16, 0.52, 0.72, 0.045 * aperture.spill) }
                GradientStop { position: 1.00; color: Qt.rgba(0.14, 0.44, 0.62, 0.0) }
            }
            PathAngleArc {
                centerX: body.width / 2
                centerY: body.height / 2
                radiusX: aperture.width * 1.35
                radiusY: aperture.height * 1.30
                startAngle: 0
                sweepAngle: 360
                moveToStart: true
            }
        }

        // --- 2. socket: the cut in the plate, below the faceplate surface.
        ShapePath {
            fillColor: aperture.socketColour
            strokeWidth: 0
            startX: body.ox - aperture.width * 0.13
            startY: body.oy - aperture.height * 0.09
            PathLine { x: body.ox + aperture.width * 1.13; y: body.oy - aperture.height * 0.09 }
            PathLine {
                x: body.ox + aperture.width * 0.5 + aperture.wInner * 0.66
                y: body.oy + aperture.height * 1.09
            }
            PathLine {
                x: body.ox + aperture.width * 0.5 - aperture.wInner * 0.66
                y: body.oy + aperture.height * 1.09
            }
            PathLine { x: body.ox - aperture.width * 0.13; y: body.oy - aperture.height * 0.09 }
        }

        // --- 3. side wall: the bore's thickness, lit by the emission inside it.
        ShapePath {
            strokeWidth: 0
            fillGradient: LinearGradient {
                x1: 0; y1: body.oy
                x2: 0; y2: body.oy + aperture.height
                GradientStop { position: 0.0; color: aperture.wallColour }
                GradientStop { position: 1.0; color: "#061E29" }
            }
            startX: body.ox - aperture.width * 0.05
            startY: body.oy - aperture.height * 0.01
            PathLine { x: body.ox + aperture.width * 1.05; y: body.oy - aperture.height * 0.01 }
            PathLine {
                x: body.ox + aperture.width * 0.5 + aperture.wInner * 0.58
                y: body.oy + aperture.height * 1.02
            }
            PathLine {
                x: body.ox + aperture.width * 0.5 - aperture.wInner * 0.58
                y: body.oy + aperture.height * 1.02
            }
            PathLine { x: body.ox - aperture.width * 0.05; y: body.oy - aperture.height * 0.01 }
        }

        // --- 4. the emission. Cyan-dominant; near-white is one narrow band.
        ShapePath {
            strokeWidth: 0
            fillGradient: LinearGradient {
                x1: 0; y1: body.oy
                x2: 0; y2: body.oy + aperture.height
                GradientStop { position: 0.00; color: "#6FD2F2" }
                GradientStop { position: 0.09; color: aperture.hot }
                GradientStop { position: 0.18; color: aperture.pale }
                GradientStop { position: 0.34; color: "#4EC6EC" }
                GradientStop { position: 0.62; color: aperture.emission }
                GradientStop { position: 0.85; color: "#2492C2" }
                GradientStop { position: 1.00; color: "#16709A" }
            }
            startX: body.ox
            startY: body.oy
            PathLine { x: body.ox + aperture.width; y: body.oy }
            PathLine {
                x: body.ox + aperture.width * 0.5 + aperture.wInner * 0.5
                y: body.oy + aperture.height
            }
            PathLine {
                x: body.ox + aperture.width * 0.5 - aperture.wInner * 0.5
                y: body.oy + aperture.height
            }
            PathLine { x: body.ox; y: body.oy }
        }
    }

    // --- 5. striation. Low contrast: surface texture inside the light, not stripes.
    Item {
        anchors.fill: parent
        clip: true
        opacity: 0.11

        Repeater {
            model: 7
            delegate: Rectangle {
                required property int index
                width: 1
                height: aperture.height * 0.94
                y: aperture.height * 0.03
                x: aperture.width * (0.14 + index * 0.115)
                color: aperture.socketColour
                opacity: index % 2 === 0 ? 0.85 : 0.45
            }
        }
    }

    // --- 6. the hot lip: light catching the machined outer edge of the bore.
    Rectangle {
        width: aperture.width * 0.88
        height: 1
        x: aperture.width * 0.06
        y: 0
        color: aperture.pale
        opacity: 0.44
    }
}
