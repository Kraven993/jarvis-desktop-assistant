import QtQuick
import QtQuick.Shapes
import "."

/*
  The physical housing: a thick machined ring with actual surface area.

  This is the change every earlier pass was missing. The reactor used to be 1-4px
  strokes on black, which left nothing for light to fall on -- no material, no place
  for a specular edge, and no way to separate structure from energy except by making
  one brighter than the other. Filled surface is what fixes that.

  Each band is an annulus drawn with odd-even fill: an outer circle and an inner circle
  in a single path, which the fill rule turns into a ring. Every band carries a radial
  gradient, so no surface is flat, and the gradients run brighter *towards the aperture
  channel* -- the object is lit by its own emission, so its plates are brightest where
  they face the light.

  The channel is the darkest thing in the interface. A recess only reads as recessed if
  it is darker than the plate around it, and the apertures need something dark to be
  set into.
*/
Item {
    id: housing

    /// Band boundaries, as fractions of this item's radius, outermost first.
    property real shellOuter: 0.84
    property real shellInner: 0.70
    property real channelInner: 0.44
    property real innerBandInner: 0.30

    property color plate: "#0B2029"
    property color plateLit: "#164252"
    property color recess: "#03090D"
    property real energy: 0

    readonly property real cx: width / 2
    readonly property real cy: height / 2
    readonly property real rr: Math.min(width, height) / 2

    // Rendered once into a texture and composited from then on. Every colour and
    // radius in here is static, so there is nothing to redraw per frame -- and the
    // CurveRenderer's per-fragment work on three full-size gradient annuli was a
    // significant share of the idle CPU before this line existed.
    Shape {
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        asynchronous: false
        layer.enabled: true
        layer.smooth: true

        // --- outer shell: the widest plate. Brightest along its inner edge, where it
        // faces the apertures, falling into darkness at its outer rim.
        ShapePath {
            fillRule: ShapePath.OddEvenFill
            strokeWidth: 0
            fillGradient: RadialGradient {
                centerX: housing.cx
                centerY: housing.cy
                centerRadius: housing.rr * housing.shellOuter
                focalX: housing.cx
                focalY: housing.cy
                GradientStop {
                    position: housing.shellInner / housing.shellOuter
                    color: housing.plateLit
                }
                GradientStop { position: 0.90; color: housing.plate }
                GradientStop { position: 1.00; color: "#050F15" }
            }
            PathAngleArc {
                centerX: housing.cx; centerY: housing.cy
                radiusX: housing.rr * housing.shellOuter
                radiusY: housing.rr * housing.shellOuter
                startAngle: 0; sweepAngle: 360; moveToStart: true
            }
            PathAngleArc {
                centerX: housing.cx; centerY: housing.cy
                radiusX: housing.rr * housing.shellInner
                radiusY: housing.rr * housing.shellInner
                startAngle: 0; sweepAngle: 360; moveToStart: true
            }
        }

        // --- the recessed channel the apertures sit in. Darkest surface present.
        ShapePath {
            fillRule: ShapePath.OddEvenFill
            strokeWidth: 0
            fillGradient: RadialGradient {
                centerX: housing.cx
                centerY: housing.cy
                centerRadius: housing.rr * housing.shellInner
                focalX: housing.cx
                focalY: housing.cy
                GradientStop {
                    position: housing.channelInner / housing.shellInner
                    color: "#071820"
                }
                GradientStop { position: 0.74; color: housing.recess }
                GradientStop { position: 1.00; color: "#0A2029" }
            }
            PathAngleArc {
                centerX: housing.cx; centerY: housing.cy
                radiusX: housing.rr * housing.shellInner
                radiusY: housing.rr * housing.shellInner
                startAngle: 0; sweepAngle: 360; moveToStart: true
            }
            PathAngleArc {
                centerX: housing.cx; centerY: housing.cy
                radiusX: housing.rr * housing.channelInner
                radiusY: housing.rr * housing.channelInner
                startAngle: 0; sweepAngle: 360; moveToStart: true
            }
        }

        // --- inner band: the plate between the channel and the well. Lit on its outer
        // edge, for the same reason the shell is lit on its inner one.
        ShapePath {
            fillRule: ShapePath.OddEvenFill
            strokeWidth: 0
            fillGradient: RadialGradient {
                centerX: housing.cx
                centerY: housing.cy
                centerRadius: housing.rr * housing.channelInner
                focalX: housing.cx
                focalY: housing.cy
                GradientStop {
                    position: housing.innerBandInner / housing.channelInner
                    color: "#07202A"
                }
                GradientStop { position: 0.90; color: housing.plateLit }
                GradientStop { position: 1.00; color: "#1D5567" }
            }
            PathAngleArc {
                centerX: housing.cx; centerY: housing.cy
                radiusX: housing.rr * housing.channelInner
                radiusY: housing.rr * housing.channelInner
                startAngle: 0; sweepAngle: 360; moveToStart: true
            }
            PathAngleArc {
                centerX: housing.cx; centerY: housing.cy
                radiusX: housing.rr * housing.innerBandInner
                radiusY: housing.rr * housing.innerBandInner
                startAngle: 0; sweepAngle: 360; moveToStart: true
            }
        }
    }

    // --- machining ---------------------------------------------------------
    // Turned grooves across the plate faces, and a few radial tool marks. These sit at
    // 3-6% contrast: at a glance the surface simply looks less plastic, and only on
    // close inspection do the grooves resolve. Anything stronger becomes a pattern and
    // competes with the apertures, which is the one thing the housing must not do.
    //
    // Cached with the plates, since none of it changes either.
    Item {
        anchors.fill: parent
        layer.enabled: true
        layer.smooth: true

        Repeater {
            model: [0.822, 0.804, 0.787, 0.771, 0.755, 0.735, 0.719, 0.706,
                    0.412, 0.386, 0.352, 0.331, 0.312]
            delegate: Rectangle {
                required property var modelData
                required property int index

                anchors.centerIn: parent
                width: housing.rr * 2 * modelData
                height: width
                radius: width / 2
                color: "transparent"
                border.width: 1
                border.color: index % 3 === 0 ? "#1B4C60" : "#123847"
                opacity: index % 3 === 0 ? 0.16 : 0.10
            }
        }

        // Etched scratches on three sectors of the outer plate. Present on some
        // bearings and absent on others, because a real face is not finished evenly.
        Repeater {
            model: [
                { r: 0.796, a: -63, n: 9 },
                { r: 0.781, a: 122, n: 6 },
                { r: 0.748, a: 208, n: 11 }
            ]
            delegate: Item {
                required property var modelData
                anchors.fill: parent

                Repeater {
                    model: modelData.n
                    delegate: Rectangle {
                        required property int index
                        readonly property real bearing: modelData.a + index * 2.4
                        readonly property real ang: bearing * Math.PI / 180

                        width: 1
                        height: housing.rr * 0.022
                        color: "#22596E"
                        opacity: index % 3 === 0 ? 0.11 : 0.06
                        x: housing.cx + housing.rr * modelData.r * Math.cos(ang) - width / 2
                        y: housing.cy + housing.rr * modelData.r * Math.sin(ang) - height / 2
                        transformOrigin: Item.Center
                        rotation: bearing + 90
                    }
                }
            }
        }

        // Radial tool marks: short strokes across the outer plate at a few bearings.
        Repeater {
            model: [17, 26, 88, 96, 149, 203, 214, 271, 302, 318, 341]
            delegate: Rectangle {
                required property var modelData
                required property int index
                readonly property real a: modelData * Math.PI / 180

                width: 1
                height: housing.rr * (0.085 + (index % 3) * 0.030)
                color: "#1B4C60"
                opacity: index % 4 === 0 ? 0.16 : 0.10
                x: housing.cx + housing.rr * 0.772 * Math.cos(a) - width / 2
                y: housing.cy + housing.rr * 0.772 * Math.sin(a) - height / 2
                transformOrigin: Item.Center
                rotation: modelData + 90
            }
        }
    }
}
