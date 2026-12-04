import QtQuick
import "."

/*
  Ten emitting apertures set into the housing channel, with structural walls between
  them.

  This ring is the reactor's visual signature and its only real light source. It does
  not rotate. A manufactured faceplate does not spin, and continuous rotation of
  concentric arcs is precisely what made every earlier version read as a loading
  spinner -- so the arrangement is fixed and the motion budget is spent on intensity.

  The dividers are what turn ten separate windows into one assembly. Without them the
  apertures read as independent tiles floating on a plate; with a darker wall bridging
  each gap, the channel reads as a single machined component that happens to be
  perforated ten times.

  Variation is deliberately small -- a few percent in width and intensity from a fixed
  per-index pattern. Real machined parts vary slightly; broken ones vary a lot.

  There is no blur pass here any more. The glow used to be a MultiEffect over a layered
  copy of the whole ring, re-blurred every frame; each aperture now carries its own
  static radial spill instead, which is both cheaper and more correct -- the light
  lands on the housing next to each window rather than pooling around the ring as a
  whole.
*/
Item {
    id: ring

    /// Radial centre of the aperture band, as a fraction of this item's radius.
    property real bandCentre: 0.495
    property real apertureWidth: 0.262
    property real apertureLength: 0.170
    property color core: Theme.glowCore
    property color edge: Theme.glow
    property real energy: 0
    property bool active: false

    readonly property int count: 10
    readonly property real cx: width / 2
    readonly property real cy: height / 2
    readonly property real rr: Math.min(width, height) / 2

    // --- structural dividers, drawn first so the apertures sit over their ends.
    Repeater {
        model: ring.count

        delegate: Rectangle {
            required property int index

            // Offset half a step from the apertures, so each wall bridges one gap.
            readonly property real bearing: (index + 0.5) * 360 / ring.count - 90
            readonly property real radians: bearing * Math.PI / 180

            width: ring.rr * 0.046
            height: ring.rr * ring.apertureLength * 1.34
            antialiasing: true

            // Darker than the plate, with a shaded inner end: a wall seen from slightly
            // outside reads as a wall, whereas a flat dark bar reads as a gap.
            gradient: Gradient {
                GradientStop { position: 0.0; color: "#0C2833" }
                GradientStop { position: 0.55; color: "#081D26" }
                GradientStop { position: 1.0; color: "#06161D" }
            }

            x: ring.cx + ring.rr * ring.bandCentre * Math.cos(radians) - width / 2
            y: ring.cy + ring.rr * ring.bandCentre * Math.sin(radians) - height / 2
            transformOrigin: Item.Center
            rotation: bearing + 90

            // A single lit edge on one side only -- the side facing the aperture that
            // happens to be closer to the reactor's light direction.
            Rectangle {
                width: 1
                height: parent.height * 0.78
                y: parent.height * 0.11
                x: parent.width - 1
                color: Theme.glowDim
                opacity: 0.22
            }
        }
    }

    // --- secondary tier: recessed pilot slots on the inner plate.
    Repeater {
        model: ring.count

        delegate: Item {
            required property int index

            readonly property real bearing: (index + 0.5) * 360 / ring.count - 90
            readonly property real radians: bearing * Math.PI / 180

            width: ring.rr * 0.030
            height: ring.rr * 0.052
            x: ring.cx + ring.rr * 0.322 * Math.cos(radians) - width / 2
            y: ring.cy + ring.rr * 0.322 * Math.sin(radians) - height / 2
            transformOrigin: Item.Center
            rotation: bearing + 90
            // A fifth of the primary emission, and two of the ten are dark: a real
            // assembly does not light every pilot.
            opacity: (index % 5 === 2 ? 0.06 : 0.20) * (ring.active ? 1.0 : 0.82)
            Behavior on opacity { NumberAnimation { duration: 500 } }

            Rectangle {
                anchors.fill: parent
                color: "#04121A"
            }
            Rectangle {
                anchors.fill: parent
                anchors.margins: 1
                gradient: Gradient {
                    GradientStop { position: 0.0; color: "#8FDCF6" }
                    GradientStop { position: 1.0; color: "#2189B6" }
                }
            }
        }
    }

    // --- the emitters.
    Repeater {
        model: ring.count

        delegate: Aperture {
            required property int index

            readonly property real bearing: index * 360 / ring.count - 90
            readonly property real radians: bearing * Math.PI / 180

            // Fixed, uneven variation. Width within ±4%, intensity within ±7%.
            readonly property real widthBias: 0.96 + ((index * 37) % 9) / 100
            readonly property real lightBias: 0.93 + ((index * 53) % 15) / 100
            readonly property real spillBias: 0.92 + ((index * 61) % 17) / 100

            width: ring.rr * ring.apertureWidth * widthBias
            height: ring.rr * ring.apertureLength * (0.97 + ((index * 29) % 7) / 100)
            emission: ring.edge
            hot: ring.core
            spill: spillBias

            // Breathing, not pulsing: the emitters settle and lift a few percent over
            // several seconds. At idle this is the only change anywhere in the reactor,
            // and because it moves opacity rather than gradient stops it costs nothing
            // to re-render.
            intensity: lightBias * (ring.active ? 1.0 : 0.90) * breath
            property real breath: 1.0
            SequentialAnimation on breath {
                running: true
                loops: Animation.Infinite
                PauseAnimation { duration: (index * 431) % 2300 }
                NumberAnimation {
                    to: 0.91
                    duration: ring.active ? 1500 : 4200
                    easing.type: Easing.InOutSine
                }
                NumberAnimation {
                    to: 1.00
                    duration: ring.active ? 1500 : 4200
                    easing.type: Easing.InOutSine
                }
            }

            // Rotating by the bearing plus 90 degrees maps the item's local "up" onto
            // the radial direction, so the wide edge faces outward.
            x: ring.cx + ring.rr * ring.bandCentre * Math.cos(radians) - width / 2
            y: ring.cy + ring.rr * ring.bandCentre * Math.sin(radians) - height / 2
            transformOrigin: Item.Center
            rotation: bearing + 90
        }
    }
}
