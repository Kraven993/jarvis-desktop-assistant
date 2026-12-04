import QtQuick
import QtQuick.Effects
import "."

/*
  The listen control, as a sensor node.

  Two earlier attempts were both wrong in the same direction. A filled 62px circle was
  plainly an app button; the bracketed [ SPEAK ] plate that replaced it was smaller but
  still a *plate* -- a labelled box you press. This version has no enclosure at all: a
  thin broken targeting ring, a small glyph inside it, a hairline running up towards
  the reactor, and the word underneath rather than inside.

  Reading it as a sensor rather than a button is the whole objective. The ring is
  interrupted in the same language as the reactor's arcs, so it belongs to the same
  machine, and the hit target stays comfortably larger than the drawing.
*/
Item {
    id: mic

    property bool busy: false
    property bool listening: false
    property bool speaking: false
    signal activated()
    /// Pressed while busy: the label says ESC, so it cancels (or, while speaking, cuts in).
    signal cancelRequested()

    implicitWidth: 76
    implicitHeight: 62

    readonly property bool lit: area.containsMouse && !busy
    // Lit while listening: it is the part of the machine doing the work, and dimming
    // it out would leave the bloom below nothing to pick up.
    readonly property color tint: listening ? Theme.glowHot
                                            : (busy ? Theme.glowFaint
                                                    : (lit ? Theme.glowHot : Theme.glowMid))

    // The instrumentation tether: a hairline up towards the reactor, with two short
    // graduation marks flanking it. This is what makes the node part of the machine.
    Item {
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.bottom: sensor.top
        anchors.bottomMargin: 3
        width: 22
        height: 15

        Rectangle {
            anchors.horizontalCenter: parent.horizontalCenter
            width: Theme.hairline
            height: parent.height
            color: mic.tint
            opacity: mic.listening ? 0.9 : (mic.busy ? 0.22 : (mic.lit ? 0.75 : 0.38))
            Behavior on opacity { NumberAnimation { duration: Theme.fast } }
        }

        Repeater {
            model: 2
            delegate: Rectangle {
                required property int index
                anchors.bottom: parent.bottom
                x: index === 0 ? parent.width / 2 - 6 : parent.width / 2 + 5
                width: Theme.hairline
                height: 4
                color: mic.tint
                opacity: mic.listening ? 0.6 : (mic.busy ? 0.15 : 0.32)
            }
        }
    }

    // ------------------------------------------------------------ the sensor
    Item {
        id: sensor
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.top: parent.top
        anchors.topMargin: 16
        width: 34
        height: 34

        // A broken targeting ring, in the same visual language as the reactor's arcs.
        ArcRing {
            anchors.fill: parent
            radius: 16
            thickness: 1
            colour: mic.tint
            segments: [[-66, 112], [40, 76], [148, 58]]
            period: mic.listening ? 5200 : 0
            opacity: mic.busy && !mic.listening ? 0.3 : (mic.lit ? 0.95 : 0.6)
            Behavior on opacity { NumberAnimation { duration: Theme.fast } }
        }

        // Four index marks at the cardinals, just outside the ring.
        Repeater {
            model: 4
            delegate: Rectangle {
                required property int index
                readonly property real a: index * Math.PI / 2

                width: Theme.hairline
                height: 3
                color: mic.tint
                opacity: mic.busy && !mic.listening ? 0.2 : 0.45

                x: sensor.width / 2 + 20 * Math.cos(a) - width / 2
                y: sensor.height / 2 + 20 * Math.sin(a) - height / 2
                transformOrigin: Item.Center
                rotation: index * 90 + 90
            }
        }

        // The glyph: a capsule and a base rule. Drawn from primitives, so there is no
        // icon font to be missing and it stays crisp at any scaling.
        Item {
            anchors.centerIn: parent
            width: 8
            height: 13

            Rectangle {
                anchors.horizontalCenter: parent.horizontalCenter
                width: 4; height: 7.5; radius: 2
                color: mic.tint
                Behavior on color { ColorAnimation { duration: Theme.fast } }
            }
            Rectangle {
                anchors.horizontalCenter: parent.horizontalCenter
                y: 8.5
                width: Theme.hairline; height: 2.5
                color: mic.tint
            }
            Rectangle {
                anchors.horizontalCenter: parent.horizontalCenter
                y: 11.5
                width: 8; height: Theme.hairline
                color: mic.tint
            }
        }
    }

    // Bloom only while listening, scoped to the sensor alone.
    MultiEffect {
        anchors.fill: sensor
        source: sensor
        blurEnabled: true
        blur: 1.0
        blurMax: 22
        brightness: 0.14
        opacity: mic.listening ? 0.8 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.medium } }
    }

    Text {
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.top: sensor.bottom
        anchors.topMargin: 7
        text: mic.speaking ? "INTERRUPT" : (mic.busy ? "ESC" : "SPEAK")
        color: mic.tint
        font.family: Theme.font
        font.pixelSize: Theme.sizeMicro
        font.letterSpacing: Theme.trackHead
        opacity: mic.busy && !mic.listening ? 0.5 : 0.85
        Behavior on color { ColorAnimation { duration: Theme.fast } }
    }

    MouseArea {
        id: area
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onClicked: {
            if (mic.speaking || !mic.busy) mic.activated()  // speaking: cut in and listen
            else mic.cancelRequested()
        }
    }
}
