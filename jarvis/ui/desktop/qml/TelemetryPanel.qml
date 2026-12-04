import QtQuick
import "."

/*
  CPU / memory / disk as a peripheral readout, not a dashboard card.

  One line, small type, hairline gauges. It sits in a corner and is meant to be read
  only when looked at directly -- the previous version gave three labelled rows and a
  titled frame to information that nobody asks JARVIS for.

  Every figure is measured by psutil on a two-second timer. Nothing here is synthesised
  to fill space: an instrument showing invented numbers is worse than an empty corner,
  because you can no longer trust the readings that are real.
*/
Row {
    id: telemetry

    property var source: null
    spacing: 16

    Repeater {
        model: [
            { label: "CPU",  key: "cpu"  },
            { label: "MEM",  key: "ram"  },
            { label: "DSK",  key: "disk" }
        ]

        delegate: Row {
            required property var modelData
            spacing: 6

            readonly property real value: {
                if (!telemetry.source) return 0
                var v = telemetry.source[modelData.key]
                return v === undefined ? 0 : v
            }

            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: modelData.label
                color: Theme.textDim
                font.family: Theme.font
                font.pixelSize: Theme.sizeMicro
                font.letterSpacing: Theme.trackHead
            }

            // A 30px hairline gauge. Thin enough to read as a scale rather than a
            // progress bar, which is a component from a different kind of application.
            Item {
                anchors.verticalCenter: parent.verticalCenter
                width: 30
                height: 2

                Rectangle {
                    anchors.fill: parent
                    color: Theme.rule
                }
                Rectangle {
                    height: parent.height
                    width: parent.width * Math.max(0, Math.min(1, value))
                    color: value > 0.9 ? Theme.fault : Theme.glow
                    Behavior on width { NumberAnimation { duration: Theme.slow } }
                    Behavior on color { ColorAnimation { duration: Theme.medium } }
                }
            }

            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: Math.round(value * 100)
                color: Theme.text
                font.family: Theme.mono
                font.pixelSize: Theme.sizeMicro
            }
        }
    }
}
