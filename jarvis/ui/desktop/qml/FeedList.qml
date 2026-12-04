import QtQuick
import "."

/*
  A list of label + qualifier rows, used for both the activity feed and the module
  readout. Rows arrive by fading in; nothing slides or bounces.
*/
Column {
    id: list

    property var source: null
    property bool showDots: false
    property int limit: 6

    spacing: 9

    Repeater {
        model: list.source

        delegate: Item {
            id: row
            required property string primary
            required property string secondary
            required property bool ok
            required property int index

            visible: index < list.limit
            width: list.width
            height: visible ? Math.max(dot.height, text.implicitHeight + stamp.implicitHeight + 1) : 0

            opacity: 0
            NumberAnimation on opacity { to: 1; duration: Theme.medium; running: true }

            StatusDot {
                id: dot
                anchors.left: parent.left
                anchors.top: parent.top
                anchors.topMargin: 4
                ok: row.ok
                breathing: list.showDots
                visible: list.showDots
                opacity: list.showDots ? 1 : 0
            }

            Column {
                anchors.left: parent.left
                anchors.leftMargin: list.showDots ? 15 : 0
                anchors.right: parent.right
                spacing: 1

                Text {
                    id: text
                    width: parent.width
                    text: row.primary
                    color: row.ok ? Theme.text : Theme.fault
                    font.family: Theme.font
                    font.pixelSize: Theme.sizeBody
                    font.weight: Font.Light
                    elide: Text.ElideRight
                }
                Text {
                    id: stamp
                    text: row.secondary
                    color: Theme.textFaint
                    font.family: Theme.mono
                    font.pixelSize: Theme.sizeMicro
                    visible: row.secondary.length > 0
                }
            }
        }
    }
}
