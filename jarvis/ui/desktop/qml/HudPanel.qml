import QtQuick
import "."

/*
  A framed region of the HUD. This is the answer to "not another rounded card".

  A card says *here is a container*. Corner brackets say *this region is under
  observation* -- they imply a frame without drawing one, which is why every targeting
  overlay ever designed uses them. Four eight-pixel L-shapes and a title do more than a
  border and a fill ever could, and they leave the black behind them completely intact.

  Panels are not permanent furniture. `active` fades one in when it has something to
  say and out again when it does not, so the interface is mostly empty most of the
  time and information *materialises* around the core instead of sitting there.
*/
Item {
    id: panel

    property string title: ""
    property bool active: true
    /// Draws a faint fill. Off by default -- black is the design.
    property bool filled: false
    property color accent: Theme.glowFaint
    default property alias content: body.data

    implicitWidth: 220
    implicitHeight: column.implicitHeight + 26

    opacity: active ? 1 : 0
    visible: opacity > 0.01
    // Panels rise very slightly as they arrive. Barely perceptible on its own, but it
    // is what makes them feel projected rather than switched on.
    y: baseY + (active ? 0 : 6)
    property real baseY: 0

    Behavior on opacity { NumberAnimation { duration: Theme.medium; easing.type: Easing.OutCubic } }
    Behavior on y { NumberAnimation { duration: Theme.medium; easing.type: Easing.OutCubic } }

    // Interiors stay transparent. A filled surface is what makes something a card;
    // information here should read as floating inside the HUD, with the brackets
    // implying a frame that is never actually drawn.
    Rectangle {
        anchors.fill: parent
        color: Theme.panel
        opacity: panel.filled ? 0.35 : 0
    }

    // Corner brackets.
    Repeater {
        model: 4
        delegate: Item {
            required property int index

            readonly property bool atRight: index === 1 || index === 2
            readonly property bool atBottom: index >= 2

            width: Theme.bracket
            height: Theme.bracket
            x: atRight ? panel.width - width : 0
            y: atBottom ? panel.height - height : 0

            Rectangle {
                width: parent.width
                height: Theme.hairline
                color: panel.accent
                y: parent.atBottom ? parent.height - height : 0
            }
            Rectangle {
                width: Theme.hairline
                height: parent.height
                color: panel.accent
                x: parent.atRight ? parent.width - width : 0
            }
        }
    }

    Column {
        id: column
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: 13
        spacing: 9

        Item {
            width: parent.width
            height: panel.title.length > 0 ? label.height : 0
            visible: panel.title.length > 0

            Text {
                id: label
                text: panel.title
                color: Theme.textFaint
                font.family: Theme.font
                font.pixelSize: Theme.sizeHeading
                font.letterSpacing: Theme.trackHead
            }

            // A rule running from the title to the panel edge -- the detail that makes
            // a heading look like part of an instrument rather than a web page h3.
            Rectangle {
                anchors.left: label.right
                anchors.leftMargin: 10
                anchors.right: parent.right
                anchors.verticalCenter: label.verticalCenter
                height: Theme.hairline
                color: Theme.rule
            }
        }

        Item {
            id: body
            width: parent.width
            height: childrenRect.height
        }
    }
}
