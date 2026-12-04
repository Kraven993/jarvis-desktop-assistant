import QtQuick
import "."

/*
  A permission action.

  "Allow" is not styled as the obvious thing to press -- slightly brighter so it can be
  found, never a filled button beside a grey one. An interface should not lean on you
  while you are deciding whether to let it do something irreversible.
*/
Item {
    id: button

    property string label: ""
    property bool primary: false
    signal clicked()

    implicitWidth: text.implicitWidth + 34
    implicitHeight: 30

    Rectangle {
        anchors.fill: parent
        color: area.containsMouse ? Qt.rgba(0.25, 0.78, 0.93, 0.07) : "transparent"
        border.width: Theme.hairline
        border.color: button.primary ? Theme.glowMid : Theme.rule
        Behavior on color { ColorAnimation { duration: Theme.fast } }
    }

    Text {
        id: text
        anchors.centerIn: parent
        text: button.label
        color: button.primary ? Theme.glow : Theme.text
        font.family: Theme.font
        font.pixelSize: Theme.sizeSmall
        font.letterSpacing: 1.2
    }

    MouseArea {
        id: area
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onClicked: button.clicked()
    }
}
