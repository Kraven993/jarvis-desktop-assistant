import QtQuick
import "."

/// Minimise and close. Thin glyphs drawn from rectangles, lit only on hover.
Item {
    id: button

    property string kind: "close"    // minimise | close
    signal clicked()

    implicitWidth: 30
    implicitHeight: 26

    readonly property color tint: area.containsMouse
        ? (kind === "close" ? Theme.fault : Theme.textBright)
        : Theme.textDim

    Rectangle {
        anchors.centerIn: parent
        width: 11; height: Theme.hairline
        color: button.tint
        visible: button.kind === "minimise"
        Behavior on color { ColorAnimation { duration: Theme.fast } }
    }

    Item {
        anchors.centerIn: parent
        width: 11; height: 11
        visible: button.kind === "close"
        Rectangle {
            anchors.centerIn: parent
            width: 13; height: Theme.hairline
            color: button.tint
            rotation: 45
            Behavior on color { ColorAnimation { duration: Theme.fast } }
        }
        Rectangle {
            anchors.centerIn: parent
            width: 13; height: Theme.hairline
            color: button.tint
            rotation: -45
            Behavior on color { ColorAnimation { duration: Theme.fast } }
        }
    }

    MouseArea {
        id: area
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onClicked: button.clicked()
    }
}
