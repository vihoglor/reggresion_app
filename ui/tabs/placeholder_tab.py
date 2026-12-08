from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QFrame


class PlannedTab(QWidget):
    def __init__(self, title: str, description: str, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)
        card = QFrame()
        card.setObjectName("Card")
        inner = QVBoxLayout(card)
        inner.setContentsMargins(24, 22, 24, 22)
        heading = QLabel(title)
        heading.setObjectName("SectionTitle")
        message = QLabel(description)
        message.setWordWrap(True)
        message.setObjectName("Muted")
        message.setAlignment(Qt.AlignmentFlag.AlignTop)
        inner.addWidget(heading)
        inner.addWidget(message)
        inner.addStretch(1)
        layout.addWidget(card)
        layout.addStretch(1)
