APP_STYLE = """
/* Простое монохромное оформление */
QMainWindow, QWidget {
    background-color: #FFFFFF;
    color: #111111;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10pt;
}

QFrame#Card {
    background-color: #FFFFFF;
    border: 1px solid #D0D0D0;
    border-radius: 0px;
}

QLabel#Title {
    color: #111111;
    font-size: 18pt;
    font-weight: 600;
}

QLabel#SectionTitle {
    color: #111111;
    font-size: 11pt;
    font-weight: 600;
}

QLabel#Muted, QLabel#MetricCaption {
    color: #555555;
}

QLabel#MetricValue {
    color: #111111;
    font-size: 17pt;
    font-weight: 600;
}

QPushButton {
    background-color: #F7F7F7;
    color: #111111;
    border: 1px solid #999999;
    border-radius: 2px;
    padding: 5px 10px;
    min-height: 20px;
}
QPushButton:hover {
    background-color: #EEEEEE;
    border-color: #777777;
}
QPushButton:pressed {
    background-color: #E2E2E2;
}
QPushButton:disabled {
    color: #999999;
    background-color: #FAFAFA;
    border-color: #D0D0D0;
}

QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #FFFFFF;
    color: #111111;
    border: 1px solid #AAAAAA;
    border-radius: 2px;
    padding: 5px 7px;
    selection-background-color: #D9D9D9;
    selection-color: #111111;
}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus,
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #555555;
}

QTableWidget, QTableView {
    background-color: #FFFFFF;
    alternate-background-color: #F7F7F7;
    color: #111111;
    gridline-color: #D8D8D8;
    border: 1px solid #CCCCCC;
    border-radius: 0px;
    selection-background-color: #E2E2E2;
    selection-color: #111111;
}
QHeaderView::section {
    background-color: #EEEEEE;
    color: #111111;
    border: none;
    border-bottom: 1px solid #CCCCCC;
    padding: 6px;
    font-weight: 600;
}

QTabWidget::pane {
    background-color: #FFFFFF;
    border: 1px solid #CCCCCC;
    border-radius: 0px;
    top: -1px;
}
QTabBar::tab {
    background-color: #EEEEEE;
    color: #222222;
    padding: 7px 13px;
    margin-right: 2px;
    border: 1px solid #CCCCCC;
    border-bottom: none;
    border-radius: 0px;
}
QTabBar::tab:selected {
    background-color: #FFFFFF;
    color: #111111;
    font-weight: 600;
}

QProgressBar {
    border: 1px solid #AAAAAA;
    border-radius: 0px;
    text-align: center;
    background-color: #F5F5F5;
    min-height: 14px;
}
QProgressBar::chunk {
    background-color: #888888;
    border-radius: 0px;
}
QStatusBar {
    background-color: #FFFFFF;
    color: #444444;
    border-top: 1px solid #CCCCCC;
}
QToolTip {
    background-color: #FFFFFF;
    color: #111111;
    border: 1px solid #888888;
}
"""
