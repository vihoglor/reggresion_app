APP_STYLE = """
QMainWindow, QWidget {
    background: #F5F7FA;
    color: #172033;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10pt;
}
QFrame#Card {
    background: #FFFFFF;
    border: 1px solid #E1E7EF;
    border-radius: 12px;
}
QLabel#Title {
    color: #152238;
    font-size: 21pt;
    font-weight: 700;
}
QLabel#SectionTitle {
    color: #1D2B42;
    font-size: 12pt;
    font-weight: 650;
}
QLabel#Muted {
    color: #66748A;
}
QLabel#MetricValue {
    color: #16243A;
    font-size: 19pt;
    font-weight: 700;
}
QLabel#MetricCaption {
    color: #6C7A90;
    font-size: 9pt;
}
QPushButton {
    background: #FFFFFF;
    color: #24334A;
    border: 1px solid #CDD6E2;
    border-radius: 8px;
    padding: 8px 14px;
    min-height: 20px;
}
QPushButton:hover { background: #F0F5FC; border-color: #9EB4D2; }
QPushButton:pressed { background: #E5EDF8; }
QPushButton:disabled { color: #9AA5B4; background: #F0F2F5; border-color: #E1E5EA; }
QPushButton#PrimaryButton {
    background: #2457A6;
    color: white;
    border: 1px solid #2457A6;
    font-weight: 600;
}
QPushButton#PrimaryButton:hover { background: #1D478B; }
QLineEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: #FFFFFF;
    border: 1px solid #CDD6E2;
    border-radius: 7px;
    padding: 7px 9px;
    selection-background-color: #B9D2F4;
}
QLineEdit:focus, QTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #4C83CA;
}
QTableWidget, QTableView {
    background: #FFFFFF;
    alternate-background-color: #F7F9FC;
    gridline-color: #E8EDF3;
    border: 1px solid #E1E7EF;
    border-radius: 7px;
    selection-background-color: #DCEAFE;
    selection-color: #172033;
}
QHeaderView::section {
    background: #F1F4F8;
    color: #47566C;
    border: none;
    border-bottom: 1px solid #DDE4ED;
    padding: 7px;
    font-weight: 600;
}
QTabWidget::pane {
    background: #FFFFFF;
    border: 1px solid #E1E7EF;
    border-radius: 9px;
    top: -1px;
}
QTabBar::tab {
    background: #EDF1F6;
    color: #56657A;
    padding: 10px 18px;
    margin-right: 4px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
}
QTabBar::tab:selected {
    background: #FFFFFF;
    color: #1E4F91;
    font-weight: 650;
    border: 1px solid #E1E7EF;
    border-bottom: 1px solid #FFFFFF;
}
QProgressBar {
    border: 1px solid #D8E0EA;
    border-radius: 5px;
    text-align: center;
    background: #F2F5F9;
    min-height: 14px;
}
QProgressBar::chunk { background: #3B78C8; border-radius: 4px; }
QStatusBar { background: #FFFFFF; color: #65748A; border-top: 1px solid #E1E7EF; }
"""
