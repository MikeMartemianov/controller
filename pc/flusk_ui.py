from PyQt6.QtCore import Qt, QRect, QPropertyAnimation, QEasingCurve, QSize, QParallelAnimationGroup
from PyQt6.QtGui import QPainter, QPen, QBrush, QColor, QLinearGradient, QFont, QPalette
from PyQt6.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QVBoxLayout, QLabel, 
    QPushButton, QComboBox, QTextEdit, QSizePolicy, QSlider, 
    QWidget, QStackedWidget, QGridLayout, 
    QLineEdit, QFormLayout, QListWidget, QListWidgetItem,
    QRadioButton, QCheckBox, QToolTip, QProgressBar, QScrollArea
)
from PyQt6.QtWidgets import QMainWindow
from PyQt6.QtGui import QKeySequence, QShortcut

# Neumorphic style constants
NEUMO_BACKGROUND = "#e0e5ec"
NEUMO_SURFACE = "#e0e5ec"
NEUMO_LIGHT = "#ffffff"
NEUMO_DARK = "#b8bec7"
NEUMO_ACCENT = "#4f46e5"
NEUMO_TEXT_PRIMARY = "#1e293b"
NEUMO_TEXT_SECONDARY = "#64748b"
NEUMO_BORDER = "#c8ccd4"
NEUMO_SHADOW_LIGHT = "5px 5px 10px #ffffff, -5px -5px 10px #b8bec7"
NEUMO_SHADOW_DARK = "5px 5px 10px #b8bec7, -5px -5px 10px #ffffff"
NEUMO_INSET_SHADOW = "inset 3px 3px 6px #b8bec7, inset -3px -3px 6px #ffffff"
NEUMO_BUTTON_ACTIVE = "inset 3px 3px 6px #b8bec7, inset -3px -3px 6px #ffffff"

# Color palette
NEUMO_COLORS = {
    "BLACK": "#000000",
    "RED": "#ef4444",
    "BLUE": "#3b82f6", 
    "GREEN": "#10b981",
    "YELLOW": "#fcd34d",
    "ORANGE": "#f97316",
    "PURPLE": "#a855f7",
    "CYAN": "#06b6d4",
    "GRAY": "#94a3b8",
    "WHITE": "#ffffff",
    "PRIMARY": "#4f46e5",
    "SUCCESS": "#10b981",
    "WARNING": "#fcd34d",
    "ERROR": "#ef4444",
}

# Neumorphic UI component styles
class NeumorphicStyles:
    @staticmethod
    def apply_neumorphic(widget, bg_color=NEUMO_BACKGROUND, is_button=False, is_active=False):
        if is_button:
            if is_active:
                widget.setStyleSheet(f"""
                    QPushButton {{
                        background: {NEUMO_BACKGROUND};
                        border: 2px solid {NEUMO_BORDER};
                        border-radius: 12px;
                        padding: 8px 16px;
                        color: {NEUMO_TEXT_PRIMARY};
                        font-weight: bold;
                        font-size: 13px;
                        box-shadow: {NEUMO_BUTTON_ACTIVE};
                    }}
                    QPushButton:hover {{
                        background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
                            stop:0 {NEUMO_LIGHT}, stop:1 {NEUMO_DARK});
                        box-shadow: {NEUMO_SHADOW_DARK};
                    }}
                    QPushButton:pressed {{
                        background: {NEUMO_BACKGROUND};
                        box-shadow: {NEUMO_BUTTON_ACTIVE};
                    }}
                    QPushButton:disabled {{
                        background: {NEUMO_SURFACE};
                        color: {NEUMO_TEXT_SECONDARY};
                        box-shadow: {NEUMO_INSET_SHADOW};
                    }}
                """)
            else:
                widget.setStyleSheet(f"""
                    QPushButton {{
                        background: {NEUMO_BACKGROUND};
                        border: 2px solid {NEUMO_BORDER};
                        border-radius: 12px;
                        padding: 8px 16px;
                        color: {NEUMO_TEXT_PRIMARY};
                        font-weight: bold;
                        font-size: 13px;
                        box-shadow: {NEUMO_SHADOW_LIGHT};
                    }}
                    QPushButton:hover {{
                        background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
                            stop:0 {NEUMO_LIGHT}, stop:1 {NEUMO_DARK});
                        box-shadow: {NEUMO_SHADOW_DARK};
                    }}
                    QPushButton:pressed {{
                        box-shadow: {NEUMO_BUTTON_ACTIVE};
                    }}
                """)
        elif isinstance(widget, QFrame):
            widget.setStyleSheet(f"""
                QFrame {{
                    background: {NEUMO_SURFACE};
                    border-radius: 22px;
                    border: 2px solid {NEUMO_BORDER};
                    box-shadow: {NEUMO_SHADOW_LIGHT};
                }}
            """)
        elif isinstance(widget, QLabel) and widget.objectName() == "status_label":
            widget.setStyleSheet(f"""
                QLabel {{
                    background: {NEUMO_SURFACE};
                    border: 2px solid {NEUMO_BORDER};
                    border-radius: 14px;
                    font-size: 13px;
                    color: {NEUMO_TEXT_PRIMARY};
                    padding: 10px;
                    box-shadow: {NEUMO_INSET_SHADOW};
                }}
            """)
        elif isinstance(widget, QLabel) and widget.objectName() == "color_title":
            widget.setStyleSheet("""
                QLabel {
                    font-weight: bold;
                    color: #334155;
                    font-size: 12px;
                    border: none;
                    background: transparent;
                }
            """)
        elif isinstance(widget, QTextEdit):
            widget.setStyleSheet(f"""
                QTextEdit {{
                    background: {NEUMO_SURFACE};
                    color: {NEUMO_TEXT_PRIMARY};
                    font-family: 'Segoe UI';
                    border: 2px solid {NEUMO_BORDER};
                    border-radius: 10px;
                    padding: 6px;
                    font-size: 11px;
                    box-shadow: {NEUMO_INSET_SHADOW};
                }}
            """)
        elif isinstance(widget, QSlider):
            widget.setStyleSheet(f"""
                QSlider::groove:horizontal {{
                    border: 1px solid {NEUMO_BORDER};
                    height: 8px;
                    background: {NEUMO_BACKGROUND};
                    border-radius: 4px;
                    box-shadow: {NEUMO_INSET_SHADOW};
                }}
                QSlider::handle:horizontal {{
                    background: qlineargradient(x1:0,y1:0,x2:1,y2:1,
                        stop:0 {NEUMO_LIGHT}, stop:1 {NEUMO_DARK});
                    border: 2px solid {NEUMO_ACCENT};
                    width: 18px;
                    margin-top: -5px;
                    margin-bottom: -5px;
                    border-radius: 9px;
                    box-shadow: {NEUMO_SHADOW_DARK};
                }}
                QSlider::sub-page:horizontal {{
                    background: {NEUMO_SUCCESS};
                    border-radius: 4px;
                    box-shadow: {NEUMO_SHADOW_DARK};
                }}
            """)
        elif isinstance(widget, QComboBox):
            widget.setStyleSheet(f"""
                QComboBox {{
                    background: {NEUMO_SURFACE};
                    border: 2px solid {NEUMO_BORDER};
                    border-radius: 10px;
                    padding: 6px 10px;
                    color: {NEUMO_TEXT_PRIMARY};
                    font-size: 13px;
                    box-shadow: {NEUMO_INSET_SHADOW};
                }}
                QComboBox:hover {{
                    border-color: {NEUMO_ACCENT};
                }}
                QComboBox::drop-down {{
                    border: none;
                    width: 24px;
                }}
            """)
        elif isinstance(widget, QListWidget):
            widget.setStyleSheet(f"""
                QListWidget {{
                    background: {NEUMO_SURFACE};
                    border: 2px solid {NEUMO_BORDER};
                    border-radius: 12px;
                    box-shadow: {NEUMO_INSET_SHADOW};
                }}
                QListWidget::item {{
                    padding: 8px;
                    margin: 2px;
                    border-radius: 8px;
                }}
                QListWidget::item:selected {{
                    background: {NEUMO_ACCENT};
                    color: white;
                    border-radius: 8px;
                }}
                QListWidget::item:hover:!selected {{
                    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
                        stop:0 {NEUMO_LIGHT}, stop:1 {NEUMO_DARK});
                }}
            """)
        else:
            widget.setStyleSheet(f"""
                QWidget {{
                    background: {NEUMO_SURFACE};
                    color: {NEUMO_TEXT_PRIMARY};
                    font-family: 'Segoe UI';
                }}
            """)

# Neumorphic button with neumorphic styling
class NeumorphicButton(QPushButton):
    def __init__(self, text, primary=False, success=False, warning=False, danger=False, parent=None):
        super().__init__(text, parent)
        self.primary = primary
        self.success = success
        self.warning = warning
        self.danger = danger
        self._active = False
        
        self.setFixedHeight(44)
        self.setStyleSheet(self._getStyle())
        
        self.pressed.connect(self._on_pressed)
        self.released.connect(self._on_released)
    
    def _getStyle(self):
        if self.danger:
            bg_color = "#fee2e2" if not self._active else NEUMO_BUTTON_ACTIVE
            border_color = "#ef4444"
            text_color = "#991b1b"
        elif self.warning:
            bg_color = "#fef3c7" if not self._active else NEUMO_BUTTON_ACTIVE
            border_color = "#fcd34d"
            text_color = "#92400e"
        elif self.success:
            bg_color = "#dcfce7" if not self._active else NEUMO_BUTTON_ACTIVE
            border_color = "#22c55e"
            text_color = "#166534"
        elif self.primary:
            bg_color = "#dbeafe" if not self._active else NEUMO_BUTTON_ACTIVE
            border_color = "#3b82f6"
            text_color = "#1e40af"
        else:
            bg_color = NEUMO_BACKGROUND if not self._active else NEUMO_BUTTON_ACTIVE
            border_color = NEUMO_BORDER
            text_color = NEUMO_TEXT_PRIMARY
            
        shadow = NEUMO_SHADOW_DARK if self._active else NEUMO_SHADOW_LIGHT
        
        return f"""
            QPushButton {{
                background: {bg_color};
                border: 2px solid {border_color};
                border-radius: 12px;
                padding: 10px 20px;
                color: {text_color};
                font-weight: bold;
                font-size: 14px;
                box-shadow: {shadow};
            }}
            QPushButton:hover {{
                background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
                    stop:0 {NEUMO_LIGHT}, stop:1 {NEUMO_DARK});
            }}
            QPushButton:pressed {{
                box-shadow: {NEUMO_BUTTON_ACTIVE};
            }}
        """
    
    def _on_pressed(self):
        self._active = True
        self.setStyleSheet(self._getStyle())
    
    def _on_released(self):
        self._active = False
        self.setStyleSheet(self._getStyle())

# Neumorphic color swatch
class ColorSwatch(QWidget):
    def __init__(self, hex_color, clickable=True, click_handler=None, parent=None):
        super().__init__(parent)
        self.hex_color = hex_color
        self.clickable = clickable
        self.click_handler = click_handler
        
        self.setFixedSize(52, 52)
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # Neumorphic shadow effect
        painter.setBrush(QColor(255, 255, 255))
        painter.setPen(QColor(200, 205, 212))
        painter.drawRoundedRect(2, 2, 48, 48, 14, 14)
        
        if self.clickable:
            painter.setBrush(QColor(self.hex_color))
            painter.setPen(QColor(200, 205, 212))
        else:
            painter.setBrush(QColor(self.hex_color))
            painter.setPen(QColor(200, 205, 212))
        
        painter.drawRoundedRect(3, 3, 46, 46, 13, 13)
        
        if self.clickable:
            # Add hover effect
            painter.setPen(QColor(239, 68, 68, 100))
            painter.setWidth(2)
            painter.drawRoundedRect(1, 1, 50, 50, 15, 15)
        
    def mousePressEvent(self, event):
        if self.clickable and self.click_handler:
            self.click_handler()
            
    def enterEvent(self, event):
        self.update()

# Neumorphic card (container)
class NeumorphicCard(QFrame):
    def __init__(self, title="", parent=None):
        super().__init__(parent)
        self.setObjectName("neumorphic_card")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(f"""
            QFrame {{
                background: {NEUMO_SURFACE};
                border-radius: 22px;
                border: 2px solid {NEUMO_BORDER};
                box-shadow: {NEUMO_SHADOW_LIGHT};
            }}
        """)

# Neumorphic panel (content container)
class NeumorphicPanel(QWidget):
    def __init__(self, title="", parent=None):
        super().__init__(parent)
        self.setObjectName("neumorphic_panel")

# Neumorphic input field
class NeumorphicLineEdit(QLineEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            QLineEdit {{
                background: {NEUMO_SURFACE};
                border: 2px solid {NEUMO_BORDER};
                border-radius: 10px;
                padding: 8px 12px;
                color: {NEUMO_TEXT_PRIMARY};
                font-size: 13px;
                selection-background-color: {NEUMO_ACCENT};
                box-shadow: {NEUMO_INSET_SHADOW};
            }}
            QLineEdit:focus {{
                border-color: {NEUMO_ACCENT};
                box-shadow: {NEUMO_SHADOW_DARK};
            }}
        """)

# Neumorphic progress bar
class NeumorphicProgressBar(QProgressBar):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            QProgressBar {{
                background: {NEUMO_SURFACE};
                border: 2px solid {NEUMO_BORDER};
                border-radius: 10px;
                text-align: center;
                height: 20px;
                box-shadow: {NEUMO_INSET_SHADOW};
            }}
            QProgressBar::chunk {{
                background: qlineargradient(x1:0,y1:0,x2:1,y2:1,
                    stop:0 {NEUMO_SUCCESS}, stop:1 {NEUMO_SUCCESS});
                border-radius: 8px;
                margin: 1px;
                box-shadow: {NEUMO_SHADOW_DARK};
            }}
        """)

# Main Neumorphic Lumentrace Application
class FluskWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setObjectName("flusk_window")
        self.setWindowTitle("LUMENTRACE — Optical Pen Controller for Krita")
        self.resize(1180, 780)
        self.setMinimumSize(680, 520)
        
        # Apply neumorphic stylesheet to entire app
        self._apply_neumorphic_theme()
        
        self._init_ui()
    
    def _apply_neumorphic_theme(self):
        self.setStyleSheet(f"""
            QMainWindow {{
                background: {NEUMO_BACKGROUND};
                color: {NEUMO_TEXT_PRIMARY};
                font-family: 'Segoe UI';
            }}
            QWidget {{
                background: {NEUMO_BACKGROUND};
                color: {NEUMO_TEXT_PRIMARY};
                font-family: 'Segoe UI';
            }}
            QScrollArea {{
                background: transparent;
                border: none;
            }}
            QScrollArea > QWidget > QWidget {{
                background: {NEUMO_BACKGROUND};
            }}
        """)
    
    def _init_ui(self):
        # Central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)
        
        # Left panel - Video and Controls
        left_panel = self._create_left_panel()
        main_layout.addWidget(left_panel, 2)
        
        # Right panel - Logs and Settings
        right_panel = self._create_right_panel()
        main_layout.addWidget(right_panel, 1)
        
    def _create_left_panel(self):
        panel = NeumorphicCard()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(20, 20, 20, 20)
        panel_layout.setSpacing(16)
        
        # Header
        header = QLabel("<b style='font-size:24px;color:#1e293b'>LUMENTRACE</b>  <span style='color:#64748b'>Optical Pen Controller for Krita</span>")
        header.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        panel_layout.addWidget(header)
        
        # Video area (simulated camera preview)
        video_section = self._create_video_section()
        panel_layout.addWidget(video_section, 1)  # Expand
        
        # Status display
        status_section = self._create_status_section()
        panel_layout.addWidget(status_section)
        
        # Controls section
        controls_section = self._create_controls_section()
        panel_layout.addWidget(controls_section)
        
        return panel
    
    def _create_video_section(self):
        section = QWidget()
        section_layout = QVBoxLayout(section)
        section_layout.setContentsMargins(0, 0, 0, 0)
        section_layout.setSpacing(12)
        
        # Video placeholder
        video_frame = QLabel("Камера / лист A4")
        video_frame.setAlignment(Qt.AlignmentFlag.AlignCenter)
        video_frame.setMinimumSize(320, 220)
        video_frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        video_frame.setStyleSheet(f"""
            QLabel {{
                background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
                    stop:0 {NEUMO_LIGHT}, stop:1 {NEUMO_DARK});
                color: {NEUMO_TEXT_SECONDARY};
                border-radius: 16px;
                border: 2px solid {NEUMO_BORDER};
                font-size: 14px;
                box-shadow: {NEUMO_INSET_SHADOW};
            }}
        """)
        section_layout.addWidget(video_frame, 1)
        
        # Mask preview placeholder
        mask_frame = QLabel("Предпросмотр A4")
        mask_frame.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mask_frame.setMinimumSize(320, 80)
        mask_frame.setStyleSheet(f"""
            QLabel {{
                background: {NEUMO_SURFACE};
                color: {NEUMO_TEXT_SECONDARY};
                border-radius: 12px;
                border: 2px solid {NEUMO_BORDER};
                font-size: 12px;
                box-shadow: {NEUMO_INSET_SHADOW};
            }}
        """)
        section_layout.addWidget(mask_frame)
        
        return section
    
    def _create_status_section(self):
        section = NeumorphicCard()
        section_layout = QVBoxLayout(section)
        section_layout.setContentsMargins(16, 12, 16, 12)
        section_layout.setSpacing(12)
        
        # Status label with neumorphic styling
        self.status_label = QLabel("Подключите камеру и положите лист A4 на стол.")
        self.status_label.setWordWrap(True)
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setObjectName("status_label")
        section_layout.addWidget(self.status_label)
        
        # Color palette
        colors_header = QLabel("🎨 Обнаруженные цвета")
        colors_header.setStyleSheet("""
            QLabel {
                font-weight: bold;
                color: #334155;
                font-size: 12px;
                border: none;
                background: transparent;
            }
        """)
        section_layout.addWidget(colors_header)
        
        # Color list container
        self.color_list_container = QWidget()
        self.color_layout = QHBoxLayout(self.color_list_container)
        self.color_layout.setSpacing(8)
        self.color_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.color_list_container.setStyleSheet("background: transparent; border: none;")
        section_layout.addWidget(self.color_list_container)
        
        # No colors message
        self.no_colors_label = QLabel("Цвета появятся после рисования на бумаге")
        self.no_colors_label.setStyleSheet("""
            QLabel {
                color: #94a3b8;
                font-size: 11px;
                border: none;
                background: transparent;
            }
        """)
        self.no_colors_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        section_layout.addWidget(self.no_colors_label)
        
        return section
    
    def _create_controls_section(self):
        section = QWidget()
        section_layout = QVBoxLayout(section)
        section_layout.setContentsMargins(0, 0, 0, 0)
        section_layout.setSpacing(12)
        
        # Start/Stop control
        self.start_btn = NeumorphicButton("Запустить", primary=True)
        self.start_btn.clicked.connect(self._on_start_click)
        section_layout.addWidget(self.start_btn)
        
        # Controls grid
        controls_grid = QGridLayout()
        controls_grid.setSpacing(10)
        
        # Camera selection
        camera_label = QLabel("Камера:")
        camera_label.setStyleSheet("color: #475569; font-size: 12px;")
        controls_grid.addWidget(camera_label, 0, 0)
        
        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(130)
        NeumorphicStyles.apply_neumorphic(self.camera_combo)
        controls_grid.addWidget(self.camera_combo, 0, 1)
        
        # Speed control
        speed_label = QLabel("Скорость:")
        speed_label.setStyleSheet("color: #475569; font-size: 12px;")
        controls_grid.addWidget(speed_label, 1, 0)
        
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(2, 30)
        self.speed_slider.setValue(8)
        self.speed_slider.setFixedWidth(120)
        NeumorphicStyles.apply_neumorphic(self.speed_slider)
        controls_grid.addWidget(self.speed_slider, 1, 1)
        
        self.speed_label = QLabel("0.4 мс")
        self.speed_label.setStyleSheet("color: #3b82f6; font-weight: bold; font-size: 12px;")
        controls_grid.addWidget(self.speed_label, 1, 2)
        
        # Mouse button control
        btn_label = QLabel("Кнопка:")
        btn_label.setStyleSheet("color: #475569; font-size: 12px;")
        controls_grid.addWidget(btn_label, 2, 0)
        
        self.mouse_btn_combo = QComboBox()
        self.mouse_btn_combo.addItems(["Левая", "Правая", "Средняя"])
        self.mouse_btn_combo.setFixedWidth(90)
        NeumorphicStyles.apply_neumorphic(self.mouse_btn_combo)
        controls_grid.addWidget(self.mouse_btn_combo, 2, 1)
        
        section_layout.addLayout(controls_grid)
        
        # Bottom buttons
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(8)
        
        self.calibrate_btn = NeumorphicButton("Калибровать A4", success=True)
        self.calibrate_btn.clicked.connect(self._on_calibrate_click)
        bottom_row.addWidget(self.calibrate_btn)
        
        self.area_btn = NeumorphicButton("Выбрать область рисования", primary=True)
        self.area_btn.clicked.connect(self._on_area_click)
        bottom_row.addWidget(self.area_btn)
        
        self.pause_btn = NeumorphicButton("Пауза", warning=True)
        self.pause_btn.clicked.connect(self._on_pause_click)
        bottom_row.addWidget(self.pause_btn)
        
        section_layout.addLayout(bottom_row)
        
        return section
    
    def _create_right_panel(self):
        panel = NeumorphicCard()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(16, 20, 16, 20)
        panel_layout.setSpacing(16)
        
        # Logs section
        logs_header = QLabel("Лог работы системы")
        logs_header.setStyleSheet("""
            QLabel {
                font-weight: bold;
                color: #334155;
                font-size: 12px;
                border: none;
                background: transparent;
            }
        """)
        panel_layout.addWidget(logs_header)
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(120)
        NeumorphicStyles.apply_neumorphic(self.log_text)
        panel_layout.addWidget(self.log_text)
        
        # Settings section
        settings_header = QLabel("Настройки")
        settings_header.setStyleSheet("""
            QLabel {
                font-weight: bold;
                color: #334155;
                font-size: 12px;
                margin-top: 12px;
                border: none;
                background: transparent;
            }
        """)
        panel_layout.addWidget(settings_header)
        
        # Settings form
        settings_form = QFormLayout()
        settings_form.setVerticalSpacing(12)
        settings_form.setHorizontalSpacing(16)
        
        speed_row = QHBoxLayout()
        speed_row.setSpacing(6)
        
        speed_in = QLineEdit()
        speed_in.setPlaceholderText("400")
        speed_in.setFixedWidth(80)
        NeumorphicStyles.apply_neumorphic(speed_in)
        speed_row.addWidget(speed_in)
        
        speed_unit = QLabel("мс")
        speed_unit.setStyleSheet("color: #64748b;")
        speed_row.addWidget(speed_unit)
        
        settings_form.addRow("Скорость:", speed_row)
        
        # Theme toggle
        theme_row = QHBoxLayout()
        theme_row.setSpacing(12)
        
        theme_label = QLabel("Тема:")
        theme_label.setStyleSheet("color: #475569;")
        theme_row.addWidget(theme_label)
        
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["Светлая", "Тёмная", "Неоморфизм"])
        NeumorphicStyles.apply_neumorphic(self.theme_combo)
        theme_row.addWidget(self.theme_combo)
        
        settings_form.addRow("", theme_row)
        
        panel_layout.addLayout(settings_form)
        
        # Action buttons
        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        
        self.reset_btn = NeumorphicButton("Сброс", danger=True)
        self.reset_btn.clicked.connect(self._on_reset_click)
        action_row.addWidget(self.reset_btn)
        
        self.demo_btn = NeumorphicButton("Демо", primary=True)
        self.demo_btn.clicked.connect(self._on_demo_click)
        action_row.addWidget(self.demo_btn)
        
        panel_layout.addLayout(action_row)
        
        return panel
    
    # Event handlers (placeholder implementations)
    def _on_start_click(self):
        self.log_text.append(f"{time.strftime('[%H:%M:%S]')} Нажата кнопка Запустить")
        self.start_btn.setText("Запущено")
    
    def _on_calibrate_click(self):
        self.log_text.append(f"{time.strftime('[%H:%M:%S]')} Калибровка A4")
    
    def _on_area_click(self):
        self.log_text.append(f"{time.strftime('[%H:%M:%S]')} Выбор области рисования")
    
    def _on_pause_click(self):
        self.log_text.append(f"{time.strftime('[%H:%M:%S]')} Пауза переключена")
    
    def _on_reset_click(self):
        self.log_text.append(f"{time.strftime('[%H:%M:%S]')} Сброс системы")
    
    def _on_demo_click(self):
        self.log_text.append(f"{time.strftime('[%H:%M:%S]')} Демо-режим активирован")

# Main application entry point
from lumentrace_app import state, lock, save_config, get_available_cameras, tracker_worker, drawing_thread_worker

app = QApplication([])
app.setApplicationName("FLUSK LUMENTRACE")

# Set application palette for neumorphic theme
palette = app.palette()
palette.setColor(app.palette().WindowText, QColor(NEUMO_TEXT_PRIMARY))
palette.setColor(app.palette().Button, QColor(NEUMO_BACKGROUND))
palette.setColor(app.palette().ButtonText, QColor(NEUMO_TEXT_PRIMARY))
app.setPalette(palette)

window = FluskWindow()
window.show()

# Note: In a real application, you would need to set up the camera tracking
# and drawing threads that are present in the original lumentrace_app.py

try:
    sys.exit(app.exec())
except KeyboardInterrupt:
    sys.exit(0)