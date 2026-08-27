import sys
import threading
import time
import traceback

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer, QRect
from PyQt6.QtGui import QImage, QPixmap, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QComboBox,
    QTextEdit,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from lumentrace_app import (
    APP_NAME,
    APP_SUBTITLE,
    TARGET_W,
    TARGET_H,
    DEFAULT_CONFIG,
    state,
    lock,
    save_config,
    get_available_cameras,
    reset_preview_state,
    tracker_worker,
    drawing_thread_worker,
)


class SelectionOverlay(QWidget):
    """Полноэкранный оверлей для выбора области рисования на ПК."""

    def __init__(self, parent_callback, aspect_ratio=TARGET_W / TARGET_H):
        super().__init__(None)
        self.parent_callback = parent_callback
        self.aspect_ratio = aspect_ratio
        self.start_pos = None
        self.current_pos = None
        self.selection_rect = QRect()
        self.accepted = False
        self._closed = False

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setCursor(Qt.CursorShape.CrossCursor)

        screen = QApplication.primaryScreen()
        geom = screen.geometry() if screen else QRect(0, 0, 1920, 1080)
        self.setGeometry(geom)
        self.setMinimumSize(geom.size())
        self.showFullScreen()
        self.raise_()
        self.activateWindow()
        self.setFocus()

    def _compute_selection_rect(self, end_pos):
        if self.start_pos is None:
            return QRect()

        dx = end_pos.x() - self.start_pos.x()
        dy = end_pos.y() - self.start_pos.y()
        if abs(dx) < 2 or abs(dy) < 2:
            return QRect()

        if abs(dx) / max(self.aspect_ratio, 0.1) > abs(dy):
            width = abs(dx)
            height = int(width / self.aspect_ratio)
        else:
            height = abs(dy)
            width = int(height * self.aspect_ratio)

        sign_x = 1 if dx >= 0 else -1
        sign_y = 1 if dy >= 0 else -1
        raw_rect = QRect(self.start_pos.x(), self.start_pos.y(), sign_x * width, sign_y * height)
        return raw_rect.normalized().intersected(self.geometry().adjusted(24, 24, -24, -24))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.start_pos = event.pos()
            self.current_pos = self.start_pos
            self.selection_rect = QRect()
            self.update()

    def mouseMoveEvent(self, event):
        if self.start_pos is None:
            return
        self.current_pos = event.pos()
        self.selection_rect = self._compute_selection_rect(self.current_pos)
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.start_pos is None:
            return
        self.current_pos = event.pos()
        self.selection_rect = self._compute_selection_rect(self.current_pos)
        if self.selection_rect.width() < 120 or self.selection_rect.height() < 80:
            self.start_pos = None
            self.selection_rect = QRect()
            self.update()
            return
        self.accepted = True
        self.update()
        QTimer.singleShot(1200, self.accept_selection)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Return):
            self.close()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        import PyQt6.QtGui as QtGui

        painter = QtGui.QPainter(self)
        # Лёгкое затемнение — сквозь него видно рабочий стол
        painter.fillRect(self.rect(), QtGui.QColor(0, 0, 0, 120))

        # Область выделения — прозрачная (без затемнения) чтобы видно было что внутри
        if not self.selection_rect.isNull():
            # Убираем затемнение внутри выделенной области
            painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_Clear)
            painter.fillRect(self.selection_rect, Qt.GlobalColor.transparent)
            painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceOver)

            # Рамка выделения
            painter.setPen(QtGui.QPen(QtGui.QColor(14, 165, 233), 3))
            painter.setBrush(QtGui.QColor(14, 165, 233, 30))
            painter.drawRect(self.selection_rect)

        # Подсказки текстом
        painter.setPen(QtGui.QColor(255, 255, 255))
        font = painter.font()
        font.setPointSize(22)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(self.rect().adjusted(0, 50, 0, 0), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, "Выделите область рисования в Krita")

        painter.setPen(QtGui.QColor(200, 210, 220))
        font.setPointSize(15)
        painter.setFont(font)
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, "Зажмите левую кнопку мыши и растяните рамку")

        painter.setPen(QtGui.QColor(14, 165, 233))
        font.setPointSize(13)
        painter.setFont(font)
        painter.drawText(self.rect().adjusted(0, 0, 0, -30), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, "Отпустите — область зафиксируется.  Esc — отмена")

    def accept_selection(self):
        if not self.accepted or self.selection_rect.width() < 120 or self.selection_rect.height() < 80:
            self.close()
            return
        rect = self.selection_rect.normalized()
        x1 = max(0, rect.left())
        y1 = max(0, rect.top())
        x2 = min(self.width(), rect.right())
        y2 = min(self.height(), rect.bottom())
        self.close()
        self.parent_callback(x1, y1, x2, y2)


class LumentraceWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} — {APP_SUBTITLE}")
        self.resize(1080, 760)
        self.setMinimumSize(680, 520)
        self._last_colors = []

        self.cam_list = get_available_cameras()
        self.cam_combo_values = [f"Камера {idx}" for idx in self.cam_list]

        self._build_ui()
        self._connect_signals()
        self._init_camera(self.cam_list[0] if self.cam_list else 0)

        # Восстанавливаем настройки из конфига
        self._restore_config()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_ui)
        self.timer.start(33)

        # === ХОТКЕИ (из конфига) ===
        hk = state.hotkeys
        self.shortcut_calibrate = QShortcut(QKeySequence(hk.get("calibrate", "F1")), self)
        self.shortcut_calibrate.activated.connect(self.calibrate_paper)
        self.shortcut_area = QShortcut(QKeySequence(hk.get("select_area", "F2")), self)
        self.shortcut_area.activated.connect(self.start_emulation)
        self.shortcut_start = QShortcut(QKeySequence(hk.get("start_stop", "Space")), self)
        self.shortcut_start.activated.connect(self.on_start_click)
        self.shortcut_pause = QShortcut(QKeySequence(hk.get("pause", "Escape")), self)
        self.shortcut_pause.activated.connect(self.toggle_pause)
        self.shortcut_confirm = QShortcut(QKeySequence(hk.get("confirm", "Return")), self)
        self.shortcut_confirm.activated.connect(self.confirm_pending_transfer)
        self.shortcut_continue = QShortcut(QKeySequence(hk.get("confirm", "Return")), self)
        self.shortcut_continue.activated.connect(self.on_continue_click)
        self.shortcut_reset = QShortcut(QKeySequence(hk.get("reset", "Ctrl+R")), self)
        self.shortcut_reset.activated.connect(self.reset_all)
        self.shortcut_demo = QShortcut(QKeySequence(hk.get("demo", "Ctrl+D")), self)
        self.shortcut_demo.activated.connect(self.toggle_demo_mode)
        self.shortcut_auto = QShortcut(QKeySequence(hk.get("auto_draw", "Ctrl+E")), self)
        self.shortcut_auto.activated.connect(self.toggle_auto_draw)

        state.add_log("Интерфейс PyQt6 запущен. Хоткеи настраиваются в разделе «⚙ Настройки»")

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        root.setStyleSheet(self._main_style())

        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(18, 12, 18, 12)
        main_layout.setSpacing(10)

        # === ЗАГОЛОВОК ===
        header = QLabel(f"<b style='font-size:24px;color:#1e293b'>{APP_NAME}</b>  <span style='color:#64748b'>{APP_SUBTITLE}</span>")
        header.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        main_layout.addWidget(header)

        # === ВИДЕО ПАНЕЛИ ===
        preview = QHBoxLayout()
        preview.setSpacing(12)
        self.video_panel = self._panel("Камера / лист A4")
        self.mask_panel = self._panel("Предпросмотр нового")
        preview.addWidget(self.video_panel, 1)
        preview.addWidget(self.mask_panel, 1)
        main_layout.addLayout(preview, 1)

        # === СТАТУС (подсказка следующего шага) ===
        self.status_label = QLabel("Подключите камеру и положите лист A4 на стол.")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("""
            background:#e0e5ec;
            border: 2px solid #c8ccd4;
            border-radius: 14px;
            font-size:13px;
            color:#9a3412;
            padding:10px;
        """)
        main_layout.addWidget(self.status_label)

        # === СПИСОК ЦВЕТОВ + НАСТРОЙКИ (горизонтально) ===
        mid_row = QHBoxLayout()
        mid_row.setSpacing(12)

        # --- Цвета: список обнаруженных цветов с кнопками удаления ---
        color_card = self._card()
        color_card_layout = QVBoxLayout(color_card)
        color_card_layout.setContentsMargins(12, 8, 12, 8)
        color_card_layout.setSpacing(4)
        color_title = QLabel("🎨 Цвета на рисунке (нажми чтобы исключить)")
        color_title.setStyleSheet("font-weight:bold; color:#334155; font-size:12px; border:none; background:transparent;")
        color_card_layout.addWidget(color_title)

        self.color_list_layout = QHBoxLayout()
        self.color_list_layout.setSpacing(6)
        self.color_list_container = QWidget()
        self.color_list_container.setLayout(self.color_list_layout)
        self.color_list_container.setStyleSheet("background:transparent; border:none;")
        color_card_layout.addWidget(self.color_list_container)

        self.no_colors_label = QLabel("Цвета появятся после рисования на бумаге")
        self.no_colors_label.setStyleSheet("color:#94a3b8; font-size:11px; border:none; background:transparent;")
        color_card_layout.addWidget(self.no_colors_label)

        mid_row.addWidget(color_card, 2)

        # --- Настройки ---
        settings_card = self._card()
        settings_card_layout = QVBoxLayout(settings_card)
        settings_card_layout.setContentsMargins(12, 8, 12, 8)
        settings_card_layout.setSpacing(4)
        settings_title = QLabel("⚙ Настройки")
        settings_title.setStyleSheet("font-weight:bold; color:#334155; font-size:12px; border:none; background:transparent;")
        settings_card_layout.addWidget(settings_title)

        # Скорость
        speed_row = QHBoxLayout()
        speed_row.setSpacing(6)
        speed_lbl = QLabel("Скорость:")
        speed_lbl.setStyleSheet("font-size:11px; border:none; background:transparent;")
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(2, 30)
        self.speed_slider.setValue(8)
        self.speed_slider.setFixedWidth(120)
        self.speed_slider.setStyleSheet(self._slider_style())
        self.speed_label = QLabel("0.4 мс")
        self.speed_label.setStyleSheet("color:#3b82f6; font-weight:bold; font-size:11px; border:none; background:transparent;")
        speed_row.addWidget(speed_lbl)
        speed_row.addWidget(self.speed_slider)
        speed_row.addWidget(self.speed_label)
        speed_row.addStretch()
        settings_card_layout.addLayout(speed_row)

        # Кнопка мыши
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        mouse_lbl = QLabel("Кнопка:")
        mouse_lbl.setStyleSheet("font-size:11px; border:none; background:transparent;")
        self.mouse_btn_combo = QComboBox()
        self.mouse_btn_combo.addItems(["Левая", "Правая", "Средняя"])
        self.mouse_btn_combo.setFixedWidth(90)
        self.mouse_btn_combo.setStyleSheet(self._combo_style())
        btn_row.addWidget(mouse_lbl)
        btn_row.addWidget(self.mouse_btn_combo)
        btn_row.addStretch()
        settings_card_layout.addLayout(btn_row)

        # Хоткеи — редактируемые
        hk_title = QLabel("Хоткеи (нажми чтобы изменить):")
        hk_title.setStyleSheet("font-weight:bold; color:#334155; font-size:11px; border:none; background:transparent; margin-top:4px;")
        settings_card_layout.addWidget(hk_title)

        self.hotkey_buttons = {}
        hk_names = {
            "calibrate": "Калибровка",
            "select_area": "Область",
            "start_stop": "Старт/Стоп",
            "pause": "Пауза",
            "confirm": "Продолжить",
            "reset": "Сброс",
            "demo": "Демо",
            "auto_draw": "Авто",
        }
        for key, label in hk_names.items():
            hk_row = QHBoxLayout()
            hk_row.setSpacing(4)
            hk_lbl = QLabel(f"  {label}:")
            hk_lbl.setStyleSheet("font-size:10px; border:none; background:transparent; color:#475569;")
            hk_lbl.setFixedWidth(75)
            current = state.hotkeys.get(key, "")
            hk_btn = QPushButton(current)
            hk_btn.setFixedHeight(20)
            hk_btn.setFixedWidth(65)
            hk_btn.setStyleSheet("""
                QPushButton {
                    background:#d5dbe3; border:1px solid #b0b8c4; border-radius:6px;
                    font-size:10px; font-weight:bold; color:#1e293b; padding:2px 6px;
                }
                QPushButton:hover { border-color:#3b82f6; color:#2563eb; }
            """)
            hk_btn._hotkey_key = key
            hk_btn.clicked.connect(lambda checked, k=key, b=None: self._start_hotkey_edit(k))
            self.hotkey_buttons[key] = hk_btn
            hk_row.addWidget(hk_lbl)
            hk_row.addWidget(hk_btn)
            hk_row.addStretch()
            settings_card_layout.addLayout(hk_row)

        self._hotkey_editing = None  # какой хоткей сейчас редактируется

        mid_row.addWidget(settings_card, 1)
        main_layout.addLayout(mid_row)

        # === КНОПКИ ПО ЦЕНТРУ СНИЗУ ===
        btn_card = self._card()
        btn_card_layout = QVBoxLayout(btn_card)
        btn_card_layout.setContentsMargins(16, 12, 16, 12)
        btn_card_layout.setSpacing(8)

        # Ряд 1: камера + демо + калибровка + сброс
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        row1.addWidget(QLabel("Камера:"))
        self.camera_combo = QComboBox()
        self.camera_combo.addItems(self.cam_combo_values)
        self.camera_combo.setMinimumWidth(130)
        self.camera_combo.setStyleSheet(self._combo_style())
        row1.addWidget(self.camera_combo)
        self.demo_btn = self._make_btn("Демо без камеры", "#334155", "#e2e8f0")
        self.calibrate_btn = self._make_btn("Шаг 1 · Калибровать A4", "#0f766e", "#d1fae5")
        self.reset_btn = self._make_btn("Сбросить всё", "#991b1b", "#fee2e2")
        row1.addWidget(self.demo_btn)
        row1.addWidget(self.calibrate_btn)
        row1.addWidget(self.reset_btn)
        row1.addStretch()
        btn_card_layout.addLayout(row1)

        # Ряд 2: область + пауза
        row2 = QHBoxLayout()
        row2.setSpacing(8)
        self.area_btn = self._make_btn("Шаг 2 · Выбрать область рисования", "#1d4ed8", "#dbeafe")
        self.pause_btn = self._make_btn("Пауза", "#b45309", "#fef3c7")
        row2.addWidget(self.area_btn)
        row2.addWidget(self.pause_btn)
        row2.addStretch()
        btn_card_layout.addLayout(row2)

        # Ряд 3: авторисование + применить + сбросить + скорость
        row3 = QHBoxLayout()
        row3.setSpacing(8)
        self.auto_draw_btn = self._make_btn("Авто: ВЫКЛ", "#9333ea", "#f3e8ff")
        self.auto_draw_btn.setCheckable(True)
        self.auto_draw_btn.setChecked(False)
        self.monochrome_btn = self._make_btn("Всё одним цветом: ВЫКЛ", "#78716c", "#f5f5f4")
        self.monochrome_btn.setCheckable(True)
        self.monochrome_btn.setChecked(False)
        self.confirm_btn = self._make_btn("Применить новое", "#16a34a", "#dcfce7")
        self.clear_btn = self._make_btn("Сбросить предпросмотр", "#475569", "#e2e8f0")
        row3.addWidget(self.auto_draw_btn)
        row3.addWidget(self.monochrome_btn)
        row3.addWidget(self.confirm_btn)
        row3.addWidget(self.clear_btn)
        row3.addStretch()
        btn_card_layout.addLayout(row3)

        # Ряд 3.5: КНОПКА «ПРОДОЛЖИТЬ» — появляется когда ждём выбора цвета
        self.continue_btn = QPushButton("▶ Продолжить")
        self.continue_btn.setFixedHeight(56)
        self.continue_btn.setMinimumWidth(300)
        self.continue_btn.setVisible(False)
        self.continue_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
                    stop:0 #4ade80, stop:1 #22c55e);
                border: 3px solid #16a34a;
                border-radius: 16px;
                color:white; font-weight:bold; font-size:18px; padding:10px 32px;
            }
            QPushButton:hover { background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #34d399, stop:1 #16a34a); }
            QPushButton:pressed { background:#15803d; border-color:#166534; }
        """)
        self.continue_btn.clicked.connect(self.on_continue_click)
        continue_row = QHBoxLayout()
        continue_row.addStretch()
        continue_row.addWidget(self.continue_btn)
        continue_row.addStretch()
        btn_card_layout.addLayout(continue_row)

        # Ряд 4: ЗАЖАТЬ ДЛЯ ЗАПУСКА (большая кнопка по центру)
        self.start_btn = QPushButton("Запустить")
        self.start_btn.setFixedHeight(52)
        self.start_btn.setMinimumWidth(300)
        self.start_btn.setStyleSheet(self._start_button_style())
        start_row = QHBoxLayout()
        start_row.addStretch()
        start_row.addWidget(self.start_btn)
        start_row.addStretch()
        btn_card_layout.addLayout(start_row)

        main_layout.addWidget(btn_card)

        # === ЛОГ ===
        log_card = self._card()
        log_layout = QVBoxLayout(log_card)
        log_layout.setContentsMargins(12, 8, 12, 8)
        log_title = QLabel("Лог работы системы")
        log_title.setStyleSheet("font-weight:bold; color:#334155; font-size:12px; border:none; background:transparent;")
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(80)
        self.log_text.setStyleSheet("""
            background:#d5dbe3; color:#334155; font-family:Consolas;
            border: 2px solid #c0c6ce; border-radius:10px;
            padding:6px; font-size:11px;
        """)
        log_layout.addWidget(log_title)
        log_layout.addWidget(self.log_text)
        main_layout.addWidget(log_card)

    def _card(self):
        frame = QFrame()
        frame.setStyleSheet("""
            QFrame {
                background: #e0e5ec;
                border-radius: 22px;
                border: 2px solid #c8ccd4;
            }
        """)
        return frame

    def _panel(self, title):
        frame = self._card()
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(14, 12, 14, 12)
        label = QLabel(title)
        label.setStyleSheet("color:#3b82f6; font-size:15px; font-weight:bold; border:none; background:transparent;")
        image = QLabel("Ожидание камеры / демо")
        image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image.setStyleSheet("""
            background:#d5dbe3; color:#94a3b8;
            border-radius:16px; border:2px solid #c0c6ce;
        """)
        image.setMinimumSize(320, 220)
        image.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(label)
        layout.addWidget(image)
        frame.image_label = image
        return frame

    def _make_btn(self, text, fg, bg):
        btn = QPushButton(text)
        btn.setFixedHeight(40)
        btn.setStyleSheet(f"""
            QPushButton {{
                background:#e0e5ec;
                border: 2px solid #c8ccd4;
                border-radius: 12px;
                padding:8px 16px;
                color:{fg};
                font-weight:bold;
                font-size:13px;
            }}
            QPushButton:hover {{
                background:#d1d5db;
                border-color: #b0b6be;
            }}
            QPushButton:pressed {{
                background:#c8ccd4;
                border-color: #a0a8b0;
            }}
            QPushButton:disabled {{
                background:#dce1e8;
                color:#a0a8b0;
                border-color:#d5dbe3;
            }}
        """)
        return btn

    def _start_button_style(self, active=False):
        if active:
            return """
                QPushButton {
                    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
                        stop:0 #4ade80, stop:1 #22c55e);
                    border: 2px solid #16a34a;
                    border-radius: 16px;
                    color:white; font-weight:bold; font-size:18px; padding:10px 32px;
                }
                QPushButton:hover { background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #34d399, stop:1 #16a34a); }
                QPushButton:pressed { background:#15803d; border-color:#166534; }
            """
        return """
            QPushButton {
                background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
                    stop:0 #60a5fa, stop:1 #3b82f6);
                border: 2px solid #2563eb;
                border-radius: 16px;
                color:white; font-weight:bold; font-size:18px; padding:10px 32px;
            }
            QPushButton:hover { background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #93c5fd, stop:1 #2563eb); }
            QPushButton:pressed { background:#1d4ed8; border-color:#1e40af; }
            QPushButton:disabled { background:#b0b8c4; color:#d0d4da; border-color:#c0c8d0; }
        """

    def _combo_style(self):
        return """
            QComboBox {
                background: #e0e5ec;
                border: 2px solid #c8ccd4;
                border-radius: 10px;
                padding: 6px 10px;
                color: #334155;
                font-size: 13px;
            }
            QComboBox:hover { border-color: #93c5fd; }
            QComboBox::drop-down {
                border: none;
                width: 24px;
            }
        """

    def _slider_style(self):
        return """
        QSlider::groove { background:#c8ccd4; height:8px; border-radius:4px; }
        QSlider::handle {
            background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #60a5fa, stop:1 #3b82f6);
            width:18px; border-radius:9px; margin:-5px 0;
            border: 2px solid #2563eb;
        }
        QSlider::sub-page { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #93c5fd, stop:1 #3b82f6); border-radius:4px; }
        """

    def _main_style(self):
        return """
        QMainWindow { background:#e0e5ec; color:#1e293b; font-family:'Segoe UI'; }
        QWidget { background:#e0e5ec; color:#1e293b; font-family:'Segoe UI'; }
        QComboBox {
            background:#e0e5ec;
            border:2px solid #c8ccd4;
            border-radius:10px;
            padding:6px 10px;
            color:#334155;
        }
        QComboBox:hover { border-color: #93c5fd; }
        QLabel { color:#475569; }
        """

    def _connect_signals(self):
        self.camera_combo.currentIndexChanged.connect(self._on_camera_select)
        self.demo_btn.clicked.connect(self.toggle_demo_mode)
        self.calibrate_btn.clicked.connect(self.calibrate_paper)
        self.area_btn.clicked.connect(self.start_emulation)
        self.pause_btn.clicked.connect(self.toggle_pause)
        self.clear_btn.clicked.connect(self.clear_preview)
        self.confirm_btn.clicked.connect(self.confirm_pending_transfer)
        self.start_btn.clicked.connect(self.on_start_click)
        self.auto_draw_btn.clicked.connect(self.toggle_auto_draw)
        self.monochrome_btn.clicked.connect(self.toggle_monochrome)
        self.reset_btn.clicked.connect(self.reset_all)
        self.speed_slider.valueChanged.connect(self.on_speed_change)
        self.mouse_btn_combo.currentIndexChanged.connect(self.on_mouse_button_change)

    def _start_hotkey_edit(self, key):
        """Начать редактирование хоткея — подсвечиваем кнопку и ждём нажатия."""
        if self._hotkey_editing is not None:
            # Сбросить предыдущий
            prev = self.hotkey_buttons.get(self._hotkey_editing)
            if prev:
                prev.setStyleSheet("""
                    QPushButton {
                        background:#d5dbe3; border:1px solid #b0b8c4; border-radius:6px;
                        font-size:10px; font-weight:bold; color:#1e293b; padding:2px 6px;
                    }
                    QPushButton:hover { border-color:#3b82f6; color:#2563eb; }
                """)

        self._hotkey_editing = key
        btn = self.hotkey_buttons.get(key)
        if btn:
            btn.setText("...")
            btn.setStyleSheet("""
                QPushButton {
                    background:#fef3c7; border:2px solid #f59e0b; border-radius:6px;
                    font-size:10px; font-weight:bold; color:#92400e; padding:2px 6px;
                }
            """)

    def _finish_hotkey_edit(self, key, new_sequence):
        """Завершить редактирование хоткея — сохранить и переназначить."""
        self._hotkey_editing = None
        btn = self.hotkey_buttons.get(key)
        if btn:
            btn.setText(new_sequence)
            btn.setStyleSheet("""
                QPushButton {
                    background:#d5dbe3; border:1px solid #b0b8c4; border-radius:6px;
                    font-size:10px; font-weight:bold; color:#1e293b; padding:2px 6px;
                }
                QPushButton:hover { border-color:#3b82f6; color:#2563eb; }
            """)

        # Сохраняем в конфиг
        state.hotkeys[key] = new_sequence
        state.config["hotkeys"] = state.hotkeys
        save_config(state.config)

        # Переназначаем хоткей
        self._rebind_shortcuts()
        state.add_log(f"Хоткей '{key}' изменён на '{new_sequence}'")

    def _rebind_shortcuts(self):
        """Пересоздаёт все шорткаты из текущего конфига."""
        # Удаляем старые
        for attr in dir(self):
            obj = getattr(self, attr, None)
            if isinstance(obj, QShortcut):
                try:
                    obj.setEnabled(False)
                    obj.deleteLater()
                except Exception:
                    pass

        hk = state.hotkeys
        self.shortcut_calibrate = QShortcut(QKeySequence(hk.get("calibrate", "F1")), self)
        self.shortcut_calibrate.activated.connect(self.calibrate_paper)
        self.shortcut_area = QShortcut(QKeySequence(hk.get("select_area", "F2")), self)
        self.shortcut_area.activated.connect(self.start_emulation)
        self.shortcut_start = QShortcut(QKeySequence(hk.get("start_stop", "Space")), self)
        self.shortcut_start.activated.connect(self.on_start_click)
        self.shortcut_pause = QShortcut(QKeySequence(hk.get("pause", "Escape")), self)
        self.shortcut_pause.activated.connect(self.toggle_pause)
        self.shortcut_confirm = QShortcut(QKeySequence(hk.get("confirm", "Return")), self)
        self.shortcut_confirm.activated.connect(self.confirm_pending_transfer)
        self.shortcut_continue = QShortcut(QKeySequence(hk.get("confirm", "Return")), self)
        self.shortcut_continue.activated.connect(self.on_continue_click)
        self.shortcut_reset = QShortcut(QKeySequence(hk.get("reset", "Ctrl+R")), self)
        self.shortcut_reset.activated.connect(self.reset_all)
        self.shortcut_demo = QShortcut(QKeySequence(hk.get("demo", "Ctrl+D")), self)
        self.shortcut_demo.activated.connect(self.toggle_demo_mode)
        self.shortcut_auto = QShortcut(QKeySequence(hk.get("auto_draw", "Ctrl+E")), self)
        self.shortcut_auto.activated.connect(self.toggle_auto_draw)
        # Сохраняем ссылки для блокировки во время рисования
        self._all_shortcuts = [
            self.shortcut_calibrate, self.shortcut_area, self.shortcut_start,
            self.shortcut_pause, self.shortcut_confirm, self.shortcut_continue,
            self.shortcut_reset, self.shortcut_demo, self.shortcut_auto,
        ]

    def keyPressEvent(self, event):
        """Перехват нажатия клавиши для редактирования хоткеев."""
        if self._hotkey_editing is not None:
            key = event.key()
            # Игнорируем служебные клавиши если нажата только она
            if key in (Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt, Qt.Key.Key_Meta):
                return
            seq = event.keyCombination()
            # Формируем строку хоткея
            modifiers = []
            if seq.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier:
                modifiers.append("Ctrl")
            if seq.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
                modifiers.append("Shift")
            if seq.keyboardModifiers() & Qt.KeyboardModifier.AltModifier:
                modifiers.append("Alt")
            key_name = QKeySequence(key).toString()
            if not key_name:
                return
            full = "+".join(modifiers + [key_name]) if modifiers else key_name
            self._finish_hotkey_edit(self._hotkey_editing, full)
            event.accept()
            return
        super().keyPressEvent(event)

    def _restore_config(self):
        """Восстанавливает UI из сохранённого конфига."""
        cfg = state.config
        # Скорость
        speed_ms = cfg.get("draw_speed_ms", 0.4)
        slider_val = int(speed_ms * 10)
        self.speed_slider.setValue(slider_val)
        self.speed_label.setText(f"{speed_ms:.1f} мс")
        with lock:
            state.draw_step_ms = speed_ms
        # Кнопка мыши
        btn = cfg.get("draw_button", "left")
        btn_idx = {"left": 0, "right": 1, "middle": 2}.get(btn, 0)
        self.mouse_btn_combo.setCurrentIndex(btn_idx)
        with lock:
            state.draw_button = btn
        # Исключённые цвета
        excluded = cfg.get("excluded_colors", [])
        with lock:
            state.excluded_colors = set(excluded)
        # Хоткеи — обновляем надписи на кнопках
        hk = cfg.get("hotkeys", {})
        state.hotkeys = hk
        for key, btn in self.hotkey_buttons.items():
            btn.setText(hk.get(key, ""))
        state.add_log(f"Конфиг загружен: скорость={speed_ms}мс, кнопка={btn}, исключённых цветов={len(excluded)}")

    def _on_camera_select(self):
        idx = self.cam_list[self.camera_combo.currentIndex()]
        self._init_camera(idx)

    def _init_camera(self, index):
        with lock:
            if state.cap is not None:
                state.cap.release()
            state.camera_index = index
            state.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            state.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            state.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            state.synthetic_mode = False
            state.base_binary = None
            state.base_gray = None
            state.base_history.clear()
            reset_preview_state()
            if state.cap.isOpened():
                state.add_log(f"Камера {index} успешно открыта.")
            else:
                state.add_log(f"Ошибка: не удалось открыть камеру {index}.")

    def toggle_demo_mode(self):
        with lock:
            state.synthetic_mode = not state.synthetic_mode
            state.synthetic_step = 0
            state.base_binary = None
            state.base_gray = None
            state.base_history.clear()
            reset_preview_state()
            if state.cap is not None:
                state.cap.release()
                state.cap = None
            if state.synthetic_mode:
                state.add_log("Включён демо-режим без камеры: старая линия → рука → новое изменение.")
            else:
                state.add_log("Демо-режим выключен. Подключите камеру.")
                self._init_camera(state.camera_index)

    def calibrate_paper(self):
        with lock:
            if not state.paper_detected or state.paper_corners is None:
                state.add_log("Калибровка невозможна: лист A4 не найден.")
                return
            state.calibration_done = True
            state.base_binary = None
            state.base_gray = None
            state.base_history.clear()
            reset_preview_state()
            metrics = state.paper_metrics or {}
            state.add_log(
                "A4 откалиброван: "
                f"масштаб={metrics.get('area_ratio', 0):.2f}, "
                f"поворот={metrics.get('rotation', 0):.1f}°, "
                f"перспектива={metrics.get('perspective_error', 0):.3f}."
            )

    def toggle_auto_draw(self, checked):
        with lock:
            state.auto_draw = checked
        if checked:
            self.auto_draw_btn.setText("Авто: ВКЛ")
            state.add_log("Авторисование включено: перенос автоматически после ухода руки.")
        else:
            self.auto_draw_btn.setText("Авто: ВЫКЛ")
            state.add_log("Авторисование выключено: нужен ручной клик «Применить новое».")

    def toggle_monochrome(self, checked):
        with lock:
            state.monochrome_mode = checked
        if checked:
            self.monochrome_btn.setText("Всё одним цветом: ВКЛ")
            state.add_log("Монохромный режим: всё одним цветом, без разделения по оттенкам.")
        else:
            self.monochrome_btn.setText("Всё одним цветом: ВЫКЛ")
            state.add_log("Цветной режим: разделение по цветам с паузами.")

    def toggle_pause(self):
        if not state.armed:
            return
        with lock:
            state.paused = not state.paused
            state.mode = "PAUSED" if state.paused else "ARMED"
            if state.paused:
                state.add_log("Пауза включена. Мышь и анализ новых изменений остановлены.")
            else:
                state.add_log("Пауза снята. Можно продолжать перенос.")

    def clear_preview(self):
        with lock:
            reset_preview_state()
            state.add_log("Предпросмотр сброшен. Неподтверждённое изменение не будет перенесено.")

    def reset_all(self):
        with lock:
            state.armed = False
            state.paused = False
            state.calibration_done = False
            state.screen_rect = None
            state.base_gray = None
            state.base_corners = None
            state.base_binary = None
            state.base_history.clear()
            state.hand_present = False
            state.last_hand_state = False
            state.is_drawing = False
            reset_preview_state()
            state.add_log("Всё сброшено: калибровка, область, базовый шаблон.")

    def confirm_pending_transfer(self):
        with lock:
            if state.is_drawing:
                return  # Уже рисуем — не запускать второй поток
            if state.pending_mask is None:
                state.add_log("Нет подтверждённого нового изменения.")
                return
            if state.paused:
                state.add_log("Сначала снимите паузу.")
                return
            if state.screen_rect is None:
                state.add_log("Рабочая область не выбрана.")
                return
            mask = state.pending_mask.copy()
            accepted_gray = state.pending_gray.copy() if state.pending_gray is not None else None
            cur_color = state.pending_color.copy() if state.pending_color is not None else None
            cur_erasure = state.erasure_mask.copy() if state.erasure_mask is not None else None
            rect = state.screen_rect
            state.transfer_confirmed = True
            state.is_drawing = True
            state.add_log("Перенос подтверждён пользователем.")

        draw_thread = threading.Thread(
            target=drawing_thread_worker,
            args=(mask, rect, TARGET_W, TARGET_H, accepted_gray, None, cur_color, cur_erasure),
            daemon=True,
        )
        draw_thread.start()

    def on_continue_click(self):
        """Нажатие кнопки «Продолжить» — сигнализирует drawing_thread_worker."""
        state.color_continue_event.set()
        state.add_log("Продолжить нажато — продолжаю перенос.")

    def on_start_click(self):
        """Простой клик — запускает или останавливает трекер."""
        with lock:
            if state.armed and not state.paused:
                # Уже запущено — ставим паузу
                state.paused = True
                state.mode = "PAUSED"
                state.add_log("Пауза включена.")
            elif state.armed and state.paused:
                # На паузе — снимаем паузу
                state.paused = False
                state.mode = "ARMED"
                state.add_log("Пауза снята.")
            elif state.screen_rect:
                # Область выбрана — запускаем
                state.armed = True
                state.paused = False
                state.mode = "ARMED"
                state.add_log("Трекер запущен! Рисуйте на бумаге.")
            else:
                state.add_log("Сначала выберите область рисования.")

    def start_emulation(self):
        """Открывает оверлей выбора области."""
        try:
            def on_overlay_complete(x1, y1, x2, y2):
                with lock:
                    state.screen_rect = (x1, y1, x2, y2)
                    state.armed = True
                    state.paused = False
                    state.transfer_confirmed = False
                    reset_preview_state()
                    state.add_log(f"Область: ({x1}, {y1}) - ({x2}, {y2})")

            self._overlay = SelectionOverlay(on_overlay_complete)
            state.add_log("Оверлей выбора области открыт.")
        except Exception as e:
            state.add_log(f"Ошибка открытия оверлея: {e}")
            traceback.print_exc()

    def on_speed_change(self, value):
        ms = value / 10.0
        with lock:
            state.draw_step_ms = ms
        self.speed_label.setText(f"{ms:.1f} мс")
        state.config["draw_speed_ms"] = ms
        save_config(state.config)

    def on_mouse_button_change(self, index):
        btn_map = {0: "left", 1: "right", 2: "middle"}
        btn = btn_map.get(index, "left")
        with lock:
            state.draw_button = btn
        state.config["draw_button"] = btn
        save_config(state.config)
        state.add_log(f"Кнопка мыши: {['Левая', 'Правая', 'Средняя'][index]}")

    def _update_color_list(self, detected_colors):
        """Обновляет список цветов как большие цветные квадраты.
        detected_colors: list of {"bgr": (b,g,r), "hex": "#RRGGBB", "count": N, "id": "..."}
        """
        # Удаляем старые виджеты
        while self.color_list_layout.count():
            item = self.color_list_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

        # Фильтруем исключённые
        visible = [d for d in detected_colors if d["id"] not in state.excluded_colors]
        has_any = len(visible) > 0
        self.no_colors_label.setVisible(not has_any)

        for color_info in visible:
            hex_c = color_info["hex"]
            uid = color_info["id"]

            # Большой цветной квадрат — нажми чтобы исключить
            swatch = QPushButton()
            swatch.setFixedSize(52, 52)
            swatch.setToolTip(f"Нажми чтобы НЕ рисовать этот цвет\n{hex_c}")
            swatch.setStyleSheet(f"""
                QPushButton {{
                    background: {hex_c};
                    border: 3px solid #c8ccd4;
                    border-radius: 14px;
                }}
                QPushButton:hover {{
                    border-color: #ef4444;
                    border-width: 3px;
                }}
                QPushButton:pressed {{
                    background: #ef4444;
                }}
            """)
            swatch.clicked.connect(lambda checked, uid=uid, h=hex_c: self._remove_color(uid, h))
            self.color_list_layout.addWidget(swatch)

        if not has_any:
            self.color_list_layout.addStretch()

    def _remove_color(self, color_id, hex_color):
        """Удаляет цвет из списка (навсегда, без возврата)."""
        state.excluded_colors.add(color_id)
        state.config["excluded_colors"] = list(state.excluded_colors)
        save_config(state.config)
        state.add_log(f"Цвет {hex_color} исключён из рисования")
        # Принудительно перерисовываем список цветов
        self._last_colors = []
        with lock:
            detected = list(state.detected_colors)
        self._update_color_list(detected)

    def update_ui(self):
        new_logs = []
        with lock:
            if state.logs:
                new_logs = list(state.logs)
                state.logs.clear()
        if new_logs:
            self.log_text.append("\n".join(new_logs))
            self.log_text.verticalScrollBar().setValue(self.log_text.verticalScrollBar().maximum())

        frame = None
        binary = None
        pending_preview = None
        paper_found = False
        metrics = None
        calibration_done = False
        armed = False
        paused = False
        pending = False
        is_drawing = False
        new_detected = False
        pending_info = None
        color_continue_msg = None
        waiting_for_user = False

        with lock:
            if state.debug_frame is not None:
                frame = state.debug_frame.copy()
            if state.debug_binary is not None:
                binary = state.debug_binary.copy()
            if state.pending_preview is not None:
                pending_preview = state.pending_preview.copy()
            paper_found = state.paper_detected
            metrics = state.paper_metrics
            calibration_done = state.calibration_done
            armed = state.armed
            paused = state.paused
            pending = state.pending_mask is not None and state.new_change_detected
            is_drawing = state.is_drawing
            new_detected = state.new_change_detected
            pending_info = state.pending_info
            color_continue_msg = state.color_continue_msg
            waiting_for_user = state.waiting_for_user
            detected_colors = list(state.detected_colors)

        self._render_image(self.video_panel.image_label, frame, "Ожидание камеры / демо")
        if pending_preview is not None and new_detected:
            self._render_image(self.mask_panel.image_label, pending_preview, "Предпросмотр нового изменения")
        else:
            self._render_image(self.mask_panel.image_label, binary, "Здесь появится только новое")

        # Обновляем список цветов (только при реальном изменении)
        current_ids = [d["id"] for d in detected_colors] if detected_colors else []
        last_ids = [d["id"] for d in self._last_colors] if self._last_colors else []
        if current_ids != last_ids:
            self._update_color_list(detected_colors)
            self._last_colors = list(detected_colors)

        # === Блокировка хоткеев во время рисования ===
        # Хоткеи включены когда: окно активно И НЕ идёт рисование,
        # ИЛИ когда ждём выбора цвета (пользователь может нажать Enter/Space)
        shortcuts_enabled = not state.is_drawing or state.waiting_for_user
        if hasattr(self, '_all_shortcuts'):
            for sc in self._all_shortcuts:
                sc.setEnabled(shortcuts_enabled)

        # === Запрос фокуса (из drawing_thread) ===
        if state.request_focus:
            state.request_focus = False
            self.raise_()
            self.activateWindow()

        # Кнопки
        self.calibrate_btn.setEnabled(paper_found and not calibration_done)
        self.area_btn.setEnabled(paper_found and calibration_done)
        self.pause_btn.setEnabled(armed)
        self.pause_btn.setText("Продолжить" if paused else "Пауза")
        self.clear_btn.setEnabled(pending)
        self.confirm_btn.setEnabled(pending and not paused and not is_drawing)

        # === Кнопка «Продолжить» — появляется когда ждём выбора цвета ===
        self.continue_btn.setVisible(waiting_for_user)
        self.continue_btn.setEnabled(waiting_for_user)
        # Обновляем текст кнопки с текущим цветом
        if waiting_for_user and color_continue_msg:
            self.continue_btn.setText(color_continue_msg[:60])
        elif waiting_for_user:
            self.continue_btn.setText("▶ Продолжить")

        # Кнопка запуска: кликните чтобы старт/пауза
        if armed and not paused:
            self.start_btn.setText("Стоп")
            self.start_btn.setEnabled(True)
            self.start_btn.setStyleSheet(self._start_button_style(active=True))
        elif armed and paused:
            self.start_btn.setText("Продолжить")
            self.start_btn.setEnabled(True)
            self.start_btn.setStyleSheet(self._start_button_style(active=True))
        else:
            self.start_btn.setText("Запустить")
            self.start_btn.setEnabled(state.screen_rect is not None)
            self.start_btn.setStyleSheet(self._start_button_style())

        # Статус-подсказка (неоморфизм: фон = фон окна, цвет через текст/рамку)
        if waiting_for_user and color_continue_msg:
            hint = color_continue_msg
            color = "#e0e5ec"; border = "#22c55e"; fg = "#166534"
        elif not paper_found:
            hint = "Положите лист A4 на контрастный стол — камера ищет бумагу..."
            color = "#e0e5ec"; border = "#f59e0b"; fg = "#92400e"
        elif not calibration_done:
            hint = "Лист A4 найден! Нажмите «Калибровать A4» (F1)"
            color = "#e0e5ec"; border = "#22c55e"; fg = "#166534"
        elif not state.screen_rect:
            hint = "Калибровка OK. Нажмите «Выбрать область» (F2) и рамкой на экране Krita"
            color = "#e0e5ec"; border = "#3b82f6"; fg = "#1e40af"
        elif is_drawing:
            hint = "Перенос выполняется..."
            color = "#e0e5ec"; border = "#64748b"; fg = "#475569"
        elif pending and pending_info:
            hint = f"Новое: px={pending_info.get('white_pixels', 0)}, {pending_info.get('quality', '')}. Нажмите «Применить» (Enter) или «Сбросить»"
            color = "#e0e5ec"; border = "#eab308"; fg = "#854d0e"
        elif armed and not paused:
            hint = "Трекер работает. Рисуйте на бумаге — уберите руку для обнаружения нового.  Space=Стоп, Esc=Пауза"
            color = "#e0e5ec"; border = "#22c55e"; fg = "#166534"
        elif armed and paused:
            hint = "Пауза. Нажмите «Продолжить» (Esc) или Space для стопа."
            color = "#e0e5ec"; border = "#f59e0b"; fg = "#92400e"
        else:
            hint = "Область выбрана. Нажмите «Запустить» (Space) для начала работы."
            color = "#e0e5ec"; border = "#8b5cf6"; fg = "#5b21b6"

        self.status_label.setText(hint)
        self.status_label.setStyleSheet(f"background:{color}; border:2px solid {border}; border-radius:14px; font-size:13px; color:{fg}; padding:10px;")

    def _render_image(self, label, frame, placeholder):
        if frame is None:
            label.setText(placeholder)
            return

        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        image = QImage(frame.data, w, h, bytes_per_line, QImage.Format.Format_BGR888)
        pixmap = QPixmap.fromImage(image)
        label.setPixmap(pixmap.scaled(label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        label.setText("")

    def closeEvent(self, event):
        with lock:
            state.running = False
        if state.cap is not None:
            state.cap.release()
        cv2.destroyAllWindows()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    thread = threading.Thread(target=tracker_worker, daemon=True)
    thread.start()
    window = LumentraceWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
