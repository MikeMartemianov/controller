from flask import Flask, Response, render_template, jsonify, request
from copy import deepcopy
import json
import os
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

app = Flask(__name__)
app.config['SECRET_KEY'] = 'lumentrace-flusk-secret-key-2026'

CONFIG_FILE = os.path.join(os.path.dirname(__file__), 'config.json')
DEFAULT_CONFIG = {
    "excluded_colors": [],
    "draw_button": "left",
    "draw_speed_ms": 0.4,
    "hotkeys": {
        "calibrate": "F1",
        "select_area": "F2",
        "start_stop": "Space",
        "pause": "Escape",
        "confirm": "Return",
        "reset": "Ctrl+R",
        "demo": "Ctrl+D",
        "auto_draw": "Ctrl+E",
        "settings": "Ctrl+,",
    },
}
state_lock = threading.RLock()
camera_lock = threading.RLock()
camera = {
    "cap": None,
    "thread": None,
    "stop_event": threading.Event(),
    "latest_frame": None,
    "latest_gray": None,
    "last_frame_time": 0.0,
    "error": None,
}


def deep_merge(default, saved):
    merged = deepcopy(default)
    for key, value in saved.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def load_config():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            return deep_merge(DEFAULT_CONFIG, saved)
        except Exception:
            pass
    return deepcopy(DEFAULT_CONFIG)


def save_config(cfg):
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving config: {e}")


config = load_config()


class AppState:
    def __init__(self):
        self.connected = False
        self.paper_detected = False
        self.calibration_done = False
        self.area_selected = False
        self.armed = False
        self.paused = False
        self.is_drawing = False
        self.colors = []
        self.excluded_colors = set()
        self.camera_index = 0
        self.camera_running = False
        self.camera_error = None
        self.camera_last_frame_time = 0.0
        self.cameras = []
        self.current_speed = 400
        self.current_button = 'left'
        self.drawing_mode = 'color'
        self.auto_draw = False
        self.monochrome_mode = False
        self.hotkeys = deepcopy(DEFAULT_CONFIG["hotkeys"])
        self.logs = []
        self.pending_mask = None
        self.pending_preview = None
        self.pending_info = None
        self.screen_rect = None
        self.new_change_detected = False
        self.waiting_for_user = False
        self.color_continue_msg = None
        self.synthetic_mode = False
        self.transfer_confirmed = False

    def apply_config(self, cfg):
        self.excluded_colors = set(cfg.get("excluded_colors", []))
        try:
            speed_seconds = float(cfg.get("draw_speed_ms", 0.4))
        except (TypeError, ValueError):
            speed_seconds = 0.4
        self.current_speed = max(1, int(round(speed_seconds * 1000)))
        self.current_button = cfg.get("draw_button", "left")
        if self.current_button not in ["left", "right", "middle"]:
            self.current_button = "left"
        self.hotkeys = deepcopy(cfg.get("hotkeys", DEFAULT_CONFIG["hotkeys"]))

    def add_log(self, message):
        timestamp = datetime.now().strftime("[%H:%M:%S]")
        log_entry = f"{timestamp} {message}"
        with state_lock:
            self.logs.append(log_entry)
            if len(self.logs) > 100:
                self.logs = self.logs[-100:]
        print(log_entry)


state = AppState()
state.apply_config(config)


def dummy_colors():
    return [
        {"id": "RGB_255_0_0", "name": "RED", "hex": "#FF0000", "count": 15},
        {"id": "RGB_0_0_255", "name": "BLUE", "hex": "#0000FF", "count": 12},
        {"id": "RGB_0_255_0", "name": "GREEN", "hex": "#00FF00", "count": 8},
        {"id": "RGB_255_255_0", "name": "YELLOW", "hex": "#FFFF00", "count": 5},
        {"id": "RGB_255_165_0", "name": "ORANGE", "hex": "#FFA500", "count": 3},
        {"id": "RGB_128_0_128", "name": "PURPLE", "hex": "#800080", "count": 7},
        {"id": "RGB_0_255_255", "name": "CYAN", "hex": "#00FFFF", "count": 4},
        {"id": "RGB_0_0_0", "name": "BLACK", "hex": "#000000", "count": 20},
    ]


def make_placeholder_frame(message):
    frame = np.full((480, 640, 3), 224, dtype=np.uint8)
    cv2.putText(
        frame,
        message,
        (54, 230),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (30, 41, 59),
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(frame, (150, 120), (490, 360), (148, 163, 184), 3)
    cv2.putText(
        frame,
        "LUMENTRACE",
        (220, 250),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (37, 99, 235),
        3,
        cv2.LINE_AA,
    )
    return frame


def detect_camera_list():
    cameras = []
    for index in range(5):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        opened = bool(cap.isOpened())
        cap.release()
        cameras.append({"index": index, "name": f"Camera {index}", "available": opened})
    if not any(item["available"] for item in cameras):
        cameras.append({"index": 0, "name": "Camera 0 fallback", "available": False})
    return cameras


def request_json(default=None):
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else (default or {})


def error_response(message, status=400):
    return jsonify({'success': False, 'message': message}), status


def derive_mode():
    if state.is_drawing:
        return "DRAWING"
    if state.waiting_for_user:
        return "WAITING"
    if state.paused:
        return "PAUSED"
    if state.armed:
        return "ARMED"
    if state.area_selected:
        return "READY"
    if state.calibration_done:
        return "SELECT_AREA"
    if state.paper_detected:
        return "CALIBRATE"
    return "SEARCHING"


def derive_hint():
    if state.waiting_for_user and state.color_continue_msg:
        return state.color_continue_msg
    if state.is_drawing:
        return "Перенос выполняется..."
    if not state.connected:
        return "Подключите приложение, запустите камеру или нажмите «Демо без камеры»."
    if not state.paper_detected:
        return "Положите лист A4 на контрастный стол — камера ищет бумагу..."
    if not state.calibration_done:
        return "Лист A4 найден! Нажмите «Калибровать A4»."
    if not state.area_selected:
        return "Калибровка OK. Нажмите «Выбрать область»."
    if state.paused:
        return "Пауза. Нажмите «Продолжить»."
    if state.new_change_detected:
        return "Новое изменение найдено. Нажмите «Применить новое» или «Сбросить предпросмотр»."
    if state.armed:
        return "Трекер работает. Рисуйте на бумаге, затем уберите руку для обнаружения нового."
    return "Область выбрана. Нажмите «Запустить»."


def stop_camera_internal():
    with camera_lock:
        camera["stop_event"].set()
        if camera.get("cap") is not None:
            camera["cap"].release()
            camera["cap"] = None
    if camera.get("thread") and camera["thread"].is_alive():
        camera["thread"].join(timeout=2.0)
    with camera_lock:
        camera["thread"] = None
        camera["latest_frame"] = None
        camera["latest_gray"] = None
        camera["last_frame_time"] = 0.0
        camera["error"] = None
        camera["stop_event"].clear()


def camera_worker(index):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        with camera_lock:
            camera["error"] = f"Camera {index} is not available"
        cap.release()
        with state_lock:
            state.camera_running = False
            state.camera_error = camera["error"]
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    with camera_lock:
        camera["cap"] = cap
        camera["error"] = None

    while not camera["stop_event"].is_set():
        ok, frame = cap.read()
        if not ok:
            with camera_lock:
                camera["error"] = "Не удалось прочитать кадр с камеры"
            time.sleep(0.2)
            continue

        with camera_lock:
            camera["latest_frame"] = frame.copy()
            camera["latest_gray"] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            camera["last_frame_time"] = time.time()
            camera["error"] = None

    cap.release()
    with camera_lock:
        camera["cap"] = None
        camera["latest_frame"] = None
        camera["latest_gray"] = None
        camera["last_frame_time"] = 0.0


def start_camera_internal(index):
    stop_camera_internal()
    index = max(0, int(index))
    with state_lock:
        state.camera_index = index
        state.camera_running = True
        state.camera_error = None
        state.connected = True
    thread = threading.Thread(target=camera_worker, args=(index,), daemon=True)
    with camera_lock:
        camera["thread"] = thread
        camera["stop_event"].clear()
    thread.start()


def generate_video_feed():
    while True:
        with camera_lock:
            frame = camera["latest_frame"].copy() if camera["latest_frame"] is not None else None
            error = camera.get("error")
        if frame is None:
            message = "Камера остановлена" if not state.camera_running else (error or "Ожидание первого кадра")
            frame = make_placeholder_frame(message)
        ok, jpg = cv2.imencode(".jpg", frame)
        if not ok:
            frame = make_placeholder_frame("Ошибка кодирования кадра")
            ok, jpg = cv2.imencode(".jpg", frame)
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + jpg.tobytes()
            + b"\r\n"
        )
        time.sleep(0.05)


@app.route('/')
def index():
    return render_template(
        'index.html',
        hotkeys=config.get("hotkeys", DEFAULT_CONFIG["hotkeys"]),
        default_speed=config.get("draw_speed_ms", 0.4),
        default_button=config.get("draw_button", "left"),
    )


@app.route('/api/state')
def get_state():
    with state_lock:
        with camera_lock:
            camera_last_frame_time = camera["last_frame_time"]
            camera_error = camera.get("error")
        return jsonify({
            'connected': state.connected,
            'paper_detected': state.paper_detected,
            'calibration_done': state.calibration_done,
            'area_selected': state.area_selected,
            'armed': state.armed,
            'paused': state.paused,
            'is_drawing': state.is_drawing,
            'colors': state.colors,
            'excluded_colors': list(state.excluded_colors),
            'camera_index': state.camera_index,
            'camera_running': state.camera_running,
            'camera_error': camera_error,
            'camera_last_frame_time': camera_last_frame_time,
            'cameras': state.cameras,
            'current_speed': state.current_speed,
            'current_button': state.current_button,
            'drawing_mode': state.drawing_mode,
            'auto_draw': state.auto_draw,
            'monochrome_mode': state.monochrome_mode,
            'synthetic_mode': state.synthetic_mode,
            'logs': state.logs[-10:],
            'pending': state.new_change_detected,
            'waiting_for_user': state.waiting_for_user,
            'color_continue_msg': state.color_continue_msg,
            'screen_rect': state.screen_rect,
            'mode': derive_mode(),
            'hint': derive_hint(),
            'hotkeys': deepcopy(state.hotkeys),
        })


@app.route('/api/config', methods=['GET'])
def get_config():
    return jsonify(deepcopy(config))


@app.route('/api/config', methods=['POST'])
def update_config():
    data = request_json()
    global config
    with state_lock:
        for key, value in data.items():
            if key == "hotkeys" and isinstance(value, dict):
                config["hotkeys"].update(value)
            elif key in DEFAULT_CONFIG:
                config[key] = value
        save_config(config)
        state.apply_config(config)
        state.add_log("Настройки сохранены.")
    return jsonify(deepcopy(config))


@app.route('/api/cameras')
def get_cameras():
    with state_lock:
        state.cameras = detect_camera_list()
        return jsonify(deepcopy(state.cameras))


@app.route('/api/action/start_camera', methods=['POST'])
def start_camera():
    data = request_json()
    index = int(data.get('index', state.camera_index))
    probe = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not probe.isOpened():
        probe.release()
        with state_lock:
            state.camera_running = False
            state.camera_error = f"Camera {index} is not available"
        return error_response(f"Camera {index} is not available")
    probe.release()
    start_camera_internal(index)
    state.add_log(f"Камера {index} запущена.")
    return jsonify({'success': True, 'camera_index': index})


@app.route('/api/action/stop_camera', methods=['POST'])
def stop_camera():
    stop_camera_internal()
    with state_lock:
        state.camera_running = False
        state.camera_error = None
        state.connected = state.synthetic_mode
    state.add_log("Камера остановлена.")
    return jsonify({'success': True})


@app.route('/video_feed')
def video_feed():
    return Response(generate_video_feed(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/action/calibrate', methods=['POST'])
def calibrate():
    with state_lock:
        if not state.paper_detected:
            return error_response('Paper not detected')
        if state.calibration_done:
            return error_response('Already calibrated')
        state.calibration_done = True
        state.add_log("A4 откалиброван: масштаб=1.00, поворот=0.0°, перспектива=0.001")
    return jsonify({'success': True, 'message': 'Calibration completed'})


@app.route('/api/action/select_area', methods=['POST'])
def select_area():
    data = request_json()
    rect = data.get('rect')
    with state_lock:
        if not state.calibration_done:
            return error_response('Please calibrate first')
        if rect is None:
            rect = [29, 22, 65, 57]
        try:
            rect = [int(float(value)) for value in rect]
        except (TypeError, ValueError):
            return error_response('Invalid area rectangle')
        if len(rect) != 4:
            return error_response('Invalid area rectangle')
        x1, y1, x2, y2 = rect
        if x2 <= x1 or y2 <= y1:
            return error_response('Invalid area rectangle')
        state.area_selected = True
        state.screen_rect = rect
        state.armed = True
        state.paused = False
        state.transfer_confirmed = False
        state.new_change_detected = False
        state.pending_mask = None
        state.pending_preview = None
        state.pending_info = None
        state.add_log(f"Область выбрана: ({x1}, {y1}) - ({x2}, {y2})")
    return jsonify({'success': True, 'message': 'Area selected', 'screen_rect': state.screen_rect})


@app.route('/api/action/toggle_pause', methods=['POST'])
def toggle_pause():
    with state_lock:
        if not state.armed:
            return error_response('Tracker not armed')
        state.paused = not state.paused
        if state.paused:
            state.add_log("Пауза включена. Мышь и анализ новых изменений остановлены.")
        else:
            state.add_log("Пауза снята. Можно продолжать перенос.")
    return jsonify({'success': True, 'paused': state.paused})


@app.route('/api/action/start_stop', methods=['POST'])
def start_stop():
    with state_lock:
        if state.is_drawing:
            return error_response('Already drawing')
        if state.armed and not state.paused:
            state.paused = True
            state.add_log("Пауза включена.")
        elif state.armed and state.paused:
            state.paused = False
            state.add_log("Пауза снята.")
        elif state.area_selected:
            state.armed = True
            state.paused = False
            state.add_log("Трекер запущен! Рисуйте на бумаге.")
        else:
            return error_response('Сначала выберите область рисования.')
    return jsonify({'success': True})


@app.route('/api/action/clear_preview', methods=['POST'])
def clear_preview():
    with state_lock:
        state.new_change_detected = False
        state.pending_mask = None
        state.pending_preview = None
        state.pending_info = None
        state.waiting_for_user = False
        state.color_continue_msg = None
        state.add_log("Предпросмотр сброшен. Неподтверждённое изменение не будет перенесено.")
    return jsonify({'success': True})


@app.route('/api/action/confirm_transfer', methods=['POST'])
def confirm_transfer():
    with state_lock:
        if not state.area_selected:
            return error_response('Please select area first')
        if state.paused:
            return error_response('Please resume from pause')
        if state.is_drawing:
            return error_response('Already drawing')
        if not state.new_change_detected:
            return error_response('Нет нового изменения для переноса')
        state.transfer_confirmed = True
        state.is_drawing = True
        state.waiting_for_user = False
        state.color_continue_msg = None
        state.add_log("Перенос подтверждён пользователем.")
    delay = max(0.5, min(6.0, state.current_speed / 1000.0))

    def finish_drawing():
        time.sleep(delay)
        with state_lock:
            state.is_drawing = False
            state.transfer_confirmed = False
            state.new_change_detected = False
            state.pending_mask = None
            state.pending_preview = None
            state.pending_info = None
            state.add_log("Перенос завершён.")

    threading.Thread(target=finish_drawing, daemon=True).start()
    return jsonify({'success': True, 'message': 'Transfer confirmed'})


@app.route('/api/action/toggle_demo', methods=['POST'])
def toggle_demo():
    data = request_json()
    enabled = data.get('enabled')
    with state_lock:
        if enabled is None:
            enabled = not state.synthetic_mode
        if enabled:
            stop_camera_internal()
            state.connected = True
            state.synthetic_mode = True
            state.camera_running = False
            state.camera_error = None
            state.paper_detected = True
            state.calibration_done = True
            state.area_selected = True
            state.screen_rect = [29, 22, 65, 57]
            state.armed = True
            state.paused = False
            state.new_change_detected = False
            state.pending_mask = None
            state.pending_preview = None
            state.pending_info = None
            state.add_log("Демо-режим включён: старая линия -> рука -> новое изменение.")
        else:
            state.connected = False
            state.synthetic_mode = False
            state.paper_detected = False
            state.calibration_done = False
            state.area_selected = False
            state.armed = False
            state.paused = False
            state.new_change_detected = False
            state.pending_mask = None
            state.pending_preview = None
            state.pending_info = None
            state.add_log("Демо-режим выключен.")
    return jsonify({'success': True, 'synthetic_mode': state.synthetic_mode})


@app.route('/api/action/simulate_change', methods=['POST'])
def simulate_change():
    with state_lock:
        if not state.area_selected:
            return error_response('Сначала выберите область рисования.')
        state.new_change_detected = True
        state.pending_mask = {'simulated': True}
        state.pending_preview = {'simulated': True}
        state.pending_info = {'white_pixels': 1842, 'quality': 'high'}
        state.colors = dummy_colors()[:4]
        state.waiting_for_user = False
        state.color_continue_msg = None
        state.add_log("Демо-изменение обнаружено: рука убрана, найдена новая линия.")
    return jsonify({'success': True})


@app.route('/api/action/continue', methods=['POST'])
def continue_transfer():
    with state_lock:
        if not state.waiting_for_user:
            return error_response('Ожидание выбора цвета не активно')
        state.waiting_for_user = False
        state.color_continue_msg = None
        state.add_log("Продолжить нажато — продолжаю перенос.")
    return jsonify({'success': True})


@app.route('/api/action/reset', methods=['POST'])
def reset_all():
    with state_lock:
        was_camera_running = state.camera_running
        state.connected = was_camera_running
        state.paper_detected = False
        state.calibration_done = False
        state.area_selected = False
        state.armed = False
        state.paused = False
        state.is_drawing = False
        state.screen_rect = None
        state.pending_mask = None
        state.pending_preview = None
        state.pending_info = None
        state.new_change_detected = False
        state.waiting_for_user = False
        state.color_continue_msg = None
        state.synthetic_mode = False
        state.transfer_confirmed = False
        state.colors = []
        state.add_log("Всё сброшено: калибровка, область, базовый шаблон.")
    return jsonify({'success': True})


@app.route('/api/action/update_speed', methods=['POST'])
def update_speed():
    data = request_json()
    try:
        speed = int(data.get('speed', state.current_speed))
    except (TypeError, ValueError):
        speed = state.current_speed
    with state_lock:
        state.current_speed = max(1, min(10000, speed))
        config["draw_speed_ms"] = round(state.current_speed / 1000.0, 3)
        save_config(config)
        state.add_log(f"Скорость изменена на {state.current_speed} мс")
    return jsonify({'success': True, 'current_speed': state.current_speed})


@app.route('/api/action/update_button', methods=['POST'])
def update_button():
    data = request_json()
    button = data.get('button', state.current_button)
    with state_lock:
        if button not in ['left', 'right', 'middle']:
            return error_response('Invalid button')
        state.current_button = button
        config["draw_button"] = button
        save_config(config)
        state.add_log(f"Кнопка мыши: {'Левая' if button == 'left' else 'Правая' if button == 'right' else 'Средняя'}")
    return jsonify({'success': True})


@app.route('/api/action/update_drawing_mode', methods=['POST'])
def update_drawing_mode():
    data = request_json()
    mode = data.get('mode', state.drawing_mode)
    with state_lock:
        if mode not in ['color', 'monochrome', 'auto']:
            return error_response('Invalid mode')
        state.drawing_mode = mode
        state.auto_draw = mode == 'auto'
        state.monochrome_mode = mode == 'monochrome'
        config["drawing_mode"] = mode
        config["auto_draw"] = state.auto_draw
        config["monochrome_mode"] = state.monochrome_mode
        save_config(config)
        state.add_log(f"Режим рисования изменён на {mode}")
    return jsonify({'success': True})


@app.route('/api/action/toggle_auto_draw', methods=['POST'])
def toggle_auto_draw():
    data = request_json()
    with state_lock:
        enabled = data.get('enabled')
        if enabled is None:
            enabled = not state.auto_draw
        state.auto_draw = bool(enabled)
        if state.auto_draw:
            state.drawing_mode = 'auto'
        elif state.monochrome_mode:
            state.drawing_mode = 'monochrome'
        else:
            state.drawing_mode = 'color'
        config["auto_draw"] = state.auto_draw
        config["drawing_mode"] = state.drawing_mode
        save_config(config)
        state.add_log("Авторисование включено: перенос автоматически после ухода руки." if state.auto_draw else "Авторисование выключено: нужен ручной клик «Применить новое».")
    return jsonify({'success': True})


@app.route('/api/action/toggle_monochrome', methods=['POST'])
def toggle_monochrome():
    data = request_json()
    with state_lock:
        enabled = data.get('enabled')
        if enabled is None:
            enabled = not state.monochrome_mode
        state.monochrome_mode = bool(enabled)
        if state.monochrome_mode:
            state.drawing_mode = 'monochrome'
        elif state.auto_draw:
            state.drawing_mode = 'auto'
        else:
            state.drawing_mode = 'color'
        config["monochrome_mode"] = state.monochrome_mode
        config["drawing_mode"] = state.drawing_mode
        save_config(config)
        state.add_log("Монохромный режим: всё одним цветом, без разделения по оттенкам." if state.monochrome_mode else "Цветной режим: разделение по цветам с паузами.")
    return jsonify({'success': True})


@app.route('/api/action/exclude_color', methods=['POST'])
def exclude_color():
    data = request_json()
    color_id = data.get('color_id')
    with state_lock:
        if not color_id:
            return error_response('No color ID provided')
        if color_id in state.excluded_colors:
            state.excluded_colors.remove(color_id)
            state.add_log(f"Цвет {color_id} восстановлен")
        else:
            state.excluded_colors.add(color_id)
            state.add_log(f"Цвет {color_id} исключён из рисования")
        config["excluded_colors"] = list(state.excluded_colors)
        save_config(config)
    return jsonify({'success': True, 'excluded': list(state.excluded_colors)})


@app.route('/api/colors')
def get_colors():
    colors = dummy_colors()
    excluded = set(state.excluded_colors)
    return jsonify([dict(color, excluded=(color["id"] in excluded)) for color in colors])


def simulate_connection():
    time.sleep(2)
    with state_lock:
        state.connected = True
        state.add_log("FLUSK интерфейс запущен. Подключитесь к приложению.")
    time.sleep(3)
    with state_lock:
        state.paper_detected = True
        state.add_log("Лист A4 обнаружен!")


threading.Thread(target=simulate_connection, daemon=True).start()


if __name__ == '__main__':
    print("Starting FLUSK application...")
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
