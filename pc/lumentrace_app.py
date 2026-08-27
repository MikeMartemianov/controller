import sys
import os
import json
import logging
import threading
import time
import traceback

import cv2
import numpy as np
import pyautogui
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

# ===== Brand and constants =====
APP_NAME = "LUMENTRACE"
APP_SUBTITLE = "Optical Pen Controller for Krita"
TARGET_W = 640
TARGET_H = 452
A4_RATIO = TARGET_W / TARGET_H
LOG_FILE = os.path.join(os.path.dirname(__file__), "app_run.log")
CONFIG_FILE = os.path.join(os.path.dirname(__file__), "config.json")

# Default config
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


def load_config():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            # Merge with defaults
            cfg = DEFAULT_CONFIG.copy()
            for k, v in saved.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
            return cfg
        except Exception:
            pass
    return DEFAULT_CONFIG.copy()


def save_config(cfg):
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Ошибка сохранения конфига: {e}")

os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("lumentrace")

# PyAutoGUI safety: failsafe in the top-left corner and a tiny pause between events.
pyautogui.PAUSE = 0.001
pyautogui.FAILSAFE = True
MIN_DRAW_STEP_SECONDS = 0.001

lock = threading.Lock()


class TrackerState:
    def __init__(self):
        self.running = True

        # Persistent config
        self.config = load_config()
        self.excluded_colors = set(self.config.get("excluded_colors", []))
        self.draw_button = self.config.get("draw_button", "left")
        self.hotkeys = self.config.get("hotkeys", DEFAULT_CONFIG["hotkeys"])

        # Detected colors in current session (for UI display)
        self.detected_colors = []   # list of color names found in latest diff

        # Camera / synthetic source
        self.cap = None
        self.camera_index = 0
        self.synthetic_mode = False
        self.synthetic_step = 0

        # Paper calibration
        self.paper_detected = False
        self.paper_corners = None
        self.paper_metrics = None
        self.calibration_done = False
        self.last_detected_time = 0
        self.paper_stable_frames = 0
        self.paper_lost_frames = 0
        self.REQUIRED_STABLE_FRAMES = 12
        self.REQUIRED_LOST_FRAMES = 8

        # Workflow state
        self.mode = "CALIBRATION"
        self.screen_rect = None
        self.armed = False
        self.paused = False
        self.hand_present = False
        self.last_hand_state = False
        self.is_drawing = False

        # New-change preview and confirmation
        self.pending_mask = None
        self.pending_preview = None
        self.pending_info = None
        self.pending_gray = None
        self.pending_color = None   # цветной warped кадр для определения цвета чернил
        self.new_change_detected = False
        self.transfer_confirmed = False

        # Baseline template (unwarped — re-warped each frame with current corners)
        self.base_gray = None          # unwarped grayscale baseline
        self.base_binary = None
        self.base_corners = None       # corners used when base was captured
        self.base_history = []
        self.base_history_max = 5

        # Auto-draw mode
        self.auto_draw = False          # auto-transfer after hand removal

        # Debug previews
        self.debug_frame = None
        self.debug_binary = None

        # Image processing defaults
        self.flip_image = False
        self.adaptive_block = 21
        self.adaptive_c = 3
        self.edge_margin = 30
        self.diff_threshold = 10       # ниже = ловит тонкие линии
        self.min_component_area = 8    # меньше = ловит мелкие штрихи
        self.draw_step_ms = 0.4        # быстрее = плавнее

        # Color-by-color drawing with user confirmation
        self.color_continue_event = threading.Event()
        self.color_continue_msg = None   # "Выберите СИНИЙ и нажмите Продолжить"
        self.waiting_for_user = False    # True когда ждём нажатия Продолжить
        self.current_drawing_color = None  # Текущий рисуемый цвет (для UI)

        # Erasure support
        self.erasure_mask = None         # маска областей для стирания

        # White balance — непрерывная калибровка по бумаге
        self.white_balance_gains = np.array([1.0, 1.0, 1.0], dtype=np.float32)

        # Monochrome mode — игнорировать цвета, рисовать всё одним цветом
        self.monochrome_mode = False

        # UI focus request during wait
        self.request_focus = False

        # UI log buffer
        self.logs = []

    def add_log(self, msg):
        t_str = time.strftime("[%H:%M:%S]")
        formatted = f"{t_str} {msg}"
        self.logs.append(formatted)
        print(formatted)


state = TrackerState()


def get_available_cameras():
    print("Сканирование доступных камер...")
    available = []
    for index in range(5):
        temp_cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if temp_cap.isOpened():
            available.append(index)
            temp_cap.release()
            print(f"Найдена активная камера с индексом: {index}")
        else:
            print(f"Камера {index} недоступна")
    if not available:
        available = [0]
        print("Камеры не найдены. Используется индекс 0 по умолчанию.")
    return available


def order_paper_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def side_lengths(rect):
    tl, tr, br, bl = rect
    top = np.linalg.norm(tr - tl)
    bottom = np.linalg.norm(br - bl)
    left = np.linalg.norm(bl - tl)
    right = np.linalg.norm(br - tr)
    return top, bottom, left, right


def compute_paper_metrics(corners, frame_shape):
    if corners is None:
        return None

    h, w = frame_shape[:2]
    area = cv2.contourArea(corners.astype("float32"))
    top, bottom, left, right = side_lengths(corners)
    aspect = ((top + bottom) / 2.0) / max(((left + right) / 2.0), 1.0)
    aspect_error = abs(aspect - A4_RATIO) / A4_RATIO
    perspective_error = (
        abs(top - bottom) / max(top + bottom, 1.0)
        + abs(left - right) / max(left + right, 1.0)
    )
    rotation = np.degrees(np.arctan2(corners[1][1] - corners[0][1], corners[1][0] - corners[0][0]))
    if rotation < -90:
        rotation += 180
    if rotation > 90:
        rotation -= 180

    return {
        "area_ratio": area / max(h * w, 1),
        "aspect_ratio": aspect,
        "aspect_error": aspect_error,
        "rotation": rotation,
        "perspective_error": perspective_error,
        "paper_area": area,
    }


def detect_paper_corners(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, None

    frame_area = frame.shape[0] * frame.shape[1]
    min_area = max(15000, frame_area * 0.08)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]

    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.contourArea(approx) > min_area:
            corners = order_paper_points(approx.reshape(4, 2))
            return corners, compute_paper_metrics(corners, frame.shape)

    return None, None


def warp_and_threshold(frame, corners, adaptive_block, adaptive_c):
    pts1 = np.float32(corners)
    pts2 = np.float32([[0, 0], [TARGET_W, 0], [TARGET_W, TARGET_H], [0, TARGET_H]])
    M = cv2.getPerspectiveTransform(pts1, pts2)
    warped = cv2.warpPerspective(frame, M, (TARGET_W, TARGET_H))
    gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray_warped, (9, 9), 0)
    block = adaptive_block if adaptive_block % 2 == 1 else adaptive_block + 1
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        adaptive_c,
    )
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return warped, gray_warped, binary


def make_synthetic_frame(step):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:, :] = (42, 34, 28)

    # A4 sheet with slight perspective and shadow.
    quad = np.array([[78, 42], [560, 34], [584, 382], [54, 406]], dtype=np.int32)
    cv2.fillConvexPoly(frame, quad, (238, 238, 235))
    cv2.polylines(frame, [quad], True, (180, 180, 180), 2)

    # Old line: always present before calibration finishes.
    old_points = np.array([[150, 120], [210, 105], [270, 135], [330, 118], [405, 160]], dtype=np.int32)
    cv2.polylines(frame, [old_points], False, (35, 35, 35), 5, cv2.LINE_AA)

    # Simulated hand/shadow while drawing.
    if 65 <= step <= 115:
        hand = np.zeros_like(frame)
        cv2.ellipse(hand, (360, 245), (145, 70), -18, 0, 360, (20, 20, 20), -1, cv2.LINE_AA)
        frame = cv2.addWeighted(frame, 0.72, hand, 0.35, 0)

    # New line appears only after the hand leaves.
    if step > 125:
        new_points = np.array([[155, 260], [220, 238], [295, 252], [365, 230], [450, 272]], dtype=np.int32)
        cv2.polylines(frame, [new_points], False, (20, 20, 20), 5, cv2.LINE_AA)

        # Closed contour: must remain a contour, not a filled shape.
        cv2.ellipse(frame, (390, 120), (38, 24), 0, 0, 360, (35, 35, 35), 4, cv2.LINE_AA)

    # Small lighting variation to test stabilization.
    if step % 90 == 0:
        frame = np.clip(frame.astype(np.int16) + 4, 0, 255).astype(np.uint8)

    return frame


def apply_edge_margin(mask, edge_margin):
    h, w = mask.shape
    margin = max(0, min(edge_margin, h // 2 - 1, w // 2 - 1))
    if margin <= 0:
        return mask.copy()
    edge_mask = np.zeros_like(mask)
    edge_mask[margin : h - margin, margin : w - margin] = 255
    return cv2.bitwise_and(mask, edge_mask)


def make_diff_mask(base_gray, current_gray, threshold, edge_margin):
    diff_gray = base_gray.astype(np.int16) - current_gray.astype(np.int16)
    diff_gray = np.abs(diff_gray).astype(np.uint8)  # обе стороны разности
    _, diff_mask = cv2.threshold(diff_gray, threshold, 255, cv2.THRESH_BINARY)
    # Лёгкая морфология — сохраняем тонкие линии
    diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    return apply_edge_margin(diff_mask, edge_margin)


def make_diff_masks(base_gray, current_gray, threshold, edge_margin):
    """Разделяет diff на ДОБАВЛЕНИЕ (новый чернила) и УДАЛЕНИЕ (стирание).
    add_mask:    current темнее base → новые линии
    remove_mask: current светлее base → стёртые линии
    """
    diff = base_gray.astype(np.int16) - current_gray.astype(np.int16)

    # Добавление: diff > threshold → base ярче current (новые чернила тёмнее)
    add_diff = np.clip(diff, 0, 255).astype(np.uint8)
    _, add_mask = cv2.threshold(add_diff, threshold, 255, cv2.THRESH_BINARY)

    # Удаление: -diff > threshold → current ярче base (стирание → бумага видна)
    remove_diff = np.clip(-diff, 0, 255).astype(np.uint8)
    _, remove_mask = cv2.threshold(remove_diff, threshold, 255, cv2.THRESH_BINARY)

    # Лёгкая морфология
    kernel = np.ones((2, 2), np.uint8)
    add_mask = cv2.morphologyEx(add_mask, cv2.MORPH_CLOSE, kernel)
    remove_mask = cv2.morphologyEx(remove_mask, cv2.MORPH_CLOSE, kernel)

    add_mask = apply_edge_margin(add_mask, edge_margin)
    remove_mask = apply_edge_margin(remove_mask, edge_margin)

    return add_mask, remove_mask


def clean_ink_mask(mask, color_warped=None, max_component_ratio=0.08, min_area=8):
    """Очищает маску от шума освещения бумаги до анализа штрихов.
    Фильтрует: 1) по площади (>8% = бумага), 2) по HSV (яркая + бесцветная = бумага).
    """
    if mask is None or cv2.countNonZero(mask) == 0:
        return mask

    total_area = mask.shape[0] * mask.shape[1]
    max_area = total_area * max_component_ratio

    # Переводим в HSV для фильтрации пикселей бумаги
    hsv = cv2.cvtColor(color_warped, cv2.COLOR_BGR2HSV) if color_warped is not None else None

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    for label_id in range(1, num_labels):
        comp_area = stats[label_id, cv2.CC_STAT_AREA]
        if comp_area < min_area:
            continue
        if comp_area > max_area:
            continue  # Шум освещения — отбрасываем

        # Жёсткий фильтр по HSV: если компонента — белая бумага, удаляем
        if hsv is not None:
            comp_mask = (labels == label_id)
            mean_v = float(np.mean(hsv[:, :, 2][comp_mask]))
            mean_s = float(np.mean(hsv[:, :, 1][comp_mask]))
            if mean_v > 150 and mean_s < 40:
                continue  # Яркое + бесцветное = бумага

        clean[labels == label_id] = 255
    return clean


def trace_skeleton_paths(skeleton):
    if skeleton is None or cv2.countNonZero(skeleton) == 0:
        return []

    h, w = skeleton.shape
    visited = np.zeros((h, w), dtype=bool)
    paths = []
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    neighbors = cv2.filter2D(skeleton, -1, kernel)

    def dfs(start_y, start_x):
        points = []
        cy, cx = start_y, start_x
        visited[cy, cx] = True
        points.append((cx, cy))

        while True:
            candidates = []
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and skeleton[ny, nx] > 0 and not visited[ny, nx]:
                        candidates.append((neighbors[ny, nx], dy, dx, ny, nx))
            if not candidates:
                break
            candidates.sort()
            _, _, _, ny, nx = candidates[0]
            cy, cx = ny, nx
            visited[cy, cx] = True
            points.append((cx, cy))

        return points

    def append_path(path):
        if len(path) < 3:
            return
        arr = np.array(path, dtype=np.int32)
        if np.linalg.norm(arr[0] - arr[-1]) <= 3.0:
            arr = np.vstack([arr, arr[0]])
        paths.append(arr)

    endpoint_mask = (neighbors == 1) & (skeleton > 0)
    ep_ys, ep_xs = np.where(endpoint_mask)
    for ey, ex in zip(ep_ys.tolist(), ep_xs.tolist()):
        if not visited[ey, ex]:
            append_path(dfs(ey, ex))

    remaining_ys, remaining_xs = np.where((skeleton > 0) & (~visited))
    while len(remaining_ys) > 0:
        sy, sx = int(remaining_ys[0]), int(remaining_xs[0])
        append_path(dfs(sy, sx))
        remaining_ys, remaining_xs = np.where((skeleton > 0) & (~visited))

    return paths


def smooth_path_bezier(points, steps_per_segment=8):
    if len(points) < 3:
        return points

    pts = points.astype(np.float64)
    result = []
    for i in range(len(pts)):
        p0 = pts[max(i - 1, 0)]
        p1 = pts[i]
        p2 = pts[min(i + 1, len(pts) - 1)]
        p3 = pts[min(i + 2, len(pts) - 1)]

        for k in range(steps_per_segment if i < len(pts) - 1 else 1):
            t = k / steps_per_segment
            t2 = t * t
            t3 = t2 * t
            bx = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            by = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            result.append((int(bx), int(by)))
    return result


def extract_diff_strokes(diff_mask, edge_margin, min_component_area=12):
    """Извлекает штрихи как пути, а заливку — только для плотных областей.
    Контур круга НЕ заливается — нужна плотная штриховка внутри.
    """
    h, w = diff_mask.shape
    mask = apply_edge_margin(diff_mask, edge_margin)
    white_px = cv2.countNonZero(mask)
    if white_px < 3:
        return [], [], {"white_pixels": 0, "paths": 0, "fills": 0, "thin_components": 0, "dense_components": 0, "confidence": 0, "quality": "Нет изменения"}

    # Убираем MORPH_OPEN — он убивает тонкие линии
    skel_input = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))

    try:
        skeleton = cv2.ximgproc.thinning(skel_input, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    except Exception:
        skeleton = np.zeros_like(skel_input)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        img = skel_input.copy()
        while True:
            eroded = cv2.erode(img, element)
            temp = cv2.dilate(eroded, element)
            temp = cv2.subtract(img, temp)
            skeleton = cv2.bitwise_or(skeleton, temp)
            img = eroded.copy()
            if cv2.countNonZero(img) == 0:
                break

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skel_input, 8)
    # >>> ЛИМИТ: компоненты >10% площади = шум освещения, не чернила <<<
    total_mask_area = max(h * w, 1)
    max_comp_area = int(total_mask_area * 0.10)
    paths = []
    fills = []
    thin_components = 0
    dense_components = 0

    for label in range(1, num_labels):
        comp_mask = (labels == label).astype(np.uint8) * 255
        x, y, cw, ch = stats[label, :4]
        comp_pixels = int(stats[label, cv2.CC_STAT_AREA])
        if comp_pixels < min_component_area:
            continue
        if comp_pixels > max_comp_area:
            continue  # Огромная область — шум освещения, НЕ чернила

        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        bbox_area = max(cw * ch, 1)

        # --- SOLIDITY: проверка плотности контура ---
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / max(hull_area, 1)  # 1.0 = заполнено, ~0.1 = контур
        fill_ratio = area / bbox_area
        density = comp_pixels / bbox_area

        # Заливка ТОЛЬКО если:
        # - высокая solidity (область плотная, не полый контур)
        # - высокая плотность пикселей
        if solidity >= 0.65 and density >= 0.25 and fill_ratio >= 0.30:
            fills.append(contour)
            dense_components += 1
        else:
            comp_skeleton = cv2.bitwise_and(skeleton, skeleton, mask=comp_mask)
            comp_paths = trace_skeleton_paths(comp_skeleton)
            if not comp_paths and comp_pixels >= min_component_area:
                # Контуры без скелета — рисуем как контур
                if len(contour) >= 3:
                    paths.append(contour.reshape(-1, 2))
            else:
                paths.extend(comp_paths)
            thin_components += 1

    confidence = 0
    if white_px >= 80 and (len(paths) > 0 or len(fills) > 0):
        confidence = 95
    elif white_px >= 25:
        confidence = 72
    elif white_px >= 8:
        confidence = 48
    else:
        confidence = 20

    quality = "Уверенно" if confidence >= 80 else ("Слабый участок" if confidence >= 45 else "Шум / требуется проверка")

    return paths, fills, {
        "white_pixels": white_px,
        "paths": len(paths),
        "fills": len(fills),
        "thin_components": thin_components,
        "dense_components": dense_components,
        "confidence": confidence,
        "quality": quality,
    }


def classify_component_color(comp_mask, color_warped):
    """Определяет доминирующий цвет компонента по HSV.
    Возвращает (hue_name, hue_category) — например 'BLUE', 'cool'.
    Если компонент — белая/кремовая бумага, возвращает 'WHITE'.

    Использует МЕДИАНУ вместо среднего для устойчивости к шуму.
    Ключи — строго фиксированные строковые константы.
    """
    if color_warped is None or comp_mask is None:
        return "BLACK", "neutral"

    mask_bool = comp_mask > 0
    if not np.any(mask_bool):
        return "BLACK", "neutral"

    hsv = cv2.cvtColor(color_warped, cv2.COLOR_BGR2HSV)
    h_channel = hsv[:, :, 0]   # 0-179
    s_channel = hsv[:, :, 1]   # 0-255
    v_channel = hsv[:, :, 2]   # 0-255

    # МЕДИАНА вместо среднего — устойчивее к единичным пикселям шума
    pixel_h = h_channel[mask_bool]
    pixel_s = s_channel[mask_bool]
    pixel_v = v_channel[mask_bool]
    median_h = float(np.median(pixel_h))
    median_s = float(np.median(pixel_s))
    median_v = float(np.median(pixel_v))

    # === БУМАГА: высокая яркость + низкая насыщенность ===
    if median_v > 200 and median_s < 80:
        return "WHITE", "paper"
    if median_v > 170 and median_s < 55:
        return "WHITE", "paper"
    if median_v > 150 and median_s < 40:
        return "WHITE", "paper"
    if median_v > 130 and median_s < 30:
        return "WHITE", "paper"

    # === ЧЁРНЫЙ: очень низкая насыщенность ИЛИ очень низкая яркость ===
    if median_s < 10 and median_v < 200:
        return "BLACK", "neutral"
    if median_v < 30:
        return "BLACK", "neutral"

    # === КЛАССИФИКАЦИЯ ПО HUE (OpenCV: H=0-179) ===
    # Красный: 0-10 ИЛИ 160-179 (красный разорван в HSV)
    if median_h < 12 or median_h > 163:
        return "RED", "warm"
    elif 12 <= median_h < 25:
        return "ORANGE", "warm"
    elif 25 <= median_h < 40:
        return "YELLOW", "warm"
    elif 40 <= median_h < 80:
        return "GREEN", "cool"
    elif 80 <= median_h < 100:
        return "CYAN", "cool"
    elif 100 <= median_h < 140:
        return "BLUE", "cool"
    elif 140 <= median_h < 163:
        return "PURPLE", "cool"
    else:
        return "BLACK", "neutral"


def detect_all_colors(diff_mask, color_warped, edge_margin, min_component_area=8):
    """Анализирует цвета РЕАЛЬНЫХ чернильных компонент (не бумаги!).

    Шаг 1: Находим компоненты связности в diff_mask.
    Шаг 2: Отбрасываем компоненты > 10% площади — это шум освещения по всей бумаге.
    Шаг 3: Для каждой оставшейся компоненты (реальная чернильная линия/заливка)
            берём BGR пиксели из color_warped.
    Шаг 4: Фильтруем отдельные белые пиксели (края линий).
    Шаг 5: Группируем по HSV-бакетам и возвращаем средний цвет каждой группы.

    Возвращает: [{"bgr": (b,g,r), "hex": "#RRGGBB", "count": N, "id": "RGB_R_G_B"}, ...]
    """
    if color_warped is None or diff_mask is None:
        return []

    mask = apply_edge_margin(diff_mask, edge_margin)
    total_mask_area = mask.shape[0] * mask.shape[1]

    # === ШАГ 1: Разбиваем на компоненты связности ===
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)

    # === ШАГ 2: Собираем пиксели ТОЛЬКО из «нормальных» компонент ===
    # Компонента > 10% площади маски = шум освещения (вся бумага), не чернила
    max_component_area = total_mask_area * 0.10
    ink_ys = []
    ink_xs = []
    for label_id in range(1, num_labels):  # 0 = фон
        comp_area = stats[label_id, cv2.CC_STAT_AREA]
        if comp_area < min_component_area:
            continue  # Слишком мелкая — пыль
        if comp_area > max_component_area:
            continue  # Слишком большая — это область бумаги из-за шума освещения
        # Эта компонента — реальная чернильная линия/точка/заливка
        comp_mask = (labels == label_id)
        comp_ys, comp_xs = np.where(comp_mask)
        ink_ys.append(comp_ys)
        ink_xs.append(comp_xs)

    if not ink_ys:
        return []

    ink_ys = np.concatenate(ink_ys)
    ink_xs = np.concatenate(ink_xs)

    # === ШАГ 3: Берём BGR из color_warped ===
    bgr_pixels = color_warped[ink_ys, ink_xs]  # (N, 3)

    # === ШАГ 4: Фильтруем остатки белых пикселей (края линий на стыке с бумагой) ===
    hsv_pixels = cv2.cvtColor(bgr_pixels.reshape(1, -1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    s_ch = hsv_pixels[:, 1].astype(np.float32)
    v_ch = hsv_pixels[:, 2].astype(np.float32)
    keep = ~((v_ch > 180) & (s_ch < 50))  # Белый/кремовый: яркий + бесцветный
    if not np.any(keep):
        return []
    bgr_pixels = bgr_pixels[keep]
    h_ch = hsv_pixels[keep, 0].astype(np.float32)
    s_ch = s_ch[keep]
    v_ch = v_ch[keep]
    n = len(bgr_pixels)

    # === ШАГ 5: Кластеризация по HSV-бакетам ===
    bins = {}
    for i in range(n):
        h_bin = int(h_ch[i]) // 10
        s_bin = 0 if s_ch[i] < 40 else (1 if s_ch[i] < 120 else 2)
        v_bin = 0 if v_ch[i] < 80 else (1 if v_ch[i] < 180 else 2)
        key = (h_bin, s_bin, v_bin)
        if key not in bins:
            bins[key] = {"b_sum": np.float64(0), "g_sum": np.float64(0),
                         "r_sum": np.float64(0), "count": 0}
        bins[key]["b_sum"] += float(bgr_pixels[i, 0])
        bins[key]["g_sum"] += float(bgr_pixels[i, 1])
        bins[key]["r_sum"] += float(bgr_pixels[i, 2])
        bins[key]["count"] += 1

    min_pixels = max(5, n // 50)
    results = []
    for key, data in bins.items():
        if data["count"] < min_pixels:
            continue
        avg_b = int(data["b_sum"] / data["count"])
        avg_g = int(data["g_sum"] / data["count"])
        avg_r = int(data["r_sum"] / data["count"])
        hex_color = f"#{avg_r:02x}{avg_g:02x}{avg_b:02x}"
        uid = f"RGB_{avg_r}_{avg_g}_{avg_b}"
        results.append({
            "bgr": (avg_b, avg_g, avg_r),
            "hex": hex_color,
            "count": data["count"],
            "id": uid,
        })

    results.sort(key=lambda x: -x["count"])
    return results


def group_strokes_by_color(diff_mask, color_warped, edge_margin, min_component_area=8):
    """Разделяет пути и заливки по цветам.
    Возвращает (OrderedDict, total_info).
    Ключи — строго строковые константы: "BLACK", "RED", "BLUE", "GREEN", "PURPLE", "CYAN", "ORANGE", "YELLOW".
    Если компонент не классифицируется — попадает в "BLACK" (самый безопасный默认).
    Порядок: чёрный первый, потом цветные по приоритету.
    """
    from collections import OrderedDict

    h, w = diff_mask.shape
    mask = apply_edge_margin(diff_mask, edge_margin)
    white_px = cv2.countNonZero(mask)
    empty_info = {"white_pixels": white_px, "paths": 0, "fills": 0,
                  "thin_components": 0, "dense_components": 0,
                  "colors_detected": [], "confidence": 0, "quality": "Нет изменения"}
    if white_px < 3:
        return OrderedDict(), empty_info

    skel_input = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))

    try:
        skeleton = cv2.ximgproc.thinning(skel_input, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    except Exception:
        skeleton = np.zeros_like(skel_input)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        img = skel_input.copy()
        while True:
            eroded = cv2.erode(img, element)
            temp = cv2.dilate(eroded, element)
            temp = cv2.subtract(img, temp)
            skeleton = cv2.bitwise_or(skeleton, temp)
            img = eroded.copy()
            if cv2.countNonZero(img) == 0:
                break

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skel_input, 8)
    # >>> ЛИМИТ: компоненты >10% площади = шум освещения, не чернила <<<
    total_mask_area = max(h * w, 1)
    max_comp_area = int(total_mask_area * 0.10)

    # Временные структуры: color_name -> (paths_list, fills_list)
    color_groups = {}
    total_info = {"white_pixels": white_px, "paths": 0, "fills": 0,
                  "thin_components": 0, "dense_components": 0,
                  "colors_detected": [], "confidence": 0, "quality": "Нет"}

    # Порядок цветов для приоритета отрисовки
    color_priority = {"BLACK": 0, "BLUE": 1, "RED": 2, "GREEN": 3, "PURPLE": 4,
                      "CYAN": 5, "ORANGE": 6, "YELLOW": 7}

    for label in range(1, num_labels):
        comp_mask = (labels == label).astype(np.uint8) * 255
        x, y, cw, ch = stats[label, :4]
        comp_pixels = int(stats[label, cv2.CC_STAT_AREA])
        if comp_pixels < min_component_area:
            continue
        if comp_pixels > max_comp_area:
            continue  # Огромная область — шум освещения, НЕ чернила

        # Классифицируем цвет этой компоненты
        hue_name, _ = classify_component_color(comp_mask, color_warped)

        # === ПРОПУСК белых/кремовых компонентов ===
        if hue_name == "WHITE":
            continue

        # === ПРОПУСК исключённых цветов (по RGB ID) ===
        if state.excluded_colors and color_warped is not None:
            comp_ys, comp_xs = np.where(comp_mask > 0)
            if len(comp_ys) > 0:
                avg_bgr = color_warped[comp_ys, comp_xs].mean(axis=0).astype(int)
                comp_id = f"RGB_{avg_bgr[2]}_{avg_bgr[1]}_{avg_bgr[0]}"
                # Проверяем совпадение с исключёнными (с допуском ±30 на канал)
                excluded = False
                for ex_id in state.excluded_colors:
                    if ex_id.startswith("RGB_"):
                        parts = ex_id.split("_")
                        if len(parts) == 4:
                            er, eg, eb = int(parts[1]), int(parts[2]), int(parts[3])
                            if (abs(int(avg_bgr[2]) - er) < 30 and
                                abs(int(avg_bgr[1]) - eg) < 30 and
                                abs(int(avg_bgr[0]) - eb) < 30):
                                excluded = True
                                break
                if excluded:
                    continue

        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        bbox_area = max(cw * ch, 1)

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / max(hull_area, 1)
        fill_ratio = area / bbox_area
        density = comp_pixels / bbox_area

        if hue_name not in color_groups:
            color_groups[hue_name] = {"paths": [], "fills": []}

        if solidity >= 0.65 and density >= 0.25 and fill_ratio >= 0.30:
            color_groups[hue_name]["fills"].append(contour)
            total_info["dense_components"] += 1
        else:
            comp_skeleton = cv2.bitwise_and(skeleton, skeleton, mask=comp_mask)
            comp_paths = trace_skeleton_paths(comp_skeleton)
            if not comp_paths and comp_pixels >= min_component_area:
                if len(contour) >= 3:
                    color_groups[hue_name]["paths"].append(contour.reshape(-1, 2))
            else:
                color_groups[hue_name]["paths"].extend(comp_paths)
            total_info["thin_components"] += 1

    # Подсчёт итогов
    total_info["paths"] = sum(len(g["paths"]) for g in color_groups.values())
    total_info["fills"] = sum(len(g["fills"]) for g in color_groups.values())
    total_info["colors_detected"] = list(color_groups.keys())

    if white_px >= 80 and (total_info["paths"] > 0 or total_info["fills"] > 0):
        total_info["confidence"] = 95
    elif white_px >= 25:
        total_info["confidence"] = 72
    elif white_px >= 8:
        total_info["confidence"] = 48
    else:
        total_info["confidence"] = 20

    total_info["quality"] = (
        "Уверенно" if total_info["confidence"] >= 80
        else ("Слабый участок" if total_info["confidence"] >= 45
              else "Шум / требуется проверка")
    )

    # Сортируем по приоритету цветов (чёрный первый)
    sorted_groups = OrderedDict()
    for cname in sorted(color_groups.keys(), key=lambda c: color_priority.get(c, 99)):
        sorted_groups[cname] = color_groups[cname]

    return sorted_groups, total_info


def build_diff_preview(diff_mask, paths, fills, info):
    preview = cv2.cvtColor(diff_mask, cv2.COLOR_GRAY2BGR)

    for path in paths:
        if len(path) > 1:
            cv2.polylines(preview, [path], False, (0, 220, 255), 2, cv2.LINE_AA)

    for contour in fills:
        overlay = preview.copy()
        cv2.drawContours(overlay, [contour], -1, (180, 0, 220), -1)
        cv2.addWeighted(overlay, 0.22, preview, 0.78, 0, preview)
        cv2.drawContours(preview, [contour], -1, (180, 0, 220), 2)

    cv2.putText(
        preview,
        f"НОВОЕ: {info.get('quality', '')} | px={info.get('white_pixels', 0)}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0) if info.get("confidence", 0) >= 80 else (0, 180, 255),
        2,
    )
    return preview


def drag_path(points, to_screen, speed=0.0008):
    """Рисует плавную непрерывную линию через moveTo (без разрывов)."""
    if len(points) < 2:
        return False

    btn = state.draw_button
    effective_speed = max(speed, MIN_DRAW_STEP_SECONDS)
    sx, sy = to_screen(points[0][0], points[0][1])
    pyautogui.moveTo(sx, sy, duration=0.01)
    pyautogui.mouseDown(button=btn)

    for pt in points[1:]:
        if state.paused:
            pyautogui.mouseUp(button=btn)
            return False
        sx, sy = to_screen(pt[0], pt[1])
        pyautogui.moveTo(sx, sy, duration=effective_speed)

    pyautogui.mouseUp(button=btn)
    return True


def should_stop_drawing():
    with lock:
        return state.paused or not state.armed or not state.running


def drawing_thread_worker(diff_mask, screen_rect, target_w, target_h, accepted_gray=None, corners=None, color_warped=None, erasure_mask=None):
    """Рисует штрихи в Krita, разделяя по цветам.
    Каждый цвет рисуется ПОСЛЕ подтверждения пользователя (нажатие «Продолжить»).
    После ВСЕХ цветов — стирание (если обнаружены исчезнувшие линии).
    """
    def _wait_for_continue(msg):
        """Показывает сообщение и ждёт пока пользователь нажмёт «Продолжить».
        Возвращает True если пользователь подтвердил, False если остановлен.
        """
        with lock:
            state.color_continue_msg = msg
            state.waiting_for_user = True
            state.request_focus = True
            state.color_continue_event.clear()

        # Ждём с таймаутом, чтобы проверять should_stop_drawing
        while not state.color_continue_event.is_set():
            if should_stop_drawing():
                with lock:
                    state.color_continue_msg = None
                    state.waiting_for_user = False
                return False
            state.color_continue_event.wait(timeout=0.5)

        with lock:
            state.color_continue_msg = None
            state.waiting_for_user = False
        return True

    def _draw_contour_fill(contour, to_screen, step_duration):
        """Рисует заливку контура горизонтальными линиями."""
        x, y, cw, ch = cv2.boundingRect(contour)
        for row in range(y, y + ch, 2):
            if should_stop_drawing():
                return False
            line_points = []
            for col in range(x, x + cw):
                if cv2.pointPolygonTest(contour, (float(col), float(row)), False) >= 0:
                    line_points.append((col, row))
            if len(line_points) > 1:
                if not drag_path(line_points, to_screen, speed=step_duration):
                    return False
        return True

    def _draw_paths(paths, to_screen, step_duration):
        """Рисует список путей (сглаженных)."""
        for path in paths:
            if should_stop_drawing():
                return False
            smoothed = smooth_path_bezier(path, steps_per_segment=12)
            if len(smoothed) < 2:
                continue
            if not drag_path(smoothed, to_screen, speed=step_duration):
                return False
        return True

    try:
        x1, y1, x2, y2 = screen_rect
        if x2 <= x1 or y2 <= y1:
            with lock:
                state.add_log("Рабочая область некорректна. Перенос отменён.")
            return

        screen_w = x2 - x1
        screen_h = y2 - y1

        def to_screen(px, py):
            sx = int(x1 + (px / target_w) * screen_w)
            sy = int(y1 + (py / target_h) * screen_h)
            return max(x1, min(x2 - 1, sx)), max(y1, min(y2 - 1, sy))

        with lock:
            state.add_log("Переход в Krita: 1.5 сек.")
        time.sleep(1.5)

        step_duration = max(0.0002, state.draw_step_ms / 1000.0)
        completed = False

        color_names_ru = {
            "BLACK": "чёрный", "BLUE": "синий", "RED": "красный",
            "GREEN": "зелёный", "PURPLE": "фиолетовый", "CYAN": "голубой",
            "ORANGE": "оранжевый", "YELLOW": "жёлтый",
        }

        # ========================================
        # ЭТАП 1: Рисование по цветам (НОВЫЕ линии)
        # ========================================
        if state.monochrome_mode:
            # --- Монохромный режим: всё одним цветом, без пауз ---
            paths, fills, debug_info = extract_diff_strokes(diff_mask, state.edge_margin, state.min_component_area)
            if debug_info["white_pixels"] < 5:
                has_erasure = erasure_mask is not None and cv2.countNonZero(erasure_mask) > 10
                if not has_erasure:
                    with lock:
                        state.add_log("Нет пикселей для отрисовки.")
                    return

            msg = (
                f"🖌 Выберите кисть и нажмите «Продолжить» "
                f"({debug_info['paths']} путей, {debug_info['fills']} заливок)"
            )
            if not _wait_for_continue(msg):
                return

            with lock:
                state.add_log(
                    f"Перенос: paths={debug_info['paths']}, fills={debug_info['fills']}, "
                    f"качество={debug_info['quality']}"
                )

            for contour in fills:
                if should_stop_drawing():
                    return
                if not _draw_contour_fill(contour, to_screen, step_duration):
                    with lock:
                        state.add_log("Перенос остановлен.")
                    return

            if not _draw_paths(paths, to_screen, step_duration):
                with lock:
                    state.add_log("Перенос остановлен.")
                return

        elif color_warped is not None:
            color_groups, debug_info = group_strokes_by_color(
                diff_mask, color_warped, state.edge_margin, state.min_component_area
            )
            if debug_info["white_pixels"] < 5:
                has_erasure = erasure_mask is not None and cv2.countNonZero(erasure_mask) > 10
                if not has_erasure:
                    with lock:
                        state.add_log("Нет пикселей для отрисовки.")
                    return

            if not color_groups:
                cleaned_mask = clean_ink_mask(diff_mask, color_warped)
                fallback_paths, fallback_fills, fallback_info = extract_diff_strokes(
                    cleaned_mask, state.edge_margin, state.min_component_area
                )
                if fallback_info["white_pixels"] < 5:
                    has_erasure = erasure_mask is not None and cv2.countNonZero(erasure_mask) > 10
                    if not has_erasure:
                        with lock:
                            state.add_log(
                                "Все найденные цвета исключены или распознаны как бумага — "
                                "рисовать нечего. Нажмите «Вернуть все цвета», если это случайно."
                            )
                        return

                msg = (
                    "⚠ Все цвета сейчас исключены. Включён аварийный монохромный перенос: "
                    f"нажмите «Продолжить» ({fallback_info['paths']} путей, "
                    f"{fallback_info['fills']} заливок)."
                )
                if not _wait_for_continue(msg):
                    return

                with lock:
                    state.add_log(
                        "Аварийный монохромный перенос: "
                        f"paths={fallback_info['paths']}, fills={fallback_info['fills']}, "
                        f"качество={fallback_info['quality']}"
                    )

                for contour in fallback_fills:
                    if should_stop_drawing():
                        return
                    if not _draw_contour_fill(contour, to_screen, step_duration):
                        with lock:
                            state.add_log("Перенос остановлен.")
                        return

                if not _draw_paths(fallback_paths, to_screen, step_duration):
                    with lock:
                        state.add_log("Перенос остановлен.")
                    return

            else:
                colors_list = list(color_groups.keys())

                with lock:
                    state.add_log(
                        f"Цвета: {', '.join(colors_list)} | "
                        f"paths={debug_info['paths']}, fills={debug_info['fills']}"
                    )

                for ci, (color_name, group) in enumerate(color_groups.items()):
                    if should_stop_drawing():
                        with lock:
                            state.add_log("Перенос остановлен.")
                        return

                    color_ru = color_names_ru.get(color_name, color_name)
                    total_strokes = len(group["fills"]) + len(group["paths"])

                    msg = (
                        f"🎨 Выберите цвет «{color_ru.upper()}» в Krita, "
                        f"затем нажмите «Продолжить» "
                        f"({ci + 1}/{len(colors_list)}, {total_strokes} штрихов)"
                    )
                    with lock:
                        state.current_drawing_color = color_name
                    if not _wait_for_continue(msg):
                        with lock:
                            state.current_drawing_color = None
                        return

                    # Пауза 1.5 сек — пользователь возвращается к холсту
                    time.sleep(1.5)

                    with lock:
                        state.add_log(f"Рисую: {color_ru} ({ci + 1}/{len(colors_list)})")

                    for contour in group["fills"]:
                        if should_stop_drawing():
                            return
                        if not _draw_contour_fill(contour, to_screen, step_duration):
                            with lock:
                                state.add_log("Перенос остановлен.")
                            return

                    if not _draw_paths(group["paths"], to_screen, step_duration):
                        with lock:
                            state.add_log("Перенос остановлен.")
                        return

                    with lock:
                        state.add_log(f"✓ Готово: {color_ru}")

        else:
            # --- Нет цветового кадра — монохромный режим по умолчанию ---
            paths, fills, debug_info = extract_diff_strokes(diff_mask, state.edge_margin, state.min_component_area)
            if debug_info["white_pixels"] < 5:
                has_erasure = erasure_mask is not None and cv2.countNonZero(erasure_mask) > 10
                if not has_erasure:
                    with lock:
                        state.add_log("Нет пикселей для отрисовки.")
                    return

            msg = (
                f"🖌 Выберите кисть и нажмите «Продолжить» "
                f"({debug_info['paths']} путей, {debug_info['fills']} заливок)"
            )
            if not _wait_for_continue(msg):
                return

            with lock:
                state.add_log(
                    f"Перенос: paths={debug_info['paths']}, fills={debug_info['fills']}, "
                    f"качество={debug_info['quality']}"
                )

            for contour in fills:
                if should_stop_drawing():
                    return
                if not _draw_contour_fill(contour, to_screen, step_duration):
                    with lock:
                        state.add_log("Перенос остановлен.")
                    return

            if not _draw_paths(paths, to_screen, step_duration):
                with lock:
                    state.add_log("Перенос остановлен.")
                return

        # ========================================
        # ЭТАП 2: СТИРАНИЕ (после ВСЕХ цветов)
        # ========================================
        if erasure_mask is not None and cv2.countNonZero(erasure_mask) > 10:
            erasure_paths, erasure_fills, er_info = extract_diff_strokes(
                erasure_mask, state.edge_margin, state.min_component_area
            )
            total_erasure = er_info["paths"] + er_info["fills"]

            if total_erasure > 0:
                erasure_msg = (
                    f"🧹 Обнаружено стирание: {total_erasure} элементов. "
                    f"Выберите ЛАСТИК в Krita и нажмите «Продолжить»"
                )
                if not _wait_for_continue(erasure_msg):
                    return

                with lock:
                    state.add_log(
                        f"Стирание: paths={er_info['paths']}, fills={er_info['fills']}"
                    )

                # Рисуем заливки стирания (горизонтальные линии — ластик сотрёт)
                for contour in erasure_fills:
                    if should_stop_drawing():
                        return
                    if not _draw_contour_fill(contour, to_screen, step_duration):
                        with lock:
                            state.add_log("Стирание остановлено.")
                        return

                # Рисуем пути стирания
                if not _draw_paths(erasure_paths, to_screen, step_duration):
                    with lock:
                        state.add_log("Стирание остановлено.")
                    return

                with lock:
                    state.add_log("✓ Стирание завершено.")

        completed = True
        with lock:
            state.add_log("✅ Перенос полностью завершён.")

    except Exception as ex:
        with lock:
            state.add_log(f"Ошибка мыши: {ex}")
        pyautogui.mouseUp(button=state.draw_button)
    finally:
        with lock:
            if completed and accepted_gray is not None:
                state.base_gray = accepted_gray.copy()
                state.base_corners = corners.copy() if corners is not None else None
            state.current_drawing_color = None
            state.is_drawing = False
            state.transfer_confirmed = False
            state.waiting_for_user = False
            state.color_continue_msg = None
            state.color_continue_event.set()  # разблокировать если ждёт
            state.pending_mask = None
            state.pending_preview = None
            state.pending_info = None
            state.pending_gray = None
            state.pending_color = None
            state.erasure_mask = None
            state.new_change_detected = False


def collect_stable_frame(cap, do_flip, corners, kernel):
    prev_white_count = -1
    stable_streak = 0
    max_stabilization_frames = 30
    stable_streak_required = 5
    clean_frame = None
    clean_gray = None
    clean_corners = corners
    clean_binary = None
    diff_pixels = 0

    for f_idx in range(max_stabilization_frames):
        if cap is None or not cap.isOpened():
            break

        ret_f, tmp_frame = cap.read()
        if not ret_f or tmp_frame is None:
            time.sleep(0.01)
            continue

        if do_flip:
            tmp_frame = cv2.flip(tmp_frame, 1)

        current_corners, _ = detect_paper_corners(tmp_frame)
        if current_corners is None:
            current_corners = clean_corners
        if current_corners is None:
            break

        _, gray_t, binary_t = warp_and_threshold(tmp_frame, current_corners, state.adaptive_block, state.adaptive_c)
        binary_t = cv2.morphologyEx(binary_t, cv2.MORPH_CLOSE, kernel)
        white_count = cv2.countNonZero(binary_t)

        if prev_white_count != -1:
            diff_pixels = abs(white_count - prev_white_count)
            if diff_pixels < 300:
                stable_streak += 1
            else:
                stable_streak = 0
        else:
            diff_pixels = 0

        prev_white_count = white_count
        clean_frame = tmp_frame
        clean_gray = gray_t.copy()
        clean_corners = current_corners
        clean_binary = binary_t.copy()

        frame_debug_t = tmp_frame.copy()
        cv2.polylines(frame_debug_t, [np.int32(current_corners)], True, (0, 255, 0), 2)
        cv2.putText(frame_debug_t, "STABILIZATION...", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        with lock:
            state.debug_frame = frame_debug_t.copy()
            state.debug_binary = binary_t.copy()

        if stable_streak >= stable_streak_required:
            with lock:
                state.add_log(f"Кадр стабилизирован: белых пикселей={white_count}, diff={diff_pixels}")
            break

        time.sleep(0.03)

    # Also get color warped from the clean frame for color detection
    clean_color = None
    if clean_frame is not None and clean_corners is not None:
        pts1 = np.float32(clean_corners)
        pts2 = np.float32([[0, 0], [TARGET_W, 0], [TARGET_W, TARGET_H], [0, TARGET_H]])
        M = cv2.getPerspectiveTransform(pts1, pts2)
        clean_color = cv2.warpPerspective(clean_frame, M, (TARGET_W, TARGET_H))

    return {
        "frame": clean_frame,
        "gray": clean_gray,
        "color": clean_color,
        "corners": clean_corners,
        "binary": clean_binary,
        "diff_pixels": diff_pixels,
        "white_count": prev_white_count,
    }


def reset_preview_state():
    state.pending_mask = None
    state.pending_preview = None
    state.pending_info = None
    state.pending_gray = None
    state.pending_color = None
    state.erasure_mask = None
    state.detected_colors = []
    state.new_change_detected = False
    state.transfer_confirmed = False
    state.color_continue_event.set()  # разблокировать если ждёт
    state.waiting_for_user = False
    state.color_continue_msg = None


def process_new_change(mask, gray_warped, preview=None, color_warped=None):
    paths, fills, debug_info = extract_diff_strokes(mask, state.edge_margin, state.min_component_area)
    if preview is None:
        preview = build_diff_preview(mask, paths, fills, debug_info)

    # Определяем ВСЕ цвета для UI списка (по реальным пикселям)
    detected = []
    if color_warped is not None:
        detected = detect_all_colors(mask, color_warped, state.edge_margin, state.min_component_area)
        # Фильтруем исключённые — передаём в UI все, но запоминаем исключённые
        detected_for_state = [d for d in detected if d["id"] not in state.excluded_colors]
    else:
        detected_for_state = []

    with lock:
        state.pending_mask = mask.copy()
        state.pending_preview = preview
        state.pending_info = debug_info
        state.pending_gray = gray_warped.copy()
        state.pending_color = color_warped.copy() if color_warped is not None else None
        state.detected_colors = detected_for_state
        state.new_change_detected = True
        state.transfer_confirmed = False
        state.add_log(
            f"Обнаружено: px={debug_info['white_pixels']}, "
            f"paths={debug_info['paths']}, fills={debug_info['fills']}, "
            f"цвета={len(detected_for_state)}."
        )


def update_hand_state(paper_found, binary=None):
    white_ratio = 0.0
    if binary is not None:
        white_ratio = cv2.countNonZero(binary) / max(binary.shape[0] * binary.shape[1], 1)

    if paper_found:
        state.paper_stable_frames += 1
        state.paper_lost_frames = 0
        if white_ratio > 0.32:
            if not state.hand_present:
                state.add_log("Лист перекрыт рукой или тенью. Ожидание освобождения.")
            state.hand_present = True
        elif state.paper_stable_frames >= state.REQUIRED_STABLE_FRAMES:
            if state.hand_present:
                state.add_log("Лист бумаги стабилизирован. Рука убрана.")
            state.hand_present = False
    else:
        state.paper_lost_frames += 1
        state.paper_stable_frames = 0
        if state.paper_lost_frames >= state.REQUIRED_LOST_FRAMES:
            if not state.hand_present:
                state.add_log("Лист перекрыт. Ожидание окончания рисования...")
            state.hand_present = True


def process_frame(frame, do_flip):
    if do_flip:
        frame = cv2.flip(frame, 1)

    corners, metrics = detect_paper_corners(frame)
    frame_debug = frame.copy()
    binary_debug = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)

    with lock:
        state.paper_detected = corners is not None
        state.paper_corners = corners
        state.paper_metrics = metrics
        if corners is not None:
            state.last_detected_time = time.time()

    if corners is None:
        update_hand_state(False)
        cv2.putText(frame_debug, "A4 NOT FOUND", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(binary_debug, "NO PAPER", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 127, 2)
        with lock:
            state.debug_frame = frame_debug.copy()
            state.debug_binary = binary_debug.copy()
        return

    warped, gray_warped, binary = warp_and_threshold(frame, corners, state.adaptive_block, state.adaptive_c)
    binary_debug = binary.copy()
    update_hand_state(True, binary)

    cv2.polylines(frame_debug, [np.int32(corners)], True, (0, 255, 0), 2)

    if state.hand_present:
        cv2.putText(binary_debug, "WAIT: HAND / SHADOW", (45, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 127, 2)
        cv2.putText(frame_debug, "HAND DETECTED", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        cv2.putText(frame_debug, "PAPER READY", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    if state.calibration_done and state.armed and not state.paused and not state.is_drawing:
        # Авто-подтверждение: если auto_draw включен, пропускаем предпросмотр
        if state.auto_draw and state.pending_mask is not None and not state.transfer_confirmed:
            with lock:
                state.transfer_confirmed = True
                state.is_drawing = True
            rect = state.screen_rect
            mask = state.pending_mask.copy()
            accepted_gray = state.pending_gray.copy() if state.pending_gray is not None else None
            cur_corners = corners.copy() if corners is not None else None
            cur_color = state.pending_color.copy() if state.pending_color is not None else None
            cur_erasure = state.erasure_mask.copy() if state.erasure_mask is not None else None
            draw_thread = threading.Thread(
                target=drawing_thread_worker,
                args=(mask, rect, TARGET_W, TARGET_H, accepted_gray, cur_corners, cur_color, cur_erasure),
                daemon=True,
            )
            draw_thread.start()
        elif state.pending_mask is not None and not state.transfer_confirmed:
            cv2.putText(frame_debug, "PREVIEW: CONFIRM TRANSFER", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        elif state.last_hand_state and not state.hand_present:
            # --- FIX: перекалибровка базы при сдвиге бумаги ---
            # Если углы бумаги сильно сместились — обновляем базу
            if state.base_gray is not None and state.base_corners is not None:
                corner_drift = np.linalg.norm(corners - state.base_corners)
                if corner_drift > 30:
                    with lock:
                        state.base_gray = None
                        state.base_corners = None
                        state.base_history.clear()
                        state.add_log(f"Бумага сдвинулась ({corner_drift:.0f}px). Перекалибровка базы.")

            if state.base_gray is not None:
                # Re-warp base with CURRENT corners so both images align
                h, w = state.base_gray.shape[:2]
                if h != TARGET_H or w != TARGET_W:
                    base_warped = cv2.resize(state.base_gray, (TARGET_W, TARGET_H))
                else:
                    base_warped = state.base_gray

                stable_gray = None
                stable_color = None
                if state.synthetic_mode:
                    stable_gray = gray_warped.copy()
                    stable_color = warped.copy()  # цветной warped
                    # Калибровка белого и для синтетического режима
                    paper_mask = binary > 0
                    if np.count_nonzero(paper_mask) > 200:
                        paper_bgr = stable_color[paper_mask].mean(axis=0).astype(np.float64)
                        gains = np.clip(255.0 / np.maximum(paper_bgr, 1.0), 0.8, 1.2).astype(np.float32)
                        state.white_balance_gains = gains
                        stable_color = np.clip(
                            stable_color.astype(np.float32) * gains[np.newaxis, np.newaxis, :],
                            0, 255
                        ).astype(np.uint8)
                elif state.cap is not None and state.cap.isOpened():
                    stable = collect_stable_frame(state.cap, do_flip, corners, np.ones((3, 3), np.uint8))
                    stable_gray = stable["gray"]
                    stable_color = stable.get("color")

                # === НЕПРЕРЫВНАЯ КАЛИБРОВКА БЕЛОГО ===
                # Берём средний цвет пикселей бумаги (binary > 0) из текущего кадра.
                # Вычисляем gains чтобы сдвинуть этот средний к чистому белому (255,255,255).
                # Ограничиваем усиление до 1.2 чтобы не выжигать полутона.
                if stable_color is not None:
                    paper_mask = binary > 0
                    paper_pixel_count = np.count_nonzero(paper_mask)
                    if paper_pixel_count > 200:
                        paper_bgr = stable_color[paper_mask].mean(axis=0).astype(np.float64)
                        # gains: каждый канал → 255 / среднее (clamped 0.8..1.2)
                        gains = np.clip(255.0 / np.maximum(paper_bgr, 1.0), 0.8, 1.2).astype(np.float32)
                        state.white_balance_gains = gains
                        # Применяем к stable_color
                        stable_color = np.clip(
                            stable_color.astype(np.float32) * gains[np.newaxis, np.newaxis, :],
                            0, 255
                        ).astype(np.uint8)

                if stable_gray is not None:
                    # Разделяем на ДОБАВЛЕНИЕ (новые чернила) и УДАЛЕНИЕ (стирание)
                    diff_mask = make_diff_mask(base_warped, stable_gray, state.diff_threshold, state.edge_margin)
                    add_mask, remove_mask = make_diff_masks(base_warped, stable_gray, state.diff_threshold, state.edge_margin)
                    # >>> ОЧИСТКА: убираем шум освещения (огромные компоненты = бумага) <<<
                    add_mask = clean_ink_mask(add_mask, stable_color)
                    paths, fills, debug_info = extract_diff_strokes(
                        add_mask, state.edge_margin, state.min_component_area
                    )
                    binary_debug = add_mask.copy()
                    has_addition = debug_info["white_pixels"] > 5
                    has_removal = cv2.countNonZero(remove_mask) > 10
                    if has_addition or has_removal:
                        preview = build_diff_preview(add_mask, paths, fills, debug_info)
                        # Сохраняем маску стирания для worker'а
                        state.erasure_mask = remove_mask.copy() if has_removal else None
                        process_new_change(add_mask, stable_gray, preview=preview, color_warped=stable_color)
                    else:
                        with lock:
                            state.add_log("Новых изменений нет.")
            else:
                with lock:
                    state.add_log("Базовый шаблон ещё не собран.")
        elif state.base_gray is None:
            # Store UNWARPED grayscale so we can re-warp with future corners
            gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            state.base_history.append((gray_full.copy(), corners.copy()))
            if len(state.base_history) >= state.base_history_max:
                # Use the average of unwarped grays
                avg_gray = np.zeros_like(state.base_history[0][0], dtype=np.float32)
                avg_corners = np.zeros_like(state.base_history[0][1], dtype=np.float32)
                for hist_gray, hist_corners in state.base_history:
                    avg_gray += hist_gray.astype(np.float32)
                    avg_corners += hist_corners.astype(np.float32)
                avg_gray /= len(state.base_history)
                avg_corners /= len(state.base_history)
                state.base_gray = avg_gray.astype(np.uint8)
                state.base_corners = avg_corners.astype(np.float32)
                state.base_binary = state.base_gray
                state.base_history.clear()
                with lock:
                    state.add_log(f"Базовый шаблон усреднён из {state.base_history_max} кадров.")
            else:
                with lock:
                    state.add_log(f"Сбор базового шаблона: {len(state.base_history)}/{state.base_history_max} кадров")

    if state.pending_preview is not None and state.new_change_detected:
        binary_debug = state.pending_preview.copy()
    else:
        binary_debug = binary.copy()

    status_text = "MODE: PAUSED" if state.paused else ("MODE: ARMED" if state.armed else "MODE: PREVIEW")
    cv2.putText(frame_debug, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame_debug, f"Stable: {state.paper_stable_frames} | Lost: {state.paper_lost_frames}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    with lock:
        state.debug_frame = frame_debug.copy()
        state.debug_binary = binary_debug.copy()
        state.last_hand_state = state.hand_present


def tracker_worker():
    print("Поток трекера LUMENTRACE запущен.")
    kernel = np.ones((3, 3), np.uint8)

    while state.running:
        try:
            frame = None
            do_flip = False

            with lock:
                do_flip = state.flip_image
                if state.synthetic_mode:
                    state.synthetic_step += 1
                    frame = make_synthetic_frame(state.synthetic_step)
                elif state.cap is not None and state.cap.isOpened():
                    _, frame = state.cap.read()

            if frame is None:
                time.sleep(0.01)
                continue

            process_frame(frame, do_flip)

        except Exception as e:
            print(f"Критическая ошибка в цикле потока трекера: {e}")
            traceback.print_exc()

        time.sleep(0.03)


class SelectionOverlay:
    def __init__(self, parent_callback, aspect_ratio=A4_RATIO):
        print("Инициализация оверлея выбора области...")
        self.parent_callback = parent_callback
        self.aspect_ratio = aspect_ratio
        self.root = tk.Toplevel()
        self.root.overrideredirect(True)
        self.screen_w = self.root.winfo_screenwidth()
        self.screen_h = self.root.winfo_screenheight()
        self.root.geometry(f"{self.screen_w}x{self.screen_h}+0+0")
        self.root.attributes("-alpha", 0.35)
        self.root.attributes("-topmost", True)
        self.root.config(bg="#0b0f19")

        self.canvas = tk.Canvas(self.root, bg="#0b0f19", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(
            self.screen_w // 2,
            80,
            text="LUMENTRACE: ВЫБЕРИТЕ РАБОЧУЮ ОБЛАСТЬ В KRITA\nЗажмите левую кнопку мыши и растяните рамку A4",
            fill="#ffffff",
            font=("Segoe UI", 20, "bold"),
            justify="center",
        )

        self.rect_id = None
        self.start_x = None
        self.start_y = None
        self.end_x = None
        self.end_y = None

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        print("Оверлей успешно отображен")

    def on_press(self, event):
        self.start_x = event.x
        self.start_y = event.y
        if self.rect_id:
            self.canvas.delete(self.rect_id)
        self.rect_id = self.canvas.create_rectangle(
            self.start_x, self.start_y, self.start_x, self.start_y, outline="#38bdf8", width=3
        )

    def on_drag(self, event):
        if self.start_x is None:
            return
        cur_x = event.x
        dx = cur_x - self.start_x
        dy = int(abs(dx) / self.aspect_ratio)
        if event.y < self.start_y:
            cur_y = self.start_y - dy
        else:
            cur_y = self.start_y + dy

        self.end_x = cur_x
        self.end_y = cur_y
        self.canvas.coords(self.rect_id, self.start_x, self.start_y, self.end_x, self.end_y)

    def on_release(self, event):
        if self.start_x is None or self.end_x is None:
            return

        x1, x2 = min(self.start_x, self.end_x), max(self.start_x, self.end_x)
        y1, y2 = min(self.start_y, self.end_y), max(self.start_y, self.end_y)

        if x2 - x1 < 80 or y2 - y1 < 80:
            self.root.destroy()
            return

        self.canvas.itemconfig(self.rect_id, outline="#10b981", width=4)
        self.canvas.create_text(
            self.screen_w // 2,
            self.screen_h // 2,
            text="ОБЛАСТЬ ЗАФИКСИРОВАНА\nТеперь подтвердите предпросмотр нового изменения перед переносом.",
            fill="#10b981",
            font=("Segoe UI", 24, "bold"),
            justify="center",
        )
        self.root.after(1600, lambda: self.close_overlay(x1, y1, x2, y2))

    def close_overlay(self, x1, y1, x2, y2):
        try:
            self.root.destroy()
            self.parent_callback(x1, y1, x2, y2)
        except Exception as e:
            print(f"Ошибка при закрытии оверлея: {e}")
            traceback.print_exc()


class MainWindow:
    def __init__(self):
        print("Инициализация главного окна LUMENTRACE...")
        self.root = tk.Tk()
        self.root.title(f"{APP_NAME} — {APP_SUBTITLE}")
        self.root.geometry("940x700")
        self.root.configure(bg="#0f172a")
        self.root.resizable(False, False)

        self.start_press_time = None

        self._configure_style()
        self._build_header()
        self._build_controls()
        self._build_preview_area()
        self._build_status()
        self._build_logs()

        self.start_time = time.time()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.bind("<Escape>", lambda e: self.toggle_pause())
        self.update_ui()
        print("Главное окно LUMENTRACE успешно создано")

    def _configure_style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 10, "bold"), background="#2563eb", foreground="#ffffff")
        style.map("TButton", background=[("active", "#38bdf8"), ("disabled", "#475569")])
        style.configure("TCombobox", font=("Segoe UI", 10))
        style.configure("TLabel", background="#0f172a", foreground="#e5e7eb")

    def _build_header(self):
        header = tk.Frame(self.root, bg="#0f172a")
        header.pack(fill="x", padx=18, pady=(14, 8))

        tk.Label(
            header,
            text=APP_NAME,
            font=("Segoe UI", 24, "bold"),
            bg="#0f172a",
            fg="#38bdf8",
            anchor="w",
        ).pack(side="left")

        tk.Label(
            header,
            text=APP_SUBTITLE,
            font=("Segoe UI", 10),
            bg="#0f172a",
            fg="#94a3b8",
            anchor="w",
        ).pack(side="left", padx=14, pady=(8, 0))

    def _build_controls(self):
        controls = tk.Frame(self.root, bg="#111827")
        controls.pack(fill="x", padx=18, pady=8)

        controls_row_1 = tk.Frame(controls, bg="#111827")
        controls_row_1.pack(fill="x", pady=(0, 6))
        controls_row_2 = tk.Frame(controls, bg="#111827")
        controls_row_2.pack(fill="x", pady=(0, 0))

        cam_label = tk.Label(controls_row_1, text="Источник:", font=("Segoe UI", 10), bg="#111827", fg="#cbd5e1")
        cam_label.pack(side="left", padx=(0, 6))

        self.cam_list = get_available_cameras()
        self.cam_combo_values = [f"Камера {idx}" for idx in self.cam_list]
        self.camera_combo = ttk.Combobox(controls_row_1, values=self.cam_combo_values, state="readonly", width=13)
        self.camera_combo.set(self.cam_combo_values[0])
        self.camera_combo.pack(side="left", padx=4)
        self.camera_combo.bind("<<ComboboxSelected>>", self.on_camera_select)

        self.demo_btn = tk.Button(
            controls_row_1,
            text="ДЕМО БЕЗ КАМЕРЫ",
            bg="#334155",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            command=self.toggle_demo_mode,
        )
        self.demo_btn.pack(side="left", padx=6)

        self.calibrate_btn = tk.Button(
            controls_row_1,
            text="КАЛИБРОВАТЬ A4",
            bg="#0f766e",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            command=self.calibrate_paper,
            state="disabled",
        )
        self.calibrate_btn.pack(side="left", padx=6)

        self.pause_btn = tk.Button(
            controls_row_1,
            text="ПАУЗА",
            bg="#b45309",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            command=self.toggle_pause,
            state="disabled",
        )
        self.pause_btn.pack(side="left", padx=6)

        self.clear_btn = tk.Button(
            controls_row_1,
            text="СБРОСИТЬ ПРЕДПРОСМОТР",
            bg="#475569",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            command=self.clear_preview,
            state="disabled",
        )
        self.clear_btn.pack(side="left", padx=6)

        self.confirm_btn = tk.Button(
            controls_row_2,
            text="ПРИМЕНИТЬ НОВОЕ",
            bg="#16a34a",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            command=self.confirm_pending_transfer,
            state="disabled",
        )
        self.confirm_btn.pack(side="left", padx=6)

        self.continue_btn = tk.Button(
            controls_row_2,
            text="ПРОДОЛЖИТЬ ПЕРЕНОС",
            bg="#7c3aed",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            command=self.continue_transfer,
            state="disabled",
        )
        self.continue_btn.pack(side="left", padx=6)

        self.start_btn = tk.Button(
            controls_row_2,
            text="ЗАЖАТЬ ДЛЯ ЗАПУСКА",
            bg="#1d4ed8",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            state="disabled",
        )
        self.start_btn.pack(side="right", padx=0)
        self.start_btn.bind("<ButtonPress-1>", self.on_start_press)
        self.start_btn.bind("<ButtonRelease-1>", self.on_start_release)
        self.start_btn.bind("<Leave>", self.on_start_leave)

    def _build_preview_area(self):
        preview_frame = tk.Frame(self.root, bg="#0f172a")
        preview_frame.pack(fill="both", expand=True, padx=18, pady=8)

        left_panel = tk.Frame(preview_frame, bg="#0f172a")
        left_panel.pack(side="left", fill="both", expand=True, padx=(0, 8))

        right_panel = tk.Frame(preview_frame, bg="#0f172a")
        right_panel.pack(side="left", fill="both", expand=True, padx=(8, 0))

        tk.Label(left_panel, text="КАЛИБРОВКА ЛИСТА", font=("Segoe UI", 10, "bold"), bg="#0f172a", fg="#38bdf8").pack(anchor="w")
        self.video_canvas = tk.Canvas(left_panel, width=430, height=300, bg="#020617", highlightthickness=1, highlightbackground="#1e293b")
        self.video_canvas.pack(fill="both", expand=True, pady=(4, 0))

        tk.Label(right_panel, text="ПРЕДПРОСМОТР ТОЛЬКО НОВОГО", font=("Segoe UI", 10, "bold"), bg="#0f172a", fg="#38bdf8").pack(anchor="w")
        self.mask_canvas = tk.Canvas(right_panel, width=430, height=300, bg="#020617", highlightthickness=1, highlightbackground="#1e293b")
        self.mask_canvas.pack(fill="both", expand=True, pady=(4, 0))

    def _build_status(self):
        self.status_label = tk.Label(
            self.root,
            text="Подключите камеру, откалибруйте A4, затем проверьте предпросмотр перед переносом.",
            font=("Segoe UI", 10),
            bg="#1e293b",
            fg="#cbd5e1",
            pady=10,
            padx=18,
            anchor="w",
            justify="left",
        )
        self.status_label.pack(fill="x", padx=18, pady=8)

        self.speed_var = tk.DoubleVar(value=0.8)
        speed_frame = tk.Frame(self.root, bg="#111827")
        speed_frame.pack(fill="x", padx=18, pady=(0, 8))
        tk.Label(speed_frame, text="Скорость штриха Krita:", font=("Segoe UI", 10), bg="#111827", fg="#cbd5e1").pack(side="left", padx=18)
        slider = tk.Scale(
            speed_frame,
            from_=0.2,
            to=3.0,
            resolution=0.1,
            orient="horizontal",
            variable=self.speed_var,
            bg="#111827",
            fg="#ffffff",
            troughcolor="#334155",
            highlightthickness=0,
            command=self.on_speed_change,
        )
        slider.pack(side="left", fill="x", expand=True, padx=(8, 18))
        self.speed_label = tk.Label(speed_frame, text="0.8 мс/точка", font=("Segoe UI", 10), bg="#111827", fg="#93c5fd")
        self.speed_label.pack(side="left", padx=(0, 18))

    def _build_logs(self):
        log_frame = tk.Frame(self.root, bg="#0f172a")
        log_frame.pack(fill="x", padx=18, pady=(0, 12))

        tk.Label(log_frame, text="ЛОГ РАБОТЫ СИСТЕМЫ", font=("Segoe UI", 9, "bold"), bg="#0f172a", fg="#38bdf8", anchor="w").pack(fill="x")
        self.log_text = tk.Text(
            log_frame,
            height=4,
            bg="#020617",
            fg="#86efac",
            font=("Consolas", 9),
            wrap="word",
            state="disabled",
            highlightthickness=1,
            highlightbackground="#1e293b",
        )
        self.log_text.pack(fill="x", pady=(4, 0))

    def init_camera(self, index):
        print(f"Инициализация камеры с индексом {index}...")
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

    def on_camera_select(self, event):
        selection_idx = self.camera_combo.current()
        new_cam_idx = self.cam_list[selection_idx]
        print(f"Переключение на веб-камеру с индексом: {new_cam_idx}")
        self.init_camera(new_cam_idx)
        self.start_time = time.time()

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
                self.init_camera(state.camera_index)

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

    def confirm_pending_transfer(self):
        with lock:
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
            state.color_continue_event.clear()
            state.add_log("Перенос подтверждён пользователем.")

        draw_thread = threading.Thread(
            target=drawing_thread_worker,
            args=(mask, rect, TARGET_W, TARGET_H, accepted_gray, None, cur_color, cur_erasure),
            daemon=True,
        )
        draw_thread.start()

    def continue_transfer(self):
        with lock:
            if not state.waiting_for_user:
                state.add_log("Сейчас не требуется подтверждение переноса.")
                return
            state.color_continue_event.set()
            state.color_continue_msg = None
            state.waiting_for_user = False
            state.request_focus = False
            state.add_log("Подтверждение переноса получено — продолжаю.")

    def on_start_press(self, event):
        if not state.paper_detected or not state.calibration_done or state.paused:
            return
        self.start_press_time = time.time()
        self.start_btn.config(text="ОТПУСТИТЕ ДЛЯ ЗАПУСКА", bg="#0f766e")

    def on_start_release(self, event):
        if self.start_press_time is None:
            return
        elapsed = time.time() - self.start_press_time
        self.start_press_time = None
        self.start_btn.config(text="ЗАЖАТЬ ДЛЯ ЗАПУСКА", bg="#1d4ed8")
        if elapsed < 0.8:
            state.add_log("Запуск отменён: удерживайте кнопку не менее 0.8 сек для защиты от случайного жеста.")
            return
        self.start_emulation()

    def on_start_leave(self, event):
        if self.start_press_time is not None and time.time() - self.start_press_time < 0.8:
            self.start_press_time = None
            self.start_btn.config(text="ЗАЖАТЬ ДЛЯ ЗАПУСКА", bg="#1d4ed8")

    def start_emulation(self):
        print("Нажата защищённая кнопка запуска. Оверлей выбора области...")

        def on_overlay_complete(x1, y1, x2, y2):
            with lock:
                state.screen_rect = (x1, y1, x2, y2)
                state.armed = True
                state.paused = False
                state.transfer_confirmed = False
                reset_preview_state()
                state.add_log(f"Рабочая область зафиксирована: {state.screen_rect}")
            print("Окно оставлено видимым. Переключитесь в Krita.")

        SelectionOverlay(on_overlay_complete)

    def on_speed_change(self, value):
        with lock:
            state.draw_step_ms = float(value)
        self.speed_label.config(text=f"{float(value):.1f} мс/точка")

    def update_ui(self):
        try:
            new_logs = []
            with lock:
                if state.logs:
                    new_logs = list(state.logs)
                    state.logs.clear()
            if new_logs:
                self.log_text.config(state="normal")
                for log in new_logs:
                    self.log_text.insert(tk.END, log + "\n")
                self.log_text.config(state="disabled")
                self.log_text.see(tk.END)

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
            waiting_for_user = False
            new_detected = False
            pending_info = None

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
                waiting_for_user = state.waiting_for_user
                new_detected = state.new_change_detected
                pending_info = state.pending_info

            self._render_canvas(self.video_canvas, frame, "Ожидание камеры / демо")
            if pending_preview is not None and new_detected:
                self._render_canvas(self.mask_canvas, pending_preview, "Предпросмотр нового изменения")
            else:
                self._render_canvas(self.mask_canvas, binary, "Предпросмотр: здесь появится только новое")

            self.calibrate_btn.config(state="normal" if paper_found and not calibration_done else "disabled")
            self.pause_btn.config(state="normal" if armed else "disabled")
            self.pause_btn.config(text="ПРОДОЛЖИТЬ" if paused else "ПАУЗА")
            self.clear_btn.config(state="normal" if pending and not waiting_for_user else "disabled")
            self.confirm_btn.config(state="normal" if pending and not paused and not is_drawing and not waiting_for_user else "disabled")
            self.continue_btn.config(state="normal" if waiting_for_user else "disabled")
            self.start_btn.config(state="normal" if paper_found and calibration_done and not paused else "disabled")

            status_parts = []
            if paper_found and metrics:
                status_parts.append(
                    f"A4: масштаб {metrics.get('area_ratio', 0):.2f}, "
                    f"поворот {metrics.get('rotation', 0):.1f}°, "
                    f"перспектива {metrics.get('perspective_error', 0):.3f}"
                )
            else:
                status_parts.append("A4: не найден — поместите белый лист на контрастный стол")

            if calibration_done:
                status_parts.append("Калибровка: OK")
            else:
                status_parts.append("Калибровка: требуется")

            if armed:
                status_parts.append("Рабочая область: выбрана" if state.screen_rect else "Рабочая область: не выбрана")
            if paused:
                status_parts.append("Пауза: включена")
            if waiting_for_user:
                with lock:
                    msg = state.color_continue_msg
                status_parts.append(msg or "Ожидание подтверждения переноса")
                status_parts.append("Нажмите «ПРОДОЛЖИТЬ ПЕРЕНОС», чтобы разрешить движение мыши")
            elif pending and pending_info:
                status_parts.append(
                    f"Новое изменение: обнаружено, px={pending_info.get('white_pixels', 0)}, "
                    f"качество={pending_info.get('quality', '')}"
                )
                status_parts.append("Курсор ещё не двигался — нажмите «ПРИМЕНИТЬ НОВОЕ» для переноса")
            elif is_drawing:
                status_parts.append("Перенос выполняется")
            else:
                status_parts.append("Новое изменение: пока не обнаружено")

            if pending and pending_info and pending_info.get("confidence", 0) < 60:
                status_parts.append("Контроль качества: слабый участок — проверьте свет и контраст")
            else:
                status_parts.append("Контроль качества: уверенный перенос / пропусков не заявлено")

            self.status_label.config(text="  •  ".join(status_parts), fg="#e5e7eb")

        except Exception as e:
            print(f"Исключение в update_ui: {e}")
            traceback.print_exc()

        self.root.after(33, self.update_ui)

    def _render_canvas(self, canvas, frame, placeholder):
        if frame is None:
            canvas.delete("all")
            canvas.create_text(
                canvas.winfo_width() // 2,
                canvas.winfo_height() // 2,
                text=placeholder,
                fill="#64748b",
                font=("Segoe UI", 12),
                justify="center",
            )
            return

        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        frame_resized = cv2.resize(frame, (canvas.winfo_width() or 320, canvas.winfo_height() or 240))
        cv_img = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(cv_img)
        img_tk = ImageTk.PhotoImage(image=pil_img)
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=img_tk)
        canvas.image = img_tk

    def on_close(self):
        print("Главное окно закрыто пользователем. Очистка ресурсов...")
        with lock:
            state.running = False
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    try:
        thread = threading.Thread(target=tracker_worker, daemon=True)
        thread.start()

        app = MainWindow()
        app.run()
    except Exception as e:
        print(f"Критическая ошибка в главном потоке: {e}")
        traceback.print_exc()

    state.running = False
    with lock:
        if state.cap is not None:
            state.cap.release()
    cv2.destroyAllWindows()
    print("Приложение завершило работу.")


if __name__ == "__main__":
    main()
