"""Тест конфига: сохранение/загрузка исключённых цветов."""
import sys
import os
import json
sys.path.insert(0, ".")
from lumentrace_app import (
    load_config, save_config, CONFIG_FILE, DEFAULT_CONFIG,
    TrackerState, lock, state,
)

print("=== TEST: Config persistence ===")

# 1. Сохраняем конфиг с исключёнными цветами
test_config = DEFAULT_CONFIG.copy()
test_config["excluded_colors"] = ["WHITE", "CYAN", "YELLOW"]
test_config["draw_button"] = "right"
test_config["draw_speed_ms"] = 1.2
save_config(test_config)
print("  ✅ Конфиг сохранён")

# 2. Загружаем и проверяем
loaded = load_config()
assert loaded["excluded_colors"] == ["WHITE", "CYAN", "YELLOW"], f"Ожидалось ['WHITE','CYAN','YELLOW'], получено {loaded['excluded_colors']}"
assert loaded["draw_button"] == "right"
assert loaded["draw_speed_ms"] == 1.2
print("  ✅ Конфиг загружен корректно")

# 3. Проверяем что TrackerState загружает excluded_colors
test_state = TrackerState()
assert "WHITE" in test_state.excluded_colors
assert "CYAN" in test_state.excluded_colors
assert "YELLOW" in test_state.excluded_colors
assert test_state.draw_button == "right"
print("  ✅ TrackerState загружает excluded_colors из конфига")

# 4. Исключаем цвет и сохраняем
state.excluded_colors.add("BLACK")
state.config["excluded_colors"] = list(state.excluded_colors)
save_config(state.config)

# 5. Перезагружаем и проверяем
loaded2 = load_config()
assert "BLACK" in loaded2["excluded_colors"]
print("  ✅ Исключение цвета сохраняется в конфиг")

# 6. Восстанавливаем дефолтный конфиг
save_config(DEFAULT_CONFIG)
loaded3 = load_config()
assert loaded3["excluded_colors"] == []
assert loaded3["draw_button"] == "left"
print("  ✅ Дефолтный конфиг восстановлён")

# 7. Проверяем что excluded_colors фильтрует в group_strokes_by_color
import numpy as np
import cv2
from lumentrace_app import group_strokes_by_color

# Создаём тестовый diff с чёрным и синим компонентами
diff = np.zeros((452, 640), dtype=np.uint8)
cv2.line(diff, (100, 100), (400, 100), 255, 3)  # чёрный
cv2.line(diff, (100, 200), (400, 200), 255, 3)  # синий

color_img = np.full((452, 640, 3), 230, dtype=np.uint8)
cv2.line(color_img, (100, 100), (400, 100), (30, 30, 30), 3)  # чёрный BGR
cv2.line(color_img, (100, 200), (400, 200), (255, 0, 0), 3)   # синий BGR

# Без исключений — оба цвета
state.excluded_colors = set()
groups, info = group_strokes_by_color(diff, color_img, 30, 8)
colors_before = list(groups.keys())
print(f"  Без исключений: {colors_before}")
assert len(colors_before) >= 2, f"Ожидалось >= 2 цветов, получено {colors_before}"

# Исключаем синий
state.excluded_colors = {"BLUE"}
groups2, info2 = group_strokes_by_color(diff, color_img, 30, 8)
colors_after = list(groups2.keys())
print(f"  С исключением BLUE: {colors_after}")
assert "BLUE" not in colors_after, f"BLUE должен быть исключён! Получено: {colors_after}"

print("\n🎉 КОНФИГ И ИСКЛЮЧЕНИЕ ЦВЕТОВ РАБОТАЮТ!")
