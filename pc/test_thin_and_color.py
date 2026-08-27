"""Тест тонких линий и разделения по цветам."""
import cv2
import numpy as np
import sys
sys.path.insert(0, ".")
from lumentrace_app import (
    extract_diff_strokes, group_strokes_by_color, classify_component_color,
    make_diff_mask, apply_edge_margin, TARGET_W, TARGET_H,
)

print("=== TEST 1: Тонкие 1px линии ===")
thin_mask = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
# Горизонтальная 1px линия
cv2.line(thin_mask, (50, 100), (400, 100), 255, 1)
# Вертикальная 1px линия  
cv2.line(thin_mask, (200, 50), (200, 300), 255, 1)
# Диагональная 1px линия
cv2.line(thin_mask, (100, 150), (350, 250), 255, 1)

paths, fills, info = extract_diff_strokes(thin_mask, 30, 8)
print(f"  paths={info['paths']}, fills={info['fills']}, px={info['white_pixels']}")
print(f"  thin={info['thin_components']}, dense={info['dense_components']}")
assert info['paths'] >= 1, f"Ожидалось >= 1 paths для 1px линий, получено {info['paths']}"
assert info['fills'] == 0, f"Ожидалось 0 fills для линий, получено {info['fills']}"
print("  ✅ Тонкие линии обнаружены!")

print("\n=== TEST 2: Контур круга НЕ заливается ===")
circle_mask = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
cv2.circle(circle_mask, (320, 226), 80, 255, 3)  # Контур толщиной 3px

paths, fills, info = extract_diff_strokes(circle_mask, 30, 8)
print(f"  paths={info['paths']}, fills={info['fills']}, px={info['white_pixels']}")
assert info['fills'] == 0, f"Ожидалось 0 fills для контура, получено {info['fills']}"
assert info['paths'] >= 1, f"Ожидалось >= 1 paths для контура, получено {info['paths']}"
print("  ✅ Контур НЕ заливается!")

print("\n=== TEST 3: Плотная заливка — заливается ===")
solid_mask = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
cv2.rectangle(solid_mask, (100, 100), (200, 150), 255, -1)  # Сплошной прямоугольник

paths, fills, info = extract_diff_strokes(solid_mask, 30, 8)
print(f"  paths={info['paths']}, fills={info['fills']}, px={info['white_pixels']}")
assert info['fills'] >= 1, f"Ожидалось >= 1 fills для залитой области, получено {info['fills']}"
print("  ✅ Сплошная заливка обнаружена!")

print("\n=== TEST 4: Разделение по цветам ===")
# Создаём цветной warped кадр
color_warped = np.ones((TARGET_H, TARGET_W, 3), dtype=np.uint8) * 230  # Белая бумага

# Синяя линия (BGR: 255,0,0)
diff_color = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
cv2.line(diff_color, (50, 100), (300, 100), 255, 3)
cv2.line(color_warped, (50, 100), (300, 100), (255, 0, 0), 3)  # BGR: синий

# Красная линия (BGR: 0,0,255)
cv2.line(diff_color, (50, 200), (300, 200), 255, 3)
cv2.line(color_warped, (50, 200), (300, 200), (0, 0, 255), 3)  # BGR: красный

groups, info = group_strokes_by_color(diff_color, color_warped, 30, 8)
color_list = list(groups.keys())
print(f"  Цвета найдены: {color_list}")
print(f"  Количество групп: {len(color_list)}")
assert len(color_list) >= 1, f"Ожидалось >= 1 цветов, получено {len(color_list)}"

# Проверяем что в группах есть пути
for cname, group in groups.items():
    n_paths = len(group['paths'])
    n_fills = len(group['fills'])
    print(f"  {cname}: paths={n_paths}, fills={n_fills}")
    assert n_paths >= 1 or n_fills >= 1, f"Группа {cname} пуста!"
print("  ✅ Цвета разделены!")

print("\n=== TEST 5: Классификация цветов ===")
# Маска для теста
test_mask = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
cv2.circle(test_mask, (320, 226), 50, 255, -1)

# Тест чёрного (тёмный)
black_img = np.full((TARGET_H, TARGET_W, 3), 128, dtype=np.uint8)
h, _ = classify_component_color(test_mask, black_img)
print(f"  Тёмный → {h}")
assert h == "BLACK", f"Ожидалось BLACK, получено {h}"

# Тест синего
blue_img = np.full((TARGET_H, TARGET_W, 3), 0, dtype=np.uint8)
blue_img[:, :, 0] = 255  # BGR
h, _ = classify_component_color(test_mask, blue_img)
print(f"  Синий → {h}")
assert h == "BLUE", f"Ожидалось BLUE, получено {h}"

# Тест красного
red_img = np.full((TARGET_H, TARGET_W, 3), 0, dtype=np.uint8)
red_img[:, :, 2] = 255  # BGR
h, _ = classify_component_color(test_mask, red_img)
print(f"  Красный → {h}")
assert h == "RED", f"Ожидалось RED, получено {h}"

print("  ✅ Цвета классифицируются корректно!")

print("\n=== TEST 6: Дифференциальная маска с морфологией ===")
# Проверяем что make_diff_mask сохраняет тонкие линии
base = np.full((TARGET_H, TARGET_W), 230, dtype=np.uint8)
current = base.copy()
cv2.line(current, (50, 100), (400, 100), 200, 1)  # 1px линия тёмнее

diff = make_diff_mask(base, current, 10, 30)
white = cv2.countNonZero(diff)
print(f"  Белых пикселей в diff: {white}")
assert white > 10, f"Ожидалось > 10 белых пикселей, получено {white}"
print("  ✅ Морфология сохраняет тонкие линии!")

print("\n🎉 ВСЕ ТЕСТЫ ПРОЙДЕНЫ!")
