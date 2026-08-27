"""Тест: белый цвет бумаги + все оттенки похожие на белое — пропускаются."""
import cv2
import numpy as np
import sys
sys.path.insert(0, ".")
from lumentrace_app import classify_component_color, group_strokes_by_color

print("=== TEST: Белый фильтр (расширенный) ===")

# Маска для теста
test_mask = np.zeros((452, 640), dtype=np.uint8)
cv2.rectangle(test_mask, (50, 50), (590, 400), 255, -1)

# Тест 1: Чистый белый
white_img = np.full((452, 640, 3), (255, 255, 255), dtype=np.uint8)
h, _ = classify_component_color(test_mask, white_img)
print(f"  Чистый белый → {h}")
assert h == "WHITE", f"Ожидалось WHITE, получено {h}"

# Тест 2: Кремовый (бумага)
cream_img = np.full((452, 640, 3), (225, 230, 235), dtype=np.uint8)
h, _ = classify_component_color(test_mask, cream_img)
print(f"  Кремовый → {h}")
assert h == "WHITE", f"Ожидалось WHITE, получено {h}"

# Тест 3: Светло-серый
light_gray = np.full((452, 640, 3), (190, 190, 190), dtype=np.uint8)
h, _ = classify_component_color(test_mask, light_gray)
print(f"  Светло-серый → {h}")
assert h == "WHITE", f"Ожидалось WHITE, получено {h}"

# Тест 4: Бежевый (тёплый оттенок бумаги)
beige_img = np.full((452, 640, 3), (200, 215, 230), dtype=np.uint8)
h, _ = classify_component_color(test_mask, beige_img)
print(f"  Бежевый → {h}")
assert h == "WHITE", f"Ожидалось WHITE, получено {h}"

# Тест 5: Светло-жёлтый (тёплая бумага)
light_yellow = np.full((452, 640, 3), (180, 220, 240), dtype=np.uint8)
h, _ = classify_component_color(test_mask, light_yellow)
print(f"  Светло-жёлтый → {h}")
assert h == "WHITE", f"Ожидалось WHITE, получено {h}"

# Тест 6: Светло-голубой (холодная бумага)
light_blue = np.full((452, 640, 3), (240, 210, 180), dtype=np.uint8)
h, _ = classify_component_color(test_mask, light_blue)
print(f"  Светло-голубой → {h}")
assert h == "WHITE", f"Ожидалось WHITE, получено {h}"

# Тест 7: Средне-серый (тёмнее — НЕ бумага)
mid_gray = np.full((452, 640, 3), (128, 128, 128), dtype=np.uint8)
h, _ = classify_component_color(test_mask, mid_gray)
print(f"  Средне-серый → {h}")
assert h == "BLACK", f"Ожидалось BLACK, получено {h}"

# Тест 8: Синяя линия — НЕ белый
blue_img = np.full((452, 640, 3), 0, dtype=np.uint8)
blue_img[:, :, 0] = 255  # BGR: синий
h, _ = classify_component_color(test_mask, blue_img)
print(f"  Синий → {h}")
assert h == "BLUE", f"Ожидалось BLUE, получено {h}"

# Тест 9: Красная линия — НЕ белый
red_img = np.full((452, 640, 3), 0, dtype=np.uint8)
red_img[:, :, 2] = 255  # BGR: красный
h, _ = classify_component_color(test_mask, red_img)
print(f"  Красный → {h}")
assert h == "RED", f"Ожидалось RED, получено {h}"

# Тест 10: Очень светлый розовый (может быть на бумаге)
light_pink = np.full((452, 640, 3), (200, 190, 220), dtype=np.uint8)
h, _ = classify_component_color(test_mask, light_pink)
print(f"  Светло-розовый → {h}")
assert h == "WHITE", f"Ожидалось WHITE для светло-розового, получено {h}"

print("\n🎉 ВСЕ ОТТЕНКИ БУМАГИ ПРОПУСКАЮТСЯ!")

print("\n🎉 ФИЛЬТР БЕЛОГО РАБОТАЕТ!")
