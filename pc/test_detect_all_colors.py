"""Тест detect_all_colors — компонентный анализ, фильтрация шума освещения."""
import sys
sys.path.insert(0, ".")
import cv2
import numpy as np
from lumentrace_app import detect_all_colors, state

print("=== TEST: detect_all_colors (component filtering) ===")

# 1. Нормальный тест: маленькие компоненты (чернила)
diff = np.zeros((452, 640), dtype=np.uint8)
cv2.line(diff, (50, 100), (300, 100), 255, 3)
cv2.line(diff, (50, 200), (300, 200), 255, 3)

color_img = np.full((452, 640, 3), 230, dtype=np.uint8)
cv2.line(color_img, (50, 100), (300, 100), (30, 30, 30), 3)
cv2.line(color_img, (50, 200), (300, 200), (255, 0, 0), 3)

result = detect_all_colors(diff, color_img, 30, 8)
print(f"  Линии: {len(result)} групп")
assert len(result) >= 1, f"Ожидалось >= 1 групп, получено {len(result)}"
ids = [r["id"] for r in result]
assert len(ids) == len(set(ids)), f"Дубли: {ids}"
print(f"  ✅ Группы: {ids}")

# 2. КЛЮЧЕВОЙ ТЕСТ: большая компонента (шум бумаги) ДОЛЖНА быть отброшена
huge_diff = np.zeros((452, 640), dtype=np.uint8)
huge_diff[50:400, 50:590] = 255  # огромная область = шум освещения

huge_color = np.full((452, 640, 3), 220, dtype=np.uint8)  # белая бумага
huge_color[50:400, 50:590] = [210, 215, 225]  # чуть другой оттенок — paper noise

huge_result = detect_all_colors(huge_diff, huge_color, 30, 8)
print(f"  Огромная область (бумага): {len(huge_result)} групп")
assert len(huge_result) == 0, f"Большая компонента должна быть отброшена! Получено: {huge_result}"
print("  ✅ Шум освещения (большая компонента) отброшен!")

# 3. Маленькая компонента + шум бумаги — только маленькая должна остаться
mixed_diff = np.zeros((452, 640), dtype=np.uint8)
mixed_diff[50:400, 50:590] = 255  # область шума (большая)
cv2.line(mixed_diff, (40, 40), (40, 300), 255, 2)  # маленькая линия (вне edge_margin)

mixed_color = np.full((452, 640, 3), 220, dtype=np.uint8)
mixed_color[50:400, 50:590] = [210, 215, 225]
cv2.line(mixed_color, (40, 40), (40, 300), (0, 0, 200), 2)  # красная линия

mixed_result = detect_all_colors(mixed_diff, mixed_color, 30, 8)
print(f"  Смешанный: {len(mixed_result)} групп")
assert len(mixed_result) >= 1, f"Должна остаться хотя бы линия!"
# Должен быть только красный, НЕ белый/кремовый от бумаги
for r in mixed_result:
    b, g, rv = r["bgr"]
    is_paper = (b > 180 and g > 180 and rv > 180)
    assert not is_paper, f"Белый пиксель бумаги попал в результат: {r}"
print(f"  ✅ Только чернила: {[r['hex'] for r in mixed_result]}")

# 4. Пустая маска
assert detect_all_colors(np.zeros((452, 640), dtype=np.uint8), color_img, 30, 8) == []
print("  ✅ Пустая маска → []")

# 5. Нет color_warped
assert detect_all_colors(diff, None, 30, 8) == []
print("  ✅ Нет color → []")

print("\n🎉 detect_all_colors OK — бумага отфильтрована!")
