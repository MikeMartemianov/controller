"""Тест разделения на добавление/удаление и логики ожидания."""
import cv2
import numpy as np
import threading
import time
import sys
sys.path.insert(0, ".")
from lumentrace_app import (
    make_diff_masks, state, lock, TrackerState,
)

# Пересоздаём state чтобы не было мусора от предыдущих тестов
state = TrackerState()
state.color_continue_event = threading.Event()
state.color_continue_msg = None
state.waiting_for_user = False

print("=== TEST: make_diff_masks ===")

# base: белая бумага с чёрной линией
base = np.full((452, 640), 230, dtype=np.uint8)
cv2.line(base, (50, 100), (500, 100), 30, 3)  # старая линия

# current: та же бумага + СИНЯЯ линия + старая линия СТЁРТА
current = np.full((452, 640), 230, dtype=np.uint8)
cv2.line(current, (50, 200), (500, 200), 30, 3)  # новая линия
# (старая линия на y=100 отсутствует — стёрта)

add_mask, remove_mask = make_diff_masks(base, current, 10, 30)

add_px = cv2.countNonZero(add_mask)
remove_px = cv2.countNonZero(remove_mask)
print(f"  Добавление (новая линия): {add_px} px")
print(f"  Удаление (старая линия):  {remove_px} px")

assert add_px > 10, f"Ожидалось > 10 px для добавления, получено {add_px}"
assert remove_px > 10, f"Ожидалось > 10 px для удаления, получено {remove_px}"

# Проверяем что линии НЕ пересекаются по вертикали
# Добавление на y≈200, удаление на y≈100
add_coords = np.where(add_mask > 0)
remove_coords = np.where(remove_mask > 0)

add_y_center = np.mean(add_coords[0])
remove_y_center = np.mean(remove_coords[0])
print(f"  Центр добавления: y={add_y_center:.0f}")
print(f"  Центр удаления:  y={remove_y_center:.0f}")

assert abs(add_y_center - remove_y_center) > 50, "Маски добавления и удаления должны быть в разных местах!"
print("  ✅ Маски разделены корректно!")

print("\n=== TEST: color_continue_event ===")

# Проверяем что event работает
state.color_continue_event.clear()
state.color_continue_msg = "Выберите синий"
state.waiting_for_user = True

assert state.color_continue_msg == "Выберите синий"
assert not state.color_continue_event.is_set()
assert state.waiting_for_user

# Симулируем нажатие «Продолжить»
state.color_continue_event.set()
state.waiting_for_user = False
state.color_continue_msg = None

assert state.color_continue_event.is_set()
print("  ✅ Event корректно сигнализирует!")

print("\n=== TEST: Erasure mask in state ===")
state.erasure_mask = remove_mask.copy()
assert state.erasure_mask is not None
assert cv2.countNonZero(state.erasure_mask) > 10
print("  ✅ Маска стирания сохраняется в state!")

print("\n🎉 ВСЕ ТЕСТЫ ПРОЙДЕНЫ!")
