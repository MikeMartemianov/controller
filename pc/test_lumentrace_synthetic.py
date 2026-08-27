import sys
sys.path.insert(0, r'E:\mikem\Controller\pc')
import lumentrace_app as app

print('import ok')
for step in [0, 80, 120, 130, 160]:
    frame = app.make_synthetic_frame(step)
    corners, metrics = app.detect_paper_corners(frame)
    print(step, corners is not None, metrics)
    if corners is not None:
        warped, gray, binary = app.warp_and_threshold(frame, corners, app.state.adaptive_block, app.state.adaptive_c)
        print('white', app.cv2.countNonZero(binary))
