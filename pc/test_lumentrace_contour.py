import sys
sys.path.insert(0, r'E:\mikem\Controller\pc')
import lumentrace_app as app

# Synthetic regression: old line must be ignored, new line must be detected,
# closed contour must stay a line (fills == 0).
base_frame = app.make_synthetic_frame(120)
current_frame = app.make_synthetic_frame(160)
base_corners, _ = app.detect_paper_corners(base_frame)
current_corners, _ = app.detect_paper_corners(current_frame)
assert base_corners is not None
assert current_corners is not None

_, base_gray, _ = app.warp_and_threshold(base_frame, base_corners, app.state.adaptive_block, app.state.adaptive_c)
_, current_gray, _ = app.warp_and_threshold(current_frame, current_corners, app.state.adaptive_block, app.state.adaptive_c)
diff = app.make_diff_mask(base_gray, current_gray, app.state.diff_threshold, app.state.edge_margin)
paths, fills, info = app.extract_diff_strokes(diff, app.state.edge_margin, app.state.min_component_area)

print('diff_pixels', info['white_pixels'])
print('paths', info['paths'])
print('fills', info['fills'])
print('quality', info['quality'])
assert info['white_pixels'] > 5
assert info['paths'] > 0
assert info['fills'] == 0
