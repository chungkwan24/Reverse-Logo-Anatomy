"""Replace only the historical GT05 photo pair with its printed scores."""
from pathlib import Path
import subprocess

import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
path = "docs/images/align_degraded_compare.png"
data = subprocess.check_output(["git", "show", f"9dc846f:{path}"], cwd=root)
sheet = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
assert sheet.shape == (1130, 888, 3)
panel = sheet[641:828, 13:437]
panel[:] = 255
ink = (28, 34, 44)


def label(x, y, text, size=0.45):
    cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                size, ink, 1, cv2.LINE_AA)


label(18, 31, "GT05   /   Historical IoU", 0.55)
label(18, 67, "Against")
label(165, 67, "No align")
label(302, 67, "Aligned")
for y, title, before, after in [(108, "Photo mask", "0.966", "0.965"),
                                 (151, "Clean target", "0.869", "0.949")]:
    cv2.line(panel, (18, y - 27), (403, y - 27), (230, 233, 235))
    label(18, y, title)
    label(165, y, before, 0.55)
    label(302, y, after, 0.55)

if not cv2.imwrite(str(root / path), sheet):
    raise OSError(f"Could not write {path}")
