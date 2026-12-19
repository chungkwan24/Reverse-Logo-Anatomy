"""Three offset sockets in a ring. Run this file to regenerate the README input."""
from pathlib import Path

AXIS = None
ROT_SYMMETRY = (320, 320, 3)
FIX = set()
PRIMS = {
    "Rim": ("c", 320, 320, 220),
    "Bore": ("c", 320, 320, 84),
    "Seat_0": ("c", 320, 160, 48),
    "Mouth_0": ("c", 352, 100, 36),
    "Bay_0": ("c", 416, 288, 48),
}


def program(S, U, I, D):
    ring = D(S("Rim"), S("Bore"))
    for k in range(3):
        socket = U(S(f"Seat_{k}"), S(f"Mouth_{k}"))
        ring = D(ring, U(socket, S(f"Bay_{k}")))
    return ring


if __name__ == "__main__":
    import sys
    import cv2
    import numpy as np

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "Package/reverse-anatomy/scripts/boolfit"))
    import boolfit

    y, x = np.mgrid[:640, :640]
    # Give the fitter a four-pixel error on each shared radius.
    target = dict(PRIMS, Rim=("c", 320, 320, 224), Bore=("c", 320, 320, 80))
    distance = boolfit.render(sys.modules[__name__], target, x, y)
    gray = np.rint(255 * np.clip(distance + 0.5, 0, 1)).astype(np.uint8)
    if not cv2.imwrite(str(here / "images/sockets.png"), gray):
        raise OSError("Could not write sockets.png")
