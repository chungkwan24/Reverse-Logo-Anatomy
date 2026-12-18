"""GT 05 (ROT_SYMMETRY variant): 3-fold rotationally symmetric interlocking mark (5 primitives -> 11 expanded)."""
AXIS = None
ROT_SYMMETRY = (320.0, 320.0, 3)
FIX = set()
PRIMS = {
    "Frame": ("c", 320.0, 320.0, 224.0),     # shared outer bounding circle
    "Core": ("c", 320.0, 320.0, 56.0),       # shared central negative-space core
    "BladeO_0": ("c", 320.0, 216.0, 124.0),  # sector 0 outer arc (expands to _1, _2)
    "BladeI_0": ("c", 384.28, 243.4, 96.0),  # sector 0 inner cutout (expands to _1, _2)
    "Node_0": ("c", 443.36, 208.92, 24.0),   # sector 0 accent dot (expands to _1, _2)
}


def program(S, U, I, D):
    blades = None
    for k in range(3):
        b = D(I(S(f"BladeO_{k}"), S("Frame")), U(S(f"BladeI_{k}"), S("Core")))
        part = U(b, S(f"Node_{k}"))
        blades = part if blades is None else U(blades, part)
    return blades
