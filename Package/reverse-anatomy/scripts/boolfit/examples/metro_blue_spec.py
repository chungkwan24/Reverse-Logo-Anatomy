# Blue M: one symmetric stroke. Left half written by hand, right half mirrored (x = 223).
AXIS = 223.0
PRIMS = {
 "LegO_L": ("c", 371.0, 169.0, 299.9),   # leg outer edge (keep inside)
 "LegI_L": ("c", 416.2, 123.4, 307.9),   # leg inner edge (lobe hole side)
 "Cap_L": ("c", 113.6, 205.0, 74.0),   # round top of the lobe
 "ArmA_L": ("c", 14.0, 421.4, 309.2),   # arm outer edge, lobe top to the crossing
 "Shoulder_L": ("c", 230.0, 330.0, 220.0),   # keeps the arm off the lobe corner
 "ArmB_L": ("c", 100.0, 335.0, 185.0),   # arm inner edge (hole's right side)
 "Hole_L": ("c", 148.4, 270.0, 94.3),   # bounds the lobe hole at the top
 "Foot_L": ("h", 112.6, 319.5, -19.6),   # foot cut: straight line, keep above
 "LoopO_L": ("c", 173.8, 289.5, 102.5),   # loop outer: vesica of two mirrored circles ...
 "LoopOB": ("c", 223.1, 240.2, 64.4),   # ... rounded at the bottom
 "LoopI_L": ("c", 171.8, 275.2, 75.5),   # loop hole: vesica ...
 "LoopIB": ("c", 223.1, 244.0, 29.0),   # ... rounded at the bottom
}
FIX = set()
def program(S, U, I, D):
    solid = lambda s: I(I(S("LegO" + s), U(S("Cap" + s), I(S("ArmA" + s), S("Shoulder" + s)))), S("Foot" + s))
    hole = lambda s: I(I(S("LegI" + s), S("ArmB" + s)), S("Hole" + s))
    body = D(D(U(solid("_L"), solid("_R")), hole("_L")), hole("_R"))
    vesica = lambda a, b: I(I(S(a + "_L"), S(a + "_R")), S(b))   # two mirrored circles, rounded at the bottom
    loop = D(vesica("LoopO", "LoopOB"), vesica("LoopI", "LoopIB"))
    return D(U(body, loop), vesica("LoopI", "LoopIB"))   # the loop hole cuts through everything
