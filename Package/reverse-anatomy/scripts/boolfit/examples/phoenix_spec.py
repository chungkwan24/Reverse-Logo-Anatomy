"""Phoenix in one big disc (scheme 2). Not symmetric, 16 circles. Run with run.py on samples/phoenix/phoenix.png.
The program is the intent: frame disc hollowed by a ring, head and beak built inside, moon crescent on top, tail slit cut out."""
AXIS = None
FIX = set()
PRIMS = {
 "D": ("c", 168.6,171.2,153.2),   # the frame: one big disc
 "Ring": ("c", 163,138,123),   # cut: hollows the disc -> outer ring + right outer wing, tips at the top
 "Inner": ("c", 165,152,118),  # body + inner wings (its lune with Ring gives both side slits)
 "Neck": ("c", 180,123,84),    # cut: inner edge of the right inner feather
 "Wing": ("c", 140,95,82),     # cut: inner edge of the left wing
 "MoonO": ("c", 142,99,75),    # moon crescent outer
 "MoonI": ("c", 160,93,74),    # moon crescent inner (cut)
 "Head": ("c", 170,140,74),    # head + neck mass
 "Front": ("c", 67,132,160),   # neck front edge
 "Back": ("c", 70,289,250),  # head back line as a big circle
 "Crown": ("c", 167,76,19),
 "BeakFill": ("c", 226,104,16), # beak tip
 "Beak": ("c", 248,124,22),    # cut under the beak
 "Swirl": ("c", 121,127,43),   # cut: hole inside the curl
 "Eye": ("c", 168,73,6),
 "TailO": ("c", 151,163,141),  # bottom slit: TailI - TailO
 "TailI": ("c", 140,182,131),
}

def program(S, U, I, D):
    """S(name) -> shape; U union, I intersect, D difference."""
    body = D(U(D(S("D"), S("Ring")), D(S("Inner"), S("Neck"))), S("Wing"))
    head = D(D(D(U(U(I(I(S("Head"), S("Front")), S("Back")), S("Crown")), I(S("BeakFill"), S("Back"))), S("Beak")), S("Swirl")), S("Eye"))
    moon = D(S("MoonO"), S("MoonI"))
    return U(D(U(body, head), D(S("TailI"), S("TailO"))), moon)

