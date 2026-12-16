import pcbnew, sys, itertools
b = pcbnew.LoadBoard(sys.argv[1])
OX = OY = 100.0
items = []
for fp in b.GetFootprints():
    fp.BuildCourtyardCaches()
    lyr = pcbnew.B_CrtYd if fp.IsFlipped() else pcbnew.F_CrtYd
    c = fp.GetCourtyard(lyr)
    if not c.OutlineCount():
        continue
    items.append((fp.GetReference(), fp.IsFlipped(), c))
bad = 0
for (ra, fa, ca), (rb, fb, cb) in itertools.combinations(items, 2):
    if fa != fb:
        continue
    if ra.startswith('H') or rb.startswith('H'):
        pass
    x = pcbnew.SHAPE_POLY_SET(ca)
    x.BooleanIntersection(cb, pcbnew.SHAPE_POLY_SET.PM_FAST)
    if x.OutlineCount() and x.Area() > pcbnew.FromMM(0.05) ** 2:
        bb = x.BBox()
        print(f'{ra:5s} x {rb:5s}  area {x.Area() / 1e12:6.2f} mm2  at ({pcbnew.ToMM(bb.Centre().x) - OX:.1f},{pcbnew.ToMM(bb.Centre().y) - OY:.1f})')
        bad += 1
# outside board
for ref, f, c in items:
    bb = c.BBox()
    l, t, r, btm = [pcbnew.ToMM(v) for v in (bb.GetLeft(), bb.GetTop(), bb.GetRight(), bb.GetBottom())]
    if l < OX - 0.6 or t < OY - 0.6 or r > OX + 65.6 or btm > OY + 57.1:
        print('OFFBOARD', ref, round(l - OX, 1), round(t - OY, 1), round(r - OX, 1), round(btm - OY, 1)); bad += 1
print('overlaps:', bad)
