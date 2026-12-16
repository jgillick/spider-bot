"""Stitch weakly tied In2.Cu ground islands to the In1 ground plane.

usage: python3 stitch.py board.kicad_pcb
For every filled GND island on In2.Cu larger than 3 mm^2 with fewer than three
ground connections (vias or through-hole GND pads), add 0.6/0.3 mm GND vias at
points inside the island that clear every other-net item on all layers (tracks,
pads, other-net zone fills, mounting-hole keep-outs) until it has three, spaced
at least 3 mm apart. Refills zones and saves in place.
"""
import math, sys, os
import pcbnew
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design as D

mm = pcbnew.FromMM
path = sys.argv[1]
b = pcbnew.LoadBoard(path)
V = lambda x, y: pcbnew.VECTOR2I(mm(x), mm(y))
ISO = set(D.NETCLASSES['ISO']['nets'])
NET_CLR = {n: c['clearance'] for c in D.NETCLASSES.values() for n in c['nets']}
VIA_D, VIA_DR = 0.6, 0.3
CU = (pcbnew.F_Cu, pcbnew.In1_Cu, pcbnew.In2_Cu, pcbnew.B_Cu)

pcbnew.ZONE_FILLER(b).Fill(b.Zones())
holes = [(pcbnew.ToMM(f.GetPosition().x), pcbnew.ToMM(f.GetPosition().y)) for f in b.GetFootprints() if f.GetReference().startswith('H')]
edge = b.GetBoardEdgesBoundingBox()
X0, Y0, X1, Y1 = [pcbnew.ToMM(v) for v in (edge.GetLeft(), edge.GetTop(), edge.GetRight(), edge.GetBottom())]

def clr(n):
    c = max(0.15, NET_CLR.get(n, 0.15)) + 0.02
    return max(c, 1.02) if n in ISO else c

items = {l: [] for l in CU}
smd = []
for t in b.GetTracks():
    for l in CU:
        if t.GetClass() == 'PCB_VIA' or t.GetLayer() == l:
            items[l].append((t.GetNetname(), t.GetEffectiveShape(l)))
for f in b.GetFootprints():
    for p in f.Pads():
        for l in CU:
            if p.IsOnLayer(l) or p.GetDrillSize().x > 0:
                items[l].append((p.GetNetname(), p.GetEffectiveShape(l)))
        if p.GetAttribute() == pcbnew.PAD_ATTRIB_SMD:
            smd.append(p.GetEffectiveShape(p.GetLayer()))
other_zones = [(z.GetNetname(), l, z.GetFilledPolysList(l)) for z in b.Zones() if not z.GetIsRuleArea()
               for l in CU if z.IsOnLayer(l) and z.GetNetname() != 'GND']
gnd_in1 = [z.GetFilledPolysList(pcbnew.In1_Cu) for z in b.Zones() if z.GetNetname() == 'GND' and z.IsOnLayer(pcbnew.In1_Cu) and not z.GetIsRuleArea()]

def inside(polys, x, y, r):
    return all(polys.Contains(V(x + r * math.cos(a), y + r * math.sin(a))) for a in [k * math.pi / 4 for k in range(8)]) and polys.Contains(V(x, y))

def via_ok(x, y):
    if not (X0 + 1 < x < X1 - 1 and Y0 + 1 < y < Y1 - 1):
        return False
    if any(math.hypot(x - hx, y - hy) < 3.6 for hx, hy in holes):
        return False
    if not any(inside(p, x, y, 0.6) for p in gnd_in1):
        return False
    sh = pcbnew.SHAPE_CIRCLE(V(x, y), mm(VIA_D / 2))
    if any(s.Collide(sh, mm(0.15)) for s in smd):
        return False
    for l in CU:
        for n, s in items[l]:
            if n != 'GND' and s.Collide(sh, mm(clr(n))):
                return False
    for n, l, polys in other_zones:
        for k in range(polys.OutlineCount()):
            if polys.COutline(k).Collide(V(x, y), mm(VIA_D / 2 + clr(n))) or polys.Contains(V(x, y)):
                return False
    return True

ties = [(pcbnew.ToMM(t.GetPosition().x), pcbnew.ToMM(t.GetPosition().y)) for t in b.GetTracks()
        if t.GetClass() == 'PCB_VIA' and t.GetNetname() == 'GND']
ties += [(pcbnew.ToMM(p.GetPosition().x), pcbnew.ToMM(p.GetPosition().y)) for f in b.GetFootprints() for p in f.Pads()
         if p.GetNetname() == 'GND' and p.GetDrillSize().x > 0]
added = 0
for z in b.Zones():
    if z.GetIsRuleArea() or z.GetNetname() != 'GND' or not z.IsOnLayer(pcbnew.In2_Cu):
        continue
    polys = z.GetFilledPolysList(pcbnew.In2_Cu)
    for k in range(polys.OutlineCount()):
        lc = polys.COutline(k)
        area = abs(lc.Area()) / 1e12
        if area < 3:
            continue
        mine = [(x, y) for x, y in ties if lc.PointInside(V(x, y)) and polys.Contains(V(x, y))]
        if len(mine) >= 3:
            continue
        bb = lc.BBox()
        x0, y0, x1, y1 = [pcbnew.ToMM(v) for v in (bb.GetLeft(), bb.GetTop(), bb.GetRight(), bb.GetBottom())]
        cands = [(x0 + i * 0.25, y0 + j * 0.25) for i in range(int((x1 - x0) / 0.25) + 1) for j in range(int((y1 - y0) / 0.25) + 1)]
        cands = [(x, y) for x, y in cands if lc.PointInside(V(x, y)) and inside(polys, x, y, 0.55)]
        before = len(mine)
        while len(mine) < 3 and cands:
            # farthest-point choice: spread the new vias across the island
            cands.sort(key=lambda p: -min([math.hypot(p[0] - q[0], p[1] - q[1]) for q in mine] or [1e9]))
            pick = next((p for p in cands if (not mine or min(math.hypot(p[0] - q[0], p[1] - q[1]) for q in mine) >= 3.0) and via_ok(*p)), None)
            if pick is None:
                break
            v = pcbnew.PCB_VIA(b); v.SetPosition(V(*pick)); v.SetWidth(mm(VIA_D)); v.SetDrill(mm(VIA_DR))
            v.SetViaType(pcbnew.VIATYPE_THROUGH); v.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu); v.SetNet(b.FindNet('GND')); b.Add(v)
            for l in CU:
                items[l].append(('GND', v.GetEffectiveShape(l)))
            mine.append(pick); ties.append(pick); added += 1
        print(f'In2 GND island {area:5.1f} mm2 at ({(x0+x1)/2-100:.1f}, {(y0+y1)/2-100:.1f}): ties {before} -> {len(mine)}')
pcbnew.ZONE_FILLER(b).Fill(b.Zones())
b.Save(path)
print('stitching vias added', added)
