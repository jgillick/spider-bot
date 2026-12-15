"""Add a ground via next to every SMD ground pad (fan-out to the In1 plane)."""
import math, sys
import pcbnew
mm = pcbnew.FromMM
b = pcbnew.LoadBoard(sys.argv[1])
VIA_D, VIA_DR, CLR = 0.6, 0.3, 0.2
edge = b.GetBoardEdgesBoundingBox()

def pad_rect(p):
    bb = p.GetBoundingBox()
    return [pcbnew.ToMM(v) for v in (bb.GetLeft(), bb.GetTop(), bb.GetRight(), bb.GetBottom())]
def rect_dist(r, x, y):
    dx = max(r[0] - x, 0, x - r[2]); dy = max(r[1] - y, 0, y - r[3])
    return math.hypot(dx, dy)

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design as D
NET_CLR = {n: c['clearance'] for c in D.NETCLASSES.values() for n in c['nets']}
CODE_CLR = {}
for name, cl in NET_CLR.items():
    ni = b.FindNet(name)
    if ni: CODE_CLR[ni.GetNetCode()] = cl
NO_VIA = [(147.6, 132.4, 155.2, 46.0 + 100)]
   # under the ADM2587E body: no vias of either side
pads = [p for f in b.GetFootprints() for p in f.Pads()]
obst = []   # (rect, netcode, is_hole_only, on_front)
for p in pads:
    obst.append((pad_rect(p), p.GetNetCode(), p.GetAttribute() == pcbnew.PAD_ATTRIB_NPTH, p.IsOnLayer(pcbnew.F_Cu)))
vias = []
def ok_point(x, y, net, r_extra, front_track_from=None):
    L, T, R, B = [pcbnew.ToMM(v) for v in (edge.GetLeft(), edge.GetTop(), edge.GetRight(), edge.GetBottom())]
    if x - VIA_D / 2 < L + 0.6 or x + VIA_D / 2 > R - 0.6 or y - VIA_D / 2 < T + 0.6 or y + VIA_D / 2 > B - 0.6:
        return False
    for (x0, y0, x1, y1) in NO_VIA:
        if x0 - VIA_D / 2 < x < x1 + VIA_D / 2 and y0 - VIA_D / 2 < y < y1 + VIA_D / 2:
            return False
    for rect, n, hole, front in obst:
        need = VIA_D / 2 + (0.35 if hole else (0.15 if n == net else max(CLR, CODE_CLR.get(n, 0), CODE_CLR.get(net, 0))))
        if rect_dist(rect, x, y) < need:
            return False
    for (vx, vy) in vias:
        if math.hypot(vx - x, vy - y) < VIA_D + 0.25:
            return False
    return True
def ok_track(x0, y0, x1, y1, net, own_rect):
    for i in range(1, 9):
        t = i / 9; x = x0 + (x1 - x0) * t; y = y0 + (y1 - y0) * t
        for rect, n, hole, front in obst:
            if not front or n == net and not hole:
                continue
            if rect_dist(rect, x, y) < 0.15 + max(CLR, CODE_CLR.get(n, 0)):
                return False
    return True

OX = OY = 100.0
def T(x, y): return pcbnew.VECTOR2I(mm(OX + x), mm(OY + y))
def htrack(pts, netname, w=0.3, layer=pcbnew.F_Cu):
    n = b.FindNet(netname)
    for a, c in zip(pts, pts[1:]):
        t = pcbnew.PCB_TRACK(b); t.SetStart(T(*a)); t.SetEnd(T(*c)); t.SetWidth(mm(w))
        t.SetLayer(layer); t.SetNet(n); t.SetLocked(True); b.Add(t)
        for i in range(0, 11):        # keep fan-out vias off these tracks
            px = OX + a[0] + (c[0] - a[0]) * i / 10; py = OY + a[1] + (c[1] - a[1]) * i / 10
            obst.append(([px - w / 2, py - w / 2, px + w / 2, py + w / 2], n.GetNetCode(), False, layer == pcbnew.F_Cu))
def hvia(x, y, netname, d=0.6, dr=0.3):
    n = b.FindNet(netname)
    v = pcbnew.PCB_VIA(b); v.SetPosition(T(x, y)); v.SetWidth(mm(d)); v.SetDrill(mm(dr))
    v.SetViaType(pcbnew.VIATYPE_THROUGH); v.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu); v.SetNet(n); v.SetLocked(True); b.Add(v)
    vias.append((OX + x, OY + y)); obst.append(([OX + x - d / 2, OY + y - d / 2, OX + x + d / 2, OY + y + d / 2], n.GetNetCode(), False, True))

# ---- isolated RS485 side, routed by hand so no logic net is ever routed in the corner
F, B2, IN2 = pcbnew.F_Cu, pcbnew.B_Cu, pcbnew.In2_Cu
# RS485_A: U9.13 -> J10.1 ; U9.18 joins via B.Cu at x 59.6, which carries on to R22.1
htrack([(56.05, 42.375), (59.6, 42.375), (59.95, 41.9), (59.95, 41.25)], 'RS485_A')
htrack([(56.05, 36.025), (59.6, 36.025)], 'RS485_A'); hvia(59.6, 36.025, 'RS485_A'); hvia(59.6, 42.375, 'RS485_A')
htrack([(59.6, 36.025), (59.6, 45.3)], 'RS485_A', layer=B2); hvia(59.6, 45.3, 'RS485_A')
htrack([(59.6, 45.3), (60.475, 45.3)], 'RS485_A')
# RS485_B: U9.15 -> J10.2 ; U9.17 joins via B.Cu at x 58.6, which carries on to JP6.2
htrack([(56.05, 39.835), (59.95, 40.0)], 'RS485_B')
htrack([(56.05, 37.295), (58.6, 37.295)], 'RS485_B'); hvia(58.6, 37.295, 'RS485_B'); hvia(58.6, 39.943, 'RS485_B')
htrack([(58.6, 37.295), (58.6, 48.4), (63.0, 48.4)], 'RS485_B', layer=B2); hvia(63.0, 48.4, 'RS485_B')   # >4 mm from H4
htrack([(63.0, 48.4), (62.3, 47.7), (61.95, 47.7)], 'RS485_B')
# RS485_TJ: R22.2 -> JP6.1
htrack([(62.125, 45.3), (62.125, 46.4), (60.65, 46.4), (60.65, 47.7)], 'RS485_TJ')
# GND_ISO pins boxed in by the A/B ties get their own vias
htrack([(56.05, 41.105), (57.7, 41.105)], 'GND_ISO', 0.4); hvia(57.7, 41.105, 'GND_ISO')
htrack([(56.05, 38.565), (57.7, 38.565)], 'GND_ISO', 0.4); hvia(57.7, 38.565, 'GND_ISO')
# VISO: U9.12 -> C27/C28 ; up the corner on In2 to U9.19, C34, C35
htrack([(56.05, 43.645), (57.95, 43.645), (57.95, 48.7), (57.775, 48.7)], 'VISO', 0.4)
hvia(57.95, 45.9, 'VISO')
htrack([(57.95, 45.9), (60.6, 43.3), (60.6, 37.4), (61.0, 37.0), (61.0, 34.755)], 'VISO', 0.4, IN2); hvia(61.0, 34.755, 'VISO')
htrack([(56.05, 34.755), (61.0, 34.755)], 'VISO', 0.4)                 # U9.19 -> C34 -> C35 -> via
htrack([(56.05, 33.485), (58.0, 33.205), (62.4, 33.205), (62.4, 33.7)], 'GND_ISO', 0.4)  # U9.20 -> C34/C35 ground
hvia(62.4, 33.7, 'GND_ISO')

# ---- 5 V: stitch the F.Cu and B.Cu 5 V pours between Q1's drain and the header
for (x, y) in ((6.0, 7.0), (6.2, 10.3), (9.6, 8.4), (9.6, 10.2), (6.6, 1.6)):
    hvia(x, y, '5V', 0.8, 0.4)

# ---- router-only keep-out: nothing else may route through the isolated corner or under U9
# (removed again in post_route.py before DRC; the hand routes above are locked and stay)
ka = pcbnew.ZONE(b); ka.SetIsRuleArea(True); ka.SetZoneName('router keepout ISO')
ls = pcbnew.LSET()
for l in (pcbnew.F_Cu, pcbnew.In1_Cu, pcbnew.In2_Cu, pcbnew.B_Cu): ls.AddLayer(l)
ka.SetLayerSet(ls); ka.SetDoNotAllowTracks(True); ka.SetDoNotAllowVias(True)
ka.SetDoNotAllowCopperPour(False); ka.SetDoNotAllowPads(False); ka.SetDoNotAllowFootprints(False)
ol = ka.Outline(); ol.NewOutline()
for (x, y) in ((47.85, 32.3), (65.0, 32.3), (65.0, 49.8), (53.4, 49.8), (53.4, 46.0), (47.85, 46.0)):
    ol.Append(mm(OX + x), mm(OY + y))
b.Add(ka)

added = 0; failed = []
for f in b.GetFootprints():
    for p in f.Pads():
        net = p.GetNetname()
        if net not in ('GND', 'GND_ISO') or p.GetAttribute() != pcbnew.PAD_ATTRIB_SMD:
            continue
        cx, cy = pcbnew.ToMM(p.GetPosition().x), pcbnew.ToMM(p.GetPosition().y)
        own = pad_rect(p)
        done = False
        for dist in (1.0, 1.3, 1.7, 2.2, 2.8, 3.4, 4.0):
            for ang in range(0, 360, 30):
                x = round(cx + dist * math.cos(math.radians(ang)), 2); y = round(cy + dist * math.sin(math.radians(ang)), 2)
                inside_iso = 154.6 + 0.5 < x < 165 - 1.5 and 132.4 + 0.5 < y < 149.4 - 0.5
                near_iso = 154.0 - 1.9 < x and 132.4 - 1.9 < y < 149.4 + 1.9
                if (net == 'GND_ISO') != inside_iso or (net == 'GND' and near_iso):
                    continue
                if ok_point(x, y, p.GetNetCode(), 0) and ok_track(cx, cy, x, y, p.GetNetCode(), own):
                    v = pcbnew.PCB_VIA(b); v.SetPosition(pcbnew.VECTOR2I(mm(x), mm(y))); v.SetWidth(mm(VIA_D)); v.SetDrill(mm(VIA_DR))
                    v.SetViaType(pcbnew.VIATYPE_THROUGH); v.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu); v.SetNet(p.GetNet()); v.SetLocked(True); b.Add(v)
                    t = pcbnew.PCB_TRACK(b); t.SetStart(p.GetPosition()); t.SetEnd(v.GetPosition()); t.SetWidth(mm(0.3))
                    t.SetLayer(pcbnew.F_Cu); t.SetNet(p.GetNet()); t.SetLocked(True); b.Add(t)
                    vias.append((x, y)); obst.append(([x - VIA_D / 2, y - VIA_D / 2, x + VIA_D / 2, y + VIA_D / 2], p.GetNetCode(), False, True))
                    added += 1; done = True; break
            if done: break
        if not done:
            failed.append(f'{f.GetReference()}.{p.GetNumber()}')
# locked pre-routes around the LM74700 ideal-diode controller
def fpad(ref, num):
    return [p for p in [x for x in b.GetFootprints() if x.GetReference() == ref][0].Pads() if p.GetNumber() == num][0]
def P(p): return (pcbnew.ToMM(p.GetPosition().x), pcbnew.ToMM(p.GetPosition().y))
def route(pts, netpad, w=0.4, layer=pcbnew.F_Cu):
    for a, c in zip(pts, pts[1:]):
        t = pcbnew.PCB_TRACK(b); t.SetStart(pcbnew.VECTOR2I(mm(a[0]), mm(a[1]))); t.SetEnd(pcbnew.VECTOR2I(mm(c[0]), mm(c[1])))
        t.SetWidth(mm(w)); t.SetLayer(layer); t.SetNet(netpad.GetNet()); t.SetLocked(True); b.Add(t)
def via(x, y, netpad, d=0.8, dr=0.4):
    v = pcbnew.PCB_VIA(b); v.SetPosition(pcbnew.VECTOR2I(mm(x), mm(y))); v.SetWidth(mm(d)); v.SetDrill(mm(dr))
    v.SetViaType(pcbnew.VIATYPE_THROUGH); v.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu); v.SetNet(netpad.GetNet()); v.SetLocked(True); b.Add(v)
ca, ga, an, en, vc = P(fpad('U2', '4')), P(fpad('U2', '5')), P(fpad('U2', '6')), P(fpad('U2', '3')), P(fpad('U2', '1'))
qg, qs3, qd5 = P(fpad('Q1', '4')), P(fpad('Q1', '3')), P(fpad('Q1', '5'))
c3v, c3a = P(fpad('C3', '1')), P(fpad('C3', '2'))
m12 = P(fpad('U1', '12'))
route([ga, (qg[0], ga[1])], fpad('U2', '5'), 0.3)                                   # gate
route([an, (qs3[0], an[1]), qs3], fpad('U2', '6'), 0.4)                             # anode -> FET source
route([ca, (ca[0], qd5[1] + 0.5), (qd5[0], qd5[1] + 0.5), qd5], fpad('U2', '4'), 0.3)  # cathode sense -> FET drain
route([an, (an[0], (an[1] + c3a[1]) / 2), c3a], fpad('U2', '6'), 0.3)                # VCAP cap, anode side
route([vc, (vc[0], (vc[1] + c3v[1]) / 2), c3v], fpad('U2', '1'), 0.3)                # VCAP cap, VCAP side
route([en, (en[0] + 1.6, en[1]), (m12[0], m12[1] - 1.2), m12], fpad('U2', '3'), 0.3)   # EN -> buck output pin
# buck output -> FET source: wide copper on In2 between the module VOUT pins and the FET source pads
for q in ('1', '2', '3'):
    s = P(fpad('Q1', q)); route([s, (s[0], s[1] + 1.55)], fpad('Q1', q), 0.6); via(s[0], s[1] + 1.55, fpad('Q1', q))
c4 = P(fpad('C4', '1')); via(c4[0] - 1.1, c4[1], fpad('C4', '1')); route([c4, (c4[0] - 1.1, c4[1])], fpad('C4', '1'), 0.6)
OX = OY = 100.0
z = pcbnew.ZONE(b); z.SetLayer(pcbnew.In2_Cu); z.SetNet(fpad('U1', '12').GetNet()); z.SetAssignedPriority(3)
ol = z.Outline(); ol.NewOutline()
for (x, y) in [(0.6, 12.4), (14.6, 12.4), (14.6, 16.4), (4.6, 16.4), (4.6, 19.8), (0.6, 19.8)]:
    ol.Append(mm(OX + x), mm(OY + y))
z.SetMinThickness(mm(0.25)); z.SetLocalClearance(mm(0.25)); z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL); z.SetLocked(True)
b.Add(z)
ka = pcbnew.ZONE(b); ka.SetIsRuleArea(True); ka.SetLayer(pcbnew.In2_Cu)
ka.SetDoNotAllowTracks(True); ka.SetDoNotAllowVias(False); ka.SetDoNotAllowCopperPour(False); ka.SetDoNotAllowPads(False); ka.SetDoNotAllowFootprints(False)
ol = ka.Outline(); ol.NewOutline()
for (x, y) in [(0.6, 12.4), (14.6, 12.4), (14.6, 16.4), (4.6, 16.4), (4.6, 19.8), (0.6, 19.8)]:
    ol.Append(mm(OX + x), mm(OY + y))
b.Add(ka)
pcbnew.SaveBoard(sys.argv[2], b)
print('fanout vias', added, 'failed', failed)
