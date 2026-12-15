"""Second-review fixes applied to the routed v0.2 board (out/good_v02.ses route).

usage: python3 fix_v02.py in.kicad_pcb out.kicad_pcb
Freerouting is not deterministic, so these edits are made on the accepted route
rather than by re-routing:
  * D5 moved 0.75 mm away from the Pi header pins; its GND via re-placed
  * RS485_B via and bottom track moved more than 4 mm from the H4 standoff
  * the 5V_BUCK via next to C4 moved off the pad (0.125 -> 0.25 mm)
  * C26/C33 and C34/C35 swapped so the 10 nF caps sit nearest U9 pins 2 and 19
  * 5V_BUCK pour on F.Cu round Q1's source pins, with two more vias to In2
  * R23 = 1 k (HAT+ EEPROM write-protect pull-up)
  * silkscreen lines and text at least 0.15 mm
Every new or moved item is checked for clearance; the script stops if one fails.
"""
import math, sys, os, shutil
import pcbnew
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design as D

src, dst = sys.argv[1], sys.argv[2]
b = pcbnew.LoadBoard(src)
mm = pcbnew.FromMM
OX = OY = 100.0
def V(x, y): return pcbnew.VECTOR2I(mm(x + OX), mm(y + OY))
def P(v): return (round(pcbnew.ToMM(v.x) - OX, 3), round(pcbnew.ToMM(v.y) - OY, 3))
def near(a, c, tol=0.02): return abs(a[0] - c[0]) < tol and abs(a[1] - c[1]) < tol
CU = (pcbnew.F_Cu, pcbnew.In1_Cu, pcbnew.In2_Cu, pcbnew.B_Cu)
NET_CLR = {n: c['clearance'] for c in D.NETCLASSES.values() for n in c['nets']}
ISO = set(D.NETCLASSES['ISO']['nets'])
def clr(n1, n2):
    c = max(0.15, NET_CLR.get(n1, 0.15), NET_CLR.get(n2, 0.15))
    return (max(c, 1.0) if (n1 in ISO) != (n2 in ISO) else c) - 0.002

def check(item):
    """clearance of one track/via/pad against every other-net item (not zones: they refill)"""
    net = item.GetNetname()
    layers = CU if item.GetClass() == 'PCB_VIA' else [item.GetLayer()]
    for l in layers:
        me = item.GetEffectiveShape(l)
        others = [t for t in b.GetTracks() if t is not item and (t.GetClass() == 'PCB_VIA' or t.GetLayer() == l)]
        others += [p for f in b.GetFootprints() for p in f.Pads() if p.IsOnLayer(l) or p.GetDrillSize().x > 0]
        for o in others:
            if o.GetNetname() == net or o.GetParent() is item:
                continue
            if o.GetEffectiveShape(l).Collide(me, mm(clr(net, o.GetNetname()))):
                raise SystemExit(f'clearance fail: {net} {item.GetClass()} vs {o.GetNetname()} on {b.GetLayerName(l)} at {P(item.GetPosition())}')
    if item.GetClass() == 'PCB_VIA':   # no via touching a pad of any net
        sh = item.GetEffectiveShape(pcbnew.F_Cu)
        for f in b.GetFootprints():
            for p in f.Pads():
                if p.GetAttribute() == pcbnew.PAD_ATTRIB_SMD and p.GetEffectiveShape(p.GetLayer()).Collide(sh, mm(0.149)):
                    raise SystemExit(f'via {P(item.GetPosition())} within 0.15 mm of {f.GetReference()}.{p.GetNumber()}')

def find_via(pt):
    vs = [t for t in b.GetTracks() if t.GetClass() == 'PCB_VIA' and near(P(t.GetPosition()), pt)]
    assert len(vs) == 1, (pt, len(vs)); return vs[0]
def tracks_at(pt, net=None):
    return [t for t in b.GetTracks() if t.GetClass() == 'PCB_TRACK' and (net is None or t.GetNetname() == net)
            and (near(P(t.GetStart()), pt) or near(P(t.GetEnd()), pt))]
def move_point(old, new, net):
    """move a via (if any) and every track end at `old` to `new`"""
    moved = []
    for t in b.GetTracks():
        if t.GetNetname() != net:
            continue
        if t.GetClass() == 'PCB_VIA' and near(P(t.GetPosition()), old):
            t.SetPosition(V(*new)); moved.append(t)
        elif t.GetClass() == 'PCB_TRACK':
            if near(P(t.GetStart()), old): t.SetStart(V(*new)); moved.append(t)
            if near(P(t.GetEnd()), old): t.SetEnd(V(*new)); moved.append(t)
    assert moved, (old, net)
    return moved
def add_track(a, c, net, layer, w):
    t = pcbnew.PCB_TRACK(b); t.SetStart(V(*a)); t.SetEnd(V(*c)); t.SetWidth(mm(w)); t.SetLayer(layer)
    t.SetNet(b.FindNet(net)); b.Add(t); return t
def add_via(p, net, d=0.6, dr=0.3):
    v = pcbnew.PCB_VIA(b); v.SetPosition(V(*p)); v.SetWidth(mm(d)); v.SetDrill(mm(dr))
    v.SetViaType(pcbnew.VIATYPE_THROUGH); v.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu); v.SetNet(b.FindNet(net)); b.Add(v); return v
fp = b.FindFootprintByReference
changed = []

# ---- D5: 0.75 mm away from J9 pins 3/5/7 (I2C_SDA etc. 0.49 mm -> 1.2 mm)
d5 = fp('D5'); d5.SetPosition(V(13.4, 7.75))
changed += move_point((11.4, 7.0), (11.4, 7.75), '5V')
gv = find_via((16.25, 8.47)); gt = tracks_at((16.25, 8.47), 'GND')
gv.SetPosition(V(17.3, 7.4))
for t in gt:
    t.SetStart(V(15.4, 7.75)); t.SetEnd(V(17.3, 7.4))
changed += [gv] + gt + list(d5.Pads())

# ---- RS485_B: via and B.Cu track more than 4 mm from H4 (61.5, 52.5)
# (existing items are edited in place: removing swig-owned items crashes pcbnew)
rb = {}
for t in tracks_at((61.95, 48.95), 'RS485_B') + tracks_at((58.6, 37.295), 'RS485_B'):
    ends = {P(t.GetStart()), P(t.GetEnd())}
    if t.GetLayer() == pcbnew.F_Cu and (61.95, 47.7) in ends: rb['f'] = t
    elif t.GetLayer() == pcbnew.B_Cu and (58.6, 37.295) in ends: rb['bv'] = t
    elif t.GetLayer() == pcbnew.B_Cu: rb['bh'] = t
assert set(rb) == {'f', 'bv', 'bh'}, rb.keys()
rb['bv'].SetStart(V(58.6, 37.295)); rb['bv'].SetEnd(V(58.6, 48.4))
rb['bh'].SetStart(V(58.6, 48.4)); rb['bh'].SetEnd(V(63.0, 48.4))
rb['f'].SetStart(V(63.0, 48.4)); rb['f'].SetEnd(V(61.95, 47.7))
via_b = find_via((61.95, 48.95)); via_b.SetPosition(V(63.0, 48.4))
changed += list(rb.values()) + [via_b]

# ---- C4 via off the pad
changed += move_point((1.425, 18.6), (1.25, 18.6), '5V_BUCK')

# ---- decoupling order at U9: smallest cap nearest the pin (same footprints, same pin nets)
for r1, r2 in (('C26', 'C33'), ('C34', 'C35')):
    a, c = fp(r1), fp(r2); pa, pc = a.GetPosition(), c.GetPosition()
    a.SetPosition(pc); c.SetPosition(pa)

# ---- 5V_BUCK: pour round Q1 pins 1-3 plus two vias to the In2 5V_BUCK zone
z = pcbnew.ZONE(b); z.SetLayer(pcbnew.F_Cu); z.SetNet(b.FindNet('5V_BUCK'))
ol = z.Outline(); ol.NewOutline()
for x, y in [(0.6, 12.9), (4.3, 12.9), (4.3, 16.6), (0.6, 16.6)]:
    ol.Append(mm(x + OX), mm(y + OY))
z.SetAssignedPriority(5); z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL)
z.SetLocalClearance(mm(0.25)); z.SetMinThickness(mm(0.25)); z.SetZoneName('Q1 source')
z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
b.Add(z)
changed += [add_via((1.83, 15.95), '5V_BUCK', 0.8, 0.4), add_via((3.1, 15.95), '5V_BUCK', 0.8, 0.4)]

# ---- values
fp('R23').SetValue('1k')

for it in changed:
    if it.GetClass() in ('PCB_VIA', 'PCB_TRACK', 'PAD'):
        check(it)

# ---- silkscreen: lines and text strokes at least 0.15 mm
n = 0
for f in b.GetFootprints():
    for g in f.GraphicalItems():
        if g.GetLayer() in (pcbnew.F_SilkS, pcbnew.B_SilkS):
            if g.GetClass() == 'MGRAPHIC' or hasattr(g, 'GetWidth') and g.GetClass() != 'MTEXT':
                if pcbnew.ToMM(g.GetWidth()) < 0.149:
                    g.SetWidth(mm(0.15)); n += 1
    for t in [f.Reference(), f.Value()]:
        if t.GetLayer() in (pcbnew.F_SilkS, pcbnew.B_SilkS) and pcbnew.ToMM(t.GetTextThickness()) < 0.149:
            t.SetTextThickness(mm(0.15)); n += 1
print('silk items thickened', n)

pcbnew.ZONE_FILLER(b).Fill(b.Zones())
for zz in b.Zones():
    if zz.GetZoneName() == 'Q1 source':
        print('Q1 source pour area mm2', round(zz.GetFilledPolysList(pcbnew.F_Cu).Area() / 1e12, 1))
inner = [zz for zz in b.Zones() if zz.GetNetname() == '5V_BUCK' and zz.IsOnLayer(pcbnew.In2_Cu)]
for p in ((1.83, 15.95), (3.1, 15.95)):
    assert any(zz.GetFilledPolysList(pcbnew.In2_Cu).Contains(V(*p)) for zz in inner), ('via not on In2 5V_BUCK', p)
b.Save(dst)
for ext in ('.kicad_pro', '.kicad_dru'):
    shutil.copy(src[:-10] + ext, dst[:-10] + ext)
print('saved', dst)
