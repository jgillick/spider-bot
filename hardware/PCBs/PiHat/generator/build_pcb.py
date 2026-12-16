"""Build spider_hat.kicad_pcb from design.py (placement + nets + zones, unrouted)."""
import sys, json, math, os
import pcbnew
sys.path.insert(0, os.path.dirname(__file__))
import design as D

OUT = os.path.join(os.path.dirname(__file__), 'out')
os.makedirs(OUT, exist_ok=True)
PCB = os.path.join(OUT, 'spider_hat.kicad_pcb')
OX, OY = 100.0, 100.0          # board origin offset in KiCad coordinates
FPDIR = '/usr/share/kicad/footprints'
mm = pcbnew.FromMM
def V(x, y): return pcbnew.VECTOR2I(mm(OX + x), mm(OY + y))
def L(p): return (pcbnew.ToMM(p.x) - OX, pcbnew.ToMM(p.y) - OY)

board = pcbnew.BOARD()
board.SetCopperLayerCount(4)
ds = board.GetDesignSettings()
ds.m_TrackMinWidth = mm(0.15); ds.m_ViasMinSize = mm(0.5); ds.m_MinThroughDrill = mm(0.3)
ds.m_MinClearance = mm(0.15); ds.m_CopperEdgeClearance = mm(0.3); ds.m_HoleClearance = mm(0.25)
ds.m_HoleToHoleMin = mm(0.25)

# ------------------------------------------------------------------ outline
def edge_line(a, b):
    s = pcbnew.PCB_SHAPE(board); s.SetShape(pcbnew.SHAPE_T_SEGMENT)
    s.SetStart(V(*a)); s.SetEnd(V(*b)); s.SetLayer(pcbnew.Edge_Cuts); s.SetWidth(mm(0.1)); board.Add(s)
def edge_arc(c, start, angle):
    s = pcbnew.PCB_SHAPE(board); s.SetShape(pcbnew.SHAPE_T_ARC)
    s.SetCenter(V(*c)); s.SetStart(V(*start)); s.SetArcAngleAndEnd(pcbnew.EDA_ANGLE(angle, pcbnew.DEGREES_T), True)
    s.SetLayer(pcbnew.Edge_Cuts); s.SetWidth(mm(0.1)); board.Add(s)
W, H, r = D.BOARD_W, D.BOARD_H, 3.0
edge_line((r, 0), (W - r, 0)); edge_line((W, r), (W, H - r)); edge_line((W - r, H), (r, H)); edge_line((0, H - r), (0, r))
edge_arc((W - r, r), (W - r, 0), 90); edge_arc((W - r, H - r), (W, H - r), 90)
edge_arc((r, H - r), (r, H), 90); edge_arc((r, r), (0, r), 90)

# ------------------------------------------------------------------ nets
nets = {}
def net(name):
    if not name: return None
    if name not in nets:
        n = pcbnew.NETINFO_ITEM(board, name); board.Add(n); nets[name] = n
    return nets[name]

# ------------------------------------------------------------------ custom footprints
def pololu_fp():
    fp = pcbnew.FOOTPRINT(board); fp.SetFPID(pcbnew.LIB_ID('spider', 'Pololu_D42V55Fx'))
    # module-local coords: origin = module top-left, photo (component-side) orientation; pins on right edge
    rows = [6.35 + 2.54 * i for i in range(6)]
    names = {1: 'PG', 2: 'EN', 3: 'VRP', 4: 'VRP', 5: 'VIN', 6: 'VIN', 7: 'GND', 8: 'GND', 9: 'GND', 10: 'GND', 11: 'VOUT', 12: 'VOUT'}
    for i, y in enumerate(rows):
        for j, x in enumerate((21.59, 24.13)):
            n = 2 * i + j + 1
            p = pcbnew.PAD(fp); p.SetAttribute(pcbnew.PAD_ATTRIB_PTH); p.SetShape(pcbnew.PAD_SHAPE_RECT if n == 1 else pcbnew.PAD_SHAPE_CIRCLE)
            p.SetSize(pcbnew.VECTOR2I(mm(1.75), mm(1.75))); p.SetDrillSize(pcbnew.VECTOR2I(mm(1.02), mm(1.02)))
            p.SetLayerSet(pcbnew.PAD.PTHMask()); p.SetNumber(str(n)); p.SetPos0(pcbnew.VECTOR2I(mm(x), mm(y))); p.SetPosition(pcbnew.VECTOR2I(mm(x), mm(y)))
            p.SetPinFunction(names[n]); fp.Add(p)
    for (x, y) in [(2.2, 2.2), (23.2, 2.2), (23.2, 23.2)]:
        p = pcbnew.PAD(fp); p.SetAttribute(pcbnew.PAD_ATTRIB_NPTH); p.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
        p.SetSize(pcbnew.VECTOR2I(mm(2.18), mm(2.18))); p.SetDrillSize(pcbnew.VECTOR2I(mm(2.18), mm(2.18)))
        p.SetLayerSet(pcbnew.PAD.UnplatedHoleMask()); p.SetNumber(''); p.SetPos0(pcbnew.VECTOR2I(mm(x), mm(y))); p.SetPosition(pcbnew.VECTOR2I(mm(x), mm(y))); fp.Add(p)
    for layer, w, pad in [(pcbnew.F_SilkS, 0.15, 0.0), (pcbnew.F_CrtYd, 0.05, 0.0), (pcbnew.F_Fab, 0.1, 0.0)]:
        pts = [(-pad, -pad), (25.4 + pad, -pad), (25.4 + pad, 25.4 + pad), (-pad, 25.4 + pad)]
        for a, b in zip(pts, pts[1:] + pts[:1]):
            s = pcbnew.FP_SHAPE(fp); s.SetShape(pcbnew.SHAPE_T_SEGMENT); s.SetLayer(layer); s.SetWidth(mm(w))
            s.SetStart0(pcbnew.VECTOR2I(mm(a[0]), mm(a[1]))); s.SetEnd0(pcbnew.VECTOR2I(mm(b[0]), mm(b[1]))); fp.Add(s)
    t = pcbnew.FP_TEXT(fp); t.SetText('Pololu D42V55F5 (on 2x6 header)'); t.SetLayer(pcbnew.F_SilkS)
    t.SetPos0(pcbnew.VECTOR2I(mm(10.5), mm(12.7))); t.SetTextSize(pcbnew.VECTOR2I(mm(1.0), mm(1.0))); t.SetTextThickness(mm(0.15)); fp.Add(t)
    for ix, lbl in [(0, 'PG/EN'), (2, 'VIN'), (4, 'GND'), (5, 'VOUT')]:
        t = pcbnew.FP_TEXT(fp); t.SetText(lbl); t.SetLayer(pcbnew.F_SilkS)
        t.SetPos0(pcbnew.VECTOR2I(mm(18.0), mm(rows[ix] if ix != 4 else (rows[3] + rows[4]) / 2))); t.SetTextSize(pcbnew.VECTOR2I(mm(0.8), mm(0.8)))
        t.SetTextThickness(mm(0.12)); fp.Add(t)
    return fp

def load_fp(spec):
    if spec == 'POLOLU_D42V55': return pololu_fp()
    lib, name = spec.split(':')
    fp = pcbnew.FootprintLoad(f'{FPDIR}/{lib}.pretty', name)
    if fp is None: raise SystemExit(f'footprint not found: {spec}')
    return fp

def crt_bbox(fp):
    fp.BuildCourtyardCaches()
    for lyr in (pcbnew.F_CrtYd, pcbnew.B_CrtYd):
        c = fp.GetCourtyard(lyr)
        if c.OutlineCount(): return c.BBox()
    return fp.GetBoundingBox(False, False)

# ------------------------------------------------------------------ place parts
FACING_ROT = {'D': 0, 'U': 180, 'L': -90, 'R': 90}   # footprints open toward local +y
placed = {}
import place as PL
def bbox_mm(fp):
    b = crt_bbox(fp)
    return [pcbnew.ToMM(v) for v in (b.GetLeft(), b.GetTop(), b.GetRight(), b.GetBottom())]
for prt in D.P:
    ov = PL.PLACE.get(prt['ref'])
    if ov is not None:
        side = prt['place'][3] if len(prt['place']) > 3 else 'F'
        if ov[0] == 'EDGE_R': prt['place'] = (W, ov[1], 'R', side)
        elif ov[0] == 'EDGE_D': prt['place'] = (ov[1], H, 'D', side)
        elif ov[0] in ('BOTTOM_ORIGIN', 'LEFT_TOP'): prt['place'] = ov
        else: prt['place'] = (ov[0], ov[1], ov[2], side)
    fp = load_fp(prt['fp'])
    fp.SetReference(prt['ref']); fp.SetValue(prt['value'])
    board.Add(fp)
    pl = prt['place']
    if pl[0] == 'HEADER':
        # find orientation so pad1/2/3 land on the Pi pins (top view); socket on the bottom side
        target = {'1': (8.37, 4.77), '2': (8.37, 2.23), '3': (10.91, 4.77)}
        ok = False
        for flip in (True,):
            if flip and not fp.IsFlipped(): fp.Flip(fp.GetPosition(), False)
            for rot in (0, 90, 180, 270):
                fp.SetOrientationDegrees(rot)
                p1 = [p for p in fp.Pads() if p.GetNumber() == '1'][0]
                off = (target['1'][0] - L(p1.GetPosition())[0], target['1'][1] - L(p1.GetPosition())[1])
                pos = L(fp.GetPosition()); fp.SetPosition(V(pos[0] + off[0], pos[1] + off[1]))
                got = {p.GetNumber(): L(p.GetPosition()) for p in fp.Pads() if p.GetNumber() in target}
                if all(abs(got[k][0] - target[k][0]) < 0.01 and abs(got[k][1] - target[k][1]) < 0.01 for k in target):
                    ok = True; break
            if ok: break
        assert ok, 'header orientation not found'
    elif len(pl) > 2 and pl[2] == 'POLOLU':
        pass  # handled below
    elif pl[0] == 'BOTTOM_ORIGIN':
        fp.SetOrientationDegrees(pl[3]); fp.SetPosition(V(pl[1], pl[2]))
        l, t, rr, bb = bbox_mm(fp); fp.SetPosition(V(pl[1], pl[2] + (OY + H - 0.3 - bb)))
    elif pl[0] == 'LEFT_TOP':
        fp.SetOrientationDegrees(pl[3]); fp.SetPosition(V(0, 0))
        l, t, rr, bb = bbox_mm(fp); fp.SetPosition(V(pl[1] - (l - OX), pl[2] - (t - OY)))
    else:
        x, y, rot, side = pl
        if isinstance(rot, str):        # edge connector: rot letter = facing direction; (x or y) = centre along the edge
            fp.SetOrientationDegrees(FACING_ROT[rot]); fp.SetPosition(V(x, y))
            b = crt_bbox(fp); l, t, rr, bb = pcbnew.ToMM(b.GetLeft()) - OX, pcbnew.ToMM(b.GetTop()) - OY, pcbnew.ToMM(b.GetRight()) - OX, pcbnew.ToMM(b.GetBottom()) - OY
            cx, cy = (l + rr) / 2, (t + bb) / 2
            dx = {'L': -l + 0.0, 'R': W - rr, 'D': x - cx, 'U': x - cx}[rot]
            dy = {'L': y - cy, 'R': y - cy, 'D': H - bb, 'U': -t}[rot]
            fp.SetPosition(V(x + dx, y + dy))
        else:
            fp.SetPosition(V(x, y)); fp.SetOrientationDegrees(rot)
            if side == 'B': fp.Flip(fp.GetPosition(), False)
    placed[prt['ref']] = fp
    # nets
    for pad in fp.Pads():
        num = pad.GetNumber()
        key = int(num) if num.isdigit() else num
        nn = prt['pins'].get(key, prt['pins'].get(num, ''))
        n = net(nn)
        if n is not None: pad.SetNet(n)
    if prt.get('dnp'): fp.SetAttributes(fp.GetAttributes() | pcbnew.FP_EXCLUDE_FROM_BOM)

# Pololu: rotate so its pin edge faces the Pi header (top), VOUT end toward the header's 5V pins (left)
u1 = placed['U1']; x0, y0 = D.P[[p['ref'] for p in D.P].index('U1')]['place'][:2]
best = None
for rot in (0, 90, 180, 270):
    u1.SetOrientationDegrees(rot); u1.SetPosition(V(0, 0))
    b = crt_bbox(u1)
    u1.SetPosition(V(x0 - (pcbnew.ToMM(b.GetLeft()) - OX), y0 - (pcbnew.ToMM(b.GetTop()) - OY)))
    vout = [L(p.GetPosition()) for p in u1.Pads() if p.GetNumber() in ('11', '12')]
    vin = [L(p.GetPosition()) for p in u1.Pads() if p.GetNumber() in ('5', '6')]
    score = math.dist(vout[0], (8.37, 2.23)) + 0.3 * vout[0][1]
    if best is None or score < best[0]: best = (score, rot)
rot = best[1]; u1.SetOrientationDegrees(rot); u1.SetPosition(V(0, 0)); b = crt_bbox(u1)
u1.SetPosition(V(x0 - (pcbnew.ToMM(b.GetLeft()) - OX), y0 - (pcbnew.ToMM(b.GetTop()) - OY)))

# ------------------------------------------------------------------ zones
ISO_RECT = [(54.0, 32.4), (65, 32.4), (65, 49.4), (54.0, 49.4)]
def zone(layer, netname, pts, prio=0, holes=()):
    z = pcbnew.ZONE(board); z.SetLayer(layer); z.SetNet(net(netname)); z.SetAssignedPriority(prio)
    ol = z.Outline(); ol.NewOutline()
    for (x, y) in pts: ol.Append(mm(OX + x), mm(OY + y))
    z.SetMinThickness(mm(0.2)); z.SetThermalReliefGap(mm(0.3)); z.SetThermalReliefSpokeWidth(mm(0.4))
    z.SetLocalClearance(mm(0.3)); z.SetPadConnection(pcbnew.ZONE_CONNECTION_THERMAL)
    z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
    board.Add(z); return z
FULL = [(0.3, 0.3), (W - 0.3, 0.3), (W - 0.3, H - 0.3), (0.3, H - 0.3)]
# main GND everywhere except the isolated corner (cut out with a 1.5 mm gap)
gap = 1.2
GND_PTS = [(0.3, 0.3), (W - 0.3, 0.3), (W - 0.3, ISO_RECT[0][1] - gap), (ISO_RECT[0][0] - gap, ISO_RECT[0][1] - gap),
           (ISO_RECT[0][0] - gap, ISO_RECT[2][1] + gap), (W - 0.3, ISO_RECT[2][1] + gap), (W - 0.3, H - 0.3), (0.3, H - 0.3)]
for lyr in (pcbnew.In1_Cu, pcbnew.In2_Cu):
    zone(lyr, 'GND', GND_PTS)
    zone(lyr, 'GND_ISO', [(ISO_RECT[0][0] + 0.6, ISO_RECT[0][1]), (W - 1.0, ISO_RECT[0][1]), (W - 1.0, ISO_RECT[2][1]), (ISO_RECT[0][0] + 0.6, ISO_RECT[2][1])])

# permanent "no copper pour" areas on every copper layer
ALL_CU = [pcbnew.F_Cu, pcbnew.In1_Cu, pcbnew.In2_Cu, pcbnew.B_Cu]
def no_pour(pts=None, circle=None, name=''):
    ka = pcbnew.ZONE(board); ka.SetIsRuleArea(True); ka.SetZoneName(name)
    ls = pcbnew.LSET()
    for l in ALL_CU: ls.AddLayer(l)
    ka.SetLayerSet(ls)
    ka.SetDoNotAllowCopperPour(True); ka.SetDoNotAllowTracks(False); ka.SetDoNotAllowVias(False)
    ka.SetDoNotAllowPads(False); ka.SetDoNotAllowFootprints(False)
    if circle:
        cx, cy, r = circle
        pts = [(cx + r * math.cos(2 * math.pi * i / 32), cy + r * math.sin(2 * math.pi * i / 32)) for i in range(32)]
    ol = ka.Outline(); ol.NewOutline()
    for (x, y) in pts: ol.Append(mm(OX + x), mm(OY + y))
    board.Add(ka)
# no ground of either side under the ADM2587E body: the package is the barrier
no_pour([(47.8, 32.6), (55.0, 32.6), (55.0, 45.8), (47.8, 45.8)], name='U9 barrier')
# keep pours away from the mounting hardware (M2.5 standoffs / screw heads)
for (hx, hy), r in (((3.5, 3.5), 3.0), ((61.5, 3.5), 3.0), ((3.5, 52.5), 3.0), ((61.5, 52.5), 4.5)):
    no_pour(circle=(hx, hy, r), name='hole keepout')

# ------------------------------------------------------------------ silkscreen notes
def silk(txt, x, y, size=1.0, layer=pcbnew.F_SilkS, rot=0):
    t = pcbnew.PCB_TEXT(board); t.SetText(txt); t.SetLayer(layer); t.SetPosition(V(x, y))
    t.SetTextSize(pcbnew.VECTOR2I(mm(size), mm(size))); t.SetTextThickness(mm(size * 0.15))
    t.SetTextAngle(pcbnew.EDA_ANGLE(rot, pcbnew.DEGREES_T))
    if layer == pcbnew.B_SilkS: t.SetMirrored(True)
    board.Add(t)
silk('SPIDER HAT v0.2', 22.0, 48.6, 1.0)
silk('ISOLATED', 61.3, 31.4, 0.8)

board.Save(PCB)

# ------------------------------------------------------------------ project file with net classes
pro = json.load(open('/usr/share/kicad/template/kicad.kicad_pro'))
classes = [{"name": "Default", "clearance": 0.15, "track_width": 0.15, "via_diameter": 0.6, "via_drill": 0.3,
            "diff_pair_gap": 0.25, "diff_pair_width": 0.2, "microvia_diameter": 0.3, "microvia_drill": 0.1,
            "wire_width": 6, "bus_width": 12, "line_style": 0, "schematic_color": "rgba(0, 0, 0, 0.000)", "pcb_color": "rgba(0, 0, 0, 0.000)"}]
patterns = []
for name, c in D.NETCLASSES.items():
    d = dict(classes[0]); d.update(name=name, clearance=c['clearance'], track_width=c['width'],
                                   via_diameter=0.8 if c['width'] >= 0.6 else 0.6, via_drill=0.4 if c['width'] >= 0.6 else 0.3)
    classes.append(d)
    patterns += [{"netclass": name, "pattern": n} for n in c['nets']]
    # schematic local labels name these nets "/NAME"; match both spellings
    patterns += [{"netclass": name, "pattern": "/" + n} for n in c['nets']]
pro.setdefault('net_settings', {})
rules = pro['board']['design_settings']['rules']
rules.update(min_copper_edge_clearance=0.3, min_clearance=0.127, min_track_width=0.127, min_connection=0.127,
             min_via_diameter=0.5, min_through_hole_diameter=0.3, min_hole_clearance=0.25, min_hole_to_hole=0.25)
pro['net_settings'].update({"classes": classes, "meta": {"version": 3}, "netclass_patterns": patterns, "netclass_assignments": None})
json.dump(pro, open(PCB.replace('.kicad_pcb', '.kicad_pro'), 'w'), indent=2)
# custom rule: keep logic-side copper well away from the isolated RS485 side
DRU = '''(version 1)
(rule "isolation barrier"
  (constraint clearance (min 1.0mm))
  (condition "A.NetClass == 'ISO' && B.NetClass != 'ISO' && B.Type != 'Hole'"))
(rule "isolated copper clear of the grounded standoffs"
  (layer outer)
  (constraint hole_clearance (min 2.6mm))
  (condition "A.Pad_Type == 'NPTH, mechanical' && B.NetClass == 'ISO'"))
'''
open(PCB.replace('.kicad_pcb', '.kicad_dru'), 'w').write(DRU)
print('saved', PCB, 'U1 rot', rot)
for ref in ('U1', 'J9'):
    fp = placed[ref]
    print(ref, [(p.GetNumber(), tuple(round(v, 2) for v in L(p.GetPosition()))) for p in fp.Pads() if p.GetNumber() in ('1', '2', '5', '11', '12')])
