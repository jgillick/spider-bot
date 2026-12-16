"""Build legboard.kicad_pcb from design.py: outline, parts, hand routes, pours, rules."""
import sys, os, json, math
import pcbnew
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design as D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'out'); os.makedirs(OUT, exist_ok=True)
PCB = os.path.abspath(os.path.join(OUT, 'legboard.kicad_pcb'))
OX, OY = 100.0, 100.0
FPDIR = '/usr/share/kicad/footprints'
mm = pcbnew.FromMM
def V(x, y): return pcbnew.VECTOR2I(mm(OX + x), mm(OY + y))
def L(p): return (round(pcbnew.ToMM(p.x) - OX, 4), round(pcbnew.ToMM(p.y) - OY, 4))

board = pcbnew.BOARD()
board.SetCopperLayerCount(2)
ds = board.GetDesignSettings()
ds.m_TrackMinWidth = mm(0.15); ds.m_ViasMinSize = mm(0.5); ds.m_MinThroughDrill = mm(0.3)
ds.m_MinClearance = mm(0.15); ds.m_CopperEdgeClearance = mm(0.5); ds.m_HoleClearance = mm(0.25)
W, H, r = D.BOARD_W, D.BOARD_H, D.CORNER_R

# ------------------------------------------------------------------ outline
def edge_line(a, b):
    s = pcbnew.PCB_SHAPE(board); s.SetShape(pcbnew.SHAPE_T_SEGMENT)
    s.SetStart(V(*a)); s.SetEnd(V(*b)); s.SetLayer(pcbnew.Edge_Cuts); s.SetWidth(mm(0.1)); board.Add(s)
def edge_arc(c, start, angle):
    s = pcbnew.PCB_SHAPE(board); s.SetShape(pcbnew.SHAPE_T_ARC)
    s.SetCenter(V(*c)); s.SetStart(V(*start)); s.SetArcAngleAndEnd(pcbnew.EDA_ANGLE(angle, pcbnew.DEGREES_T), True)
    s.SetLayer(pcbnew.Edge_Cuts); s.SetWidth(mm(0.1)); board.Add(s)
edge_line((r, 0), (W - r, 0)); edge_line((W, r), (W, H - r)); edge_line((W - r, H), (r, H)); edge_line((0, H - r), (0, r))
edge_arc((W - r, r), (W - r, 0), 90); edge_arc((W - r, H - r), (W, H - r), 90)
edge_arc((r, H - r), (r, H), 90); edge_arc((r, r), (0, r), 90)

nets = {}
def net(name):
    if not name: return None
    if name not in nets:
        n = pcbnew.NETINFO_ITEM(board, name); board.Add(n); nets[name] = n
    return nets[name]

# ------------------------------------------------------------------ XT30PW(2+2)-M footprint
def fp_line(fp, layer, a, b, w):
    s = pcbnew.FP_SHAPE(fp); s.SetShape(pcbnew.SHAPE_T_SEGMENT); s.SetLayer(layer); s.SetWidth(mm(w))
    s.SetStart0(pcbnew.VECTOR2I(mm(a[0]), mm(a[1]))); s.SetEnd0(pcbnew.VECTOR2I(mm(b[0]), mm(b[1]))); fp.Add(s)
def fp_rect(fp, layer, x0, y0, x1, y1, w):
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        fp_line(fp, layer, a, b, w)
def fp_text(fp, txt, x, y, size, layer=pcbnew.F_SilkS):
    t = pcbnew.FP_TEXT(fp); t.SetText(txt); t.SetLayer(layer); t.SetPos0(pcbnew.VECTOR2I(mm(x), mm(y)))
    t.SetTextSize(pcbnew.VECTOR2I(mm(size), mm(size))); t.SetTextThickness(mm(0.15)); fp.Add(t)

def xt30_2p2():
    """Origin = pad 1. Mating face at y = +XT30_FACE (board edge). Geometry from Amass's installation
    drawing for XT30PW(2+2)-M: power pins 1.9 mm holes 5.00 mm apart; signal pins 0.6 mm square
    (1.0 mm holes) at x = 8.85, y = 1.23 / 3.23. Power pads 3.0 mm for annular ring."""
    fp = pcbnew.FOOTPRINT(board); fp.SetFPID(pcbnew.LIB_ID('spider', 'AMASS_XT30PW-2+2-M_Horizontal'))
    sx, s3, s4 = D.XT30_SIG
    for num, x, y, d, drill in (('1', 0.0, 0.0, 3.0, 1.9), ('2', D.XT30_P2, 0.0, 3.0, 1.9),
                                ('3', sx, s3, 1.6, 1.0), ('4', sx, s4, 1.6, 1.0)):
        p = pcbnew.PAD(fp); p.SetAttribute(pcbnew.PAD_ATTRIB_PTH)
        p.SetShape(pcbnew.PAD_SHAPE_RECT if num == '1' else pcbnew.PAD_SHAPE_CIRCLE)
        if num == '1': p.SetShape(pcbnew.PAD_SHAPE_ROUNDRECT); p.SetRoundRectRadiusRatio(0.25)
        p.SetSize(pcbnew.VECTOR2I(mm(d), mm(d))); p.SetDrillSize(pcbnew.VECTOR2I(mm(drill), mm(drill)))
        p.SetLayerSet(pcbnew.PAD.PTHMask()); p.SetNumber(num)
        p.SetPos0(pcbnew.VECTOR2I(mm(x), mm(y))); p.SetPosition(pcbnew.VECTOR2I(mm(x), mm(y))); fp.Add(p)
    # body ~14 mm wide, 15.5 mm over the latch ears, 5.2 mm tall; face at y = XT30_FACE
    F = D.XT30_FACE
    fp_rect(fp, pcbnew.F_Fab, -2.70, 2.86, 11.30, F, 0.1)
    fp_rect(fp, pcbnew.F_CrtYd, -3.90, -1.75, 12.50, F + 0.25, 0.05)
    for a, b in (((-2.85, 4.2), (-2.85, 8.9)), ((11.45, 4.2), (11.45, 8.9)),
                 ((-2.85, 8.9), (-3.65, 8.9)), ((-3.65, 8.9), (-3.65, 10.9)), ((-3.65, 10.9), (-2.85, 10.9)),
                 ((11.45, 8.9), (12.25, 8.9)), ((12.25, 8.9), (12.25, 10.9)), ((12.25, 10.9), (11.45, 10.9)),
                 ((-2.85, 2.7), (7.5, 2.7)), ((10.4, 4.6), (11.45, 4.6))):
        fp_line(fp, pcbnew.F_SilkS, a, b, 0.15)
    return fp

def pigtail():
    """Two plated holes for 16 AWG leads (pad 1 = +, pad 2 = -)."""
    fp = pcbnew.FOOTPRINT(board); fp.SetFPID(pcbnew.LIB_ID('spider', 'Pigtail_16AWG_2x'))
    P_ = D.PIGTAIL
    for num, x in (('1', 0.0), ('2', P_['x_gnd'] - P_['x_vbat'])):
        p = pcbnew.PAD(fp); p.SetAttribute(pcbnew.PAD_ATTRIB_PTH)
        p.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
        p.SetSize(pcbnew.VECTOR2I(mm(P_['pad']), mm(P_['pad']))); p.SetDrillSize(pcbnew.VECTOR2I(mm(P_['drill']), mm(P_['drill'])))
        p.SetLayerSet(pcbnew.PAD.PTHMask()); p.SetNumber(num)
        p.SetPos0(pcbnew.VECTOR2I(mm(x), 0)); p.SetPosition(pcbnew.VECTOR2I(mm(x), 0)); fp.Add(p)
    r = P_['pad'] / 2 + 0.25; dx = P_['x_gnd'] - P_['x_vbat']
    fp_rect(fp, pcbnew.F_CrtYd, -r, -r, dx + r, r, 0.05)
    fp_rect(fp, pcbnew.F_Fab, -r + 0.25, -r + 0.25, dx + r - 0.25, r - 0.25, 0.1)
    return fp

def mhole():
    """M3 clearance hole, no copper; courtyard = screw head (5.5 mm) + margin."""
    fp = pcbnew.FOOTPRINT(board); fp.SetFPID(pcbnew.LIB_ID('spider', 'MountingHole_M3_head'))
    p = pcbnew.PAD(fp); p.SetAttribute(pcbnew.PAD_ATTRIB_NPTH); p.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
    p.SetSize(pcbnew.VECTOR2I(mm(3.2), mm(3.2))); p.SetDrillSize(pcbnew.VECTOR2I(mm(3.2), mm(3.2)))
    p.SetLayerSet(pcbnew.PAD.UnplatedHoleMask()); p.SetNumber(''); fp.Add(p)
    for layer, rad, w in ((pcbnew.F_CrtYd, 2.9, 0.05), (pcbnew.F_Fab, 2.75, 0.1)):
        c = pcbnew.FP_SHAPE(fp); c.SetShape(pcbnew.SHAPE_T_CIRCLE); c.SetLayer(layer); c.SetWidth(mm(w))
        c.SetCenter0(pcbnew.VECTOR2I(0, 0)); c.SetEnd0(pcbnew.VECTOR2I(mm(rad), 0)); fp.Add(c)
    return fp

def load_fp(spec):
    if spec == 'XT30PW22M': return xt30_2p2()
    if spec == 'PIGTAIL16': return pigtail()
    if spec == 'MHOLE_M3': return mhole()
    lib, name = spec.split(':')
    fp = pcbnew.FootprintLoad(f'{FPDIR}/{lib}.pretty', name)
    if fp is None: raise SystemExit(f'footprint not found: {spec}')
    return fp

# ------------------------------------------------------------------ place
placed = {}
for prt in D.P:
    fp = load_fp(prt['fp'])
    fp.SetReference(prt['ref']); fp.SetValue(prt['value'])
    board.Add(fp)
    x, y, rot = prt['place']
    fp.SetPosition(V(x, y)); fp.SetOrientationDegrees(rot)
    for pad in fp.Pads():
        num = pad.GetNumber()
        key = int(num) if num.isdigit() else num
        n = net(prt['pins'].get(key, prt['pins'].get(num, '')))
        if n is not None: pad.SetNet(n)
    if prt['sym'] is None:
        fp.SetAttributes(fp.GetAttributes() | pcbnew.FP_EXCLUDE_FROM_BOM | pcbnew.FP_EXCLUDE_FROM_POS_FILES)
    if prt['ref'] in ('J1', 'J2', 'J3', 'J4'):      # power pins and pigtail: solid to the pours (needs a hot iron)
        for pad in fp.Pads():
            if pad.GetNetname() in ('VBAT', 'GND'): pad.SetZoneConnection(pcbnew.ZONE_CONNECTION_FULL)
    placed[prt['ref']] = fp

def pad_xy(ref, num):
    for p in placed[ref].Pads():
        if p.GetNumber() == str(num): return L(p.GetPosition())
    raise KeyError((ref, num))

# ------------------------------------------------------------------ routes
cls_w = {}
for c in D.NETCLASSES.values():
    for n in c['nets']: cls_w[n] = c['width']
def track(netname, layer, a, b, w):
    t = pcbnew.PCB_TRACK(board); t.SetStart(V(*a)); t.SetEnd(V(*b)); t.SetWidth(mm(w))
    t.SetLayer(pcbnew.F_Cu if layer == 'F' else pcbnew.B_Cu); t.SetNet(net(netname)); board.Add(t)
for rt in D.ROUTES:
    pts = [pad_xy(*p) if isinstance(p[0], str) else p for p in rt['pts']]
    w = rt['w'] or cls_w.get(rt['net'], 0.25)
    for a, b in zip(pts, pts[1:]):
        if a != b: track(rt['net'], rt['layer'], a, b, w)
for v in D.VIAS:
    via = pcbnew.PCB_VIA(board); via.SetPosition(V(v['x'], v['y'])); via.SetWidth(mm(v['d'])); via.SetDrill(mm(v['drill']))
    via.SetNet(net(v['net'])); board.Add(via)

# ------------------------------------------------------------------ pours and keepouts
def zone(layer, netname, pts, prio=0, spoke=0.5):
    z = pcbnew.ZONE(board); z.SetLayer(layer); z.SetNet(net(netname)); z.SetAssignedPriority(prio)
    ol = z.Outline(); ol.NewOutline()
    for (x, y) in pts: ol.Append(mm(OX + x), mm(OY + y))
    z.SetMinThickness(mm(0.3)); z.SetThermalReliefGap(mm(0.5)); z.SetThermalReliefSpokeWidth(mm(spoke))
    z.SetLocalClearance(mm(0.3)); z.SetPadConnection(pcbnew.ZONE_CONNECTION_THERMAL)
    z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
    board.Add(z); return z
# VBAT plane on the whole top, GND plane on the whole bottom (islands removed)
zone(pcbnew.F_Cu, 'VBAT', [(0.8, 0.8), (W - 0.8, 0.8), (W - 0.8, D.Y_PAD + 1.9), (0.8, D.Y_PAD + 1.9)], spoke=1.5)   # stops above the CAN trunk
zone(pcbnew.B_Cu, 'GND', [(0.8, 0.8), (W - 0.8, 0.8), (W - 0.8, H - 0.8), (0.8, H - 0.8)], spoke=1.5)

def keepout(cx, cy, rad):
    ka = pcbnew.ZONE(board); ka.SetIsRuleArea(True); ka.SetZoneName('hole keepout')
    ls = pcbnew.LSET(); ls.AddLayer(pcbnew.F_Cu); ls.AddLayer(pcbnew.B_Cu); ka.SetLayerSet(ls)
    ka.SetDoNotAllowCopperPour(True); ka.SetDoNotAllowTracks(True); ka.SetDoNotAllowVias(True)
    ka.SetDoNotAllowPads(False); ka.SetDoNotAllowFootprints(False)
    ol = ka.Outline(); ol.NewOutline()
    for i in range(32):
        a = 2 * math.pi * i / 32; ol.Append(mm(OX + cx + rad * math.cos(a)), mm(OY + cy + rad * math.sin(a)))
    board.Add(ka)
for (hx, hy) in D.HOLES: keepout(hx, hy, D.HOLE_KEEPOUT_R)

# ------------------------------------------------------------------ silkscreen
def silk(txt, x, y, size=1.0, rot=0, layer=pcbnew.F_SilkS, bold=False):
    t = pcbnew.PCB_TEXT(board); t.SetText(txt); t.SetLayer(layer); t.SetPosition(V(x, y))
    t.SetTextSize(pcbnew.VECTOR2I(mm(size), mm(size))); t.SetTextThickness(mm(max(0.15, size * 0.15)))
    t.SetTextAngle(pcbnew.EDA_ANGLE(rot, pcbnew.DEGREES_T)); t.SetBold(bold)
    if layer == pcbnew.B_SilkS: t.SetMirrored(True)
    board.Add(t)
for (txt, x, y, sz) in D.SILK_TOP: silk(txt, x, y, sz)
for (txt, x, y, sz) in D.SILK_BOT: silk(txt, x, y, sz, layer=pcbnew.B_SilkS)
# drop footprint silk that runs past the board edge (XT60 outline)
for fp in placed.values():
    for g in list(fp.GraphicalItems()):
        if g.GetLayer() == pcbnew.F_SilkS and hasattr(g, 'GetStart') and g.GetClass() == 'MGRAPHIC':
            ys = [L(g.GetStart())[1], L(g.GetEnd())[1]]
            if min(ys) < 0.3: fp.Remove(g)
# references live on the assembly drawing (F.Fab); values hidden
for fp in placed.values():
    fp.Reference().SetLayer(pcbnew.F_Fab); fp.Reference().SetTextSize(pcbnew.VECTOR2I(mm(0.8), mm(0.8)))
    fp.Reference().SetTextThickness(mm(0.12)); fp.Reference().SetPosition(fp.GetPosition())
    fp.Value().SetLayer(pcbnew.F_Fab); fp.Value().SetVisible(False)
board.Save(PCB)
json.dump({ref: {str(p.GetNumber()): L(p.GetPosition()) for p in fp.Pads()} for ref, fp in placed.items()},
          open(os.path.join(OUT, 'pads.json'), 'w'), indent=1)

# ------------------------------------------------------------------ project: net classes and rules
pro = json.load(open('/usr/share/kicad/template/kicad.kicad_pro'))
base = {"name": "Default", "clearance": 0.2, "track_width": 0.25, "via_diameter": 0.6, "via_drill": 0.3,
        "diff_pair_gap": 0.25, "diff_pair_width": 0.2, "microvia_diameter": 0.3, "microvia_drill": 0.1,
        "wire_width": 6, "bus_width": 12, "line_style": 0, "schematic_color": "rgba(0, 0, 0, 0.000)",
        "pcb_color": "rgba(0, 0, 0, 0.000)"}
classes = [base]; patterns = []
for name, c in D.NETCLASSES.items():
    d = dict(base); d.update(name=name, clearance=c['clearance'], track_width=c['width'],
                             via_diameter=0.8 if c['width'] >= 0.6 else 0.6, via_drill=0.4 if c['width'] >= 0.6 else 0.3)
    classes.append(d)
    patterns += [{"netclass": name, "pattern": n} for n in c['nets']] + [{"netclass": name, "pattern": "/" + n} for n in c['nets']]
pro.setdefault('net_settings', {})
pro['net_settings'].update({"classes": classes, "meta": {"version": 3}, "netclass_patterns": patterns, "netclass_assignments": None})
rules = pro['board']['design_settings']['rules']
rules.update(min_copper_edge_clearance=0.5, min_clearance=0.15, min_track_width=0.15, min_connection=0.15,
             min_via_diameter=0.5, min_through_hole_diameter=0.3, min_hole_clearance=0.25, min_hole_to_hole=0.25)
json.dump(pro, open(PCB.replace('.kicad_pcb', '.kicad_pro'), 'w'), indent=2)
open(PCB.replace('.kicad_pcb', '.kicad_dru'), 'w').write('''(version 1)
(rule "48 V clearance"
  (constraint clearance (min 0.6mm))
  (condition "A.NetClass == 'HV48' && B.Net != A.Net && B.Type != 'Hole'"))
''')
print('built', PCB)
