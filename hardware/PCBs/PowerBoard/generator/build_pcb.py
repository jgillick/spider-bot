"""Build spider_powerboard.kicad_pcb from design.py: outline, parts, hand routes, pours, rules."""
import sys, os, json, math
import pcbnew
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design as D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'out'); os.makedirs(OUT, exist_ok=True)
PCB = os.path.abspath(os.path.join(OUT, 'spider_powerboard.kicad_pcb'))
OX, OY = 60.0, 80.0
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

def fp_rect(fp, layer, x0, y0, x1, y1, w):
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        s = pcbnew.FP_SHAPE(fp); s.SetShape(pcbnew.SHAPE_T_SEGMENT); s.SetLayer(layer); s.SetWidth(mm(w))
        s.SetStart0(pcbnew.VECTOR2I(mm(a[0]), mm(a[1]))); s.SetEnd0(pcbnew.VECTOR2I(mm(b[0]), mm(b[1]))); fp.Add(s)
def fp_circle(fp, layer, x, y, rad, w):
    c = pcbnew.FP_SHAPE(fp); c.SetShape(pcbnew.SHAPE_T_CIRCLE); c.SetLayer(layer); c.SetWidth(mm(w))
    c.SetCenter0(pcbnew.VECTOR2I(mm(x), mm(y))); c.SetEnd0(pcbnew.VECTOR2I(mm(x + rad), mm(y))); fp.Add(c)

def wire2(dx, dy):
    """Two plated holes for soldered 8-12 AWG leads; pad 1 = + (square) at the origin, pad 2 = - at (dx, dy)."""
    fp = pcbnew.FOOTPRINT(board); fp.SetFPID(pcbnew.LIB_ID('spider', f'WirePads_8AWG_2x_{dx:g}_{dy:g}'))
    for num, x, y in (('1', 0.0, 0.0), ('2', dx, dy)):
        p = pcbnew.PAD(fp); p.SetAttribute(pcbnew.PAD_ATTRIB_PTH)
        p.SetShape(pcbnew.PAD_SHAPE_ROUNDRECT if num == '1' else pcbnew.PAD_SHAPE_CIRCLE)
        if num == '1': p.SetRoundRectRadiusRatio(0.25)
        p.SetSize(pcbnew.VECTOR2I(mm(D.WIRE['pad']), mm(D.WIRE['pad']))); p.SetDrillSize(pcbnew.VECTOR2I(mm(D.WIRE['drill']), mm(D.WIRE['drill'])))
        p.SetLayerSet(pcbnew.PAD.PTHMask()); p.SetNumber(num)
        p.SetPos0(pcbnew.VECTOR2I(mm(x), mm(y))); p.SetPosition(pcbnew.VECTOR2I(mm(x), mm(y))); fp.Add(p)
        rr = D.WIRE['pad'] / 2 + 0.25
        fp_circle(fp, pcbnew.F_CrtYd, x, y, rr, 0.05); fp_circle(fp, pcbnew.F_Fab, x, y, rr - 0.25, 0.1)
    return fp

def fuse3557():
    """Keystone 3557-2 vertical "2 in 1" blade fuse holder: 4 pins, 13.5 x 3.4 mm, body 19.8 x 6.8 x 7.4 mm.
    Pads numbered like KiCad's blade-holder footprints: two pads '1' at x = 0, two pads '2' at x = pitch."""
    F = D.FUSE; L, Wd, _ = F['body']
    fp = pcbnew.FOOTPRINT(board); fp.SetFPID(pcbnew.LIB_ID('spider', 'Fuseholder_Blade_Keystone_3557-2'))
    for num, x in (('1', 0.0), ('2', F['pitch'])):
        for y in (0.0, F['row']):
            p = pcbnew.PAD(fp); p.SetAttribute(pcbnew.PAD_ATTRIB_PTH); p.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
            p.SetSize(pcbnew.VECTOR2I(mm(F['pad']), mm(F['pad']))); p.SetDrillSize(pcbnew.VECTOR2I(mm(F['drill']), mm(F['drill'])))
            p.SetLayerSet(pcbnew.PAD.PTHMask()); p.SetNumber(num)
            p.SetPos0(pcbnew.VECTOR2I(mm(x), mm(y))); p.SetPosition(pcbnew.VECTOR2I(mm(x), mm(y))); fp.Add(p)
    x0, x1 = F['pitch'] / 2 - L / 2, F['pitch'] / 2 + L / 2
    y0, y1 = F['row'] / 2 - Wd / 2, F['row'] / 2 + Wd / 2
    fp_rect(fp, pcbnew.F_Fab, x0, y0, x1, y1, 0.1)
    fp_rect(fp, pcbnew.F_CrtYd, x0 - 0.25, y0 - 0.25, x1 + 0.25, y1 + 0.25, 0.05)
    fp_rect(fp, pcbnew.F_SilkS, x0 - 0.12, y0 - 0.12, x1 + 0.12, y1 + 0.12, 0.12)
    return fp

def mhole(drill=3.2, tight=False):
    """M3 clearance hole, no copper; courtyard = screw head (5.5 mm) + margin.
    tight: between two chamfered XT60 housings, where the rectangular library courtyards would overlap; no courtyard drawn."""
    fp = pcbnew.FOOTPRINT(board); fp.SetFPID(pcbnew.LIB_ID('spider', 'MountingHole_M2.5_tight' if tight else 'MountingHole_M3_head'))
    p = pcbnew.PAD(fp); p.SetAttribute(pcbnew.PAD_ATTRIB_NPTH); p.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
    p.SetSize(pcbnew.VECTOR2I(mm(drill), mm(drill))); p.SetDrillSize(pcbnew.VECTOR2I(mm(drill), mm(drill)))
    p.SetLayerSet(pcbnew.PAD.UnplatedHoleMask()); p.SetNumber(''); fp.Add(p)
    if not tight: fp_circle(fp, pcbnew.F_CrtYd, 0, 0, 2.9, 0.05)
    fp_circle(fp, pcbnew.F_Fab, 0, 0, 2.25 if tight else 2.75, 0.1)
    return fp

def load_fp(spec):
    if spec.startswith('WIRE2:'): return wire2(*[float(v) for v in spec.split(':')[1:]])
    if spec == 'FUSE3557': return fuse3557()
    if spec.startswith('MHOLE_'):
        h = D.HOLES[int(spec.split('_')[1]) - 1]
        return mhole(drill=h[3], tight=h[4] != 'M3')
    lib, name = spec.split(':')
    fp = pcbnew.FootprintLoad(f'{FPDIR}/{lib}.pretty', name)
    if fp is None: raise SystemExit(f'footprint not found: {spec}')
    fp.SetFPID(pcbnew.LIB_ID(lib, name))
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
        name = prt['pins'].get(key, prt['pins'].get(num))
        if prt['sym'] is not None and num not in ('', 'MP'):
            assert name, f"{prt['ref']} pad {num} has no net in design.py"
        n = net(name or '')
        if n is not None: pad.SetNet(n)
    if prt['sym'] is None:
        fp.SetAttributes(fp.GetAttributes() | pcbnew.FP_EXCLUDE_FROM_BOM | pcbnew.FP_EXCLUDE_FROM_POS_FILES)
    if prt['ref'] in D.SOLID_REFS:      # power joints: solid to the pours (needs a hot iron)
        for pad in fp.Pads():
            if pad.GetNetname(): pad.SetZoneConnection(pcbnew.ZONE_CONNECTION_FULL)
    if prt['fp'] == D.SOCKET_FP:            # square pad = + everywhere on this board (the library footprint squares pad 1)
        for pad in fp.Pads():
            plus = pad.GetNetname().startswith('LEG')
            pad.SetShape(pcbnew.PAD_SHAPE_ROUNDRECT if plus else pcbnew.PAD_SHAPE_CIRCLE)
            if plus: pad.SetRoundRectRadiusRatio(0.25)
    placed[prt['ref']] = fp

def pad_xy(ref, num):
    for p in placed[ref].Pads():
        if p.GetNumber() == str(num): return L(p.GetPosition())
    raise KeyError((ref, num))

# ------------------------------------------------------------------ routes
cls_w = {n: c['width'] for c in D.NETCLASSES.values() for n in c['nets']}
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
def zone(layer, netname, rect, prio=0):
    x0, y0, x1, y1 = rect
    z = pcbnew.ZONE(board); z.SetLayer(pcbnew.F_Cu if layer == 'F' else pcbnew.B_Cu); z.SetNet(net(netname)); z.SetAssignedPriority(prio)
    ol = z.Outline(); ol.NewOutline()
    for (x, y) in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)): ol.Append(mm(OX + x), mm(OY + y))
    z.SetMinThickness(mm(0.3)); z.SetThermalReliefGap(mm(0.5)); z.SetThermalReliefSpokeWidth(mm(1.0))
    z.SetLocalClearance(mm(0.6)); z.SetPadConnection(pcbnew.ZONE_CONNECTION_THERMAL)
    z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
    board.Add(z); return z
for (layer, netname, rect, prio) in D.ZONES: zone(layer, netname, rect, prio)

def keepout(cx, cy, rad):
    ka = pcbnew.ZONE(board); ka.SetIsRuleArea(True); ka.SetZoneName('hole keepout')
    ls = pcbnew.LSET(); ls.AddLayer(pcbnew.F_Cu); ls.AddLayer(pcbnew.B_Cu); ka.SetLayerSet(ls)
    ka.SetDoNotAllowCopperPour(True); ka.SetDoNotAllowTracks(True); ka.SetDoNotAllowVias(True)
    ka.SetDoNotAllowPads(False); ka.SetDoNotAllowFootprints(False)
    ol = ka.Outline(); ol.NewOutline()
    for i in range(32):
        a = 2 * math.pi * i / 32; ol.Append(mm(OX + cx + rad * math.cos(a)), mm(OY + cy + rad * math.sin(a)))
    board.Add(ka)
for (hx, hy, hr, *_) in D.HOLES: keepout(hx, hy, hr)

# ------------------------------------------------------------------ silkscreen
def silk(txt, x, y, size=1.0, layer=pcbnew.F_SilkS):
    t = pcbnew.PCB_TEXT(board); t.SetText(txt); t.SetLayer(layer); t.SetPosition(V(x, y))
    t.SetTextSize(pcbnew.VECTOR2I(mm(size), mm(size))); t.SetTextThickness(mm(max(0.15, size * 0.15)))
    if layer == pcbnew.B_SilkS: t.SetMirrored(True)
    board.Add(t)
for (txt, x, y, sz) in D.SILK_TOP: silk(txt, x, y, sz)
for (txt, x, y, sz) in D.SILK_BOT: silk(txt, x, y, sz, layer=pcbnew.B_SilkS)
# references live on the assembly drawing (F.Fab); values hidden
prt_fp = {p['ref']: p['fp'] for p in D.P}
for fp in placed.values():
    fp.Reference().SetLayer(pcbnew.F_Fab); fp.Reference().SetTextSize(pcbnew.VECTOR2I(mm(1.0), mm(1.0)))
    fp.Reference().SetTextThickness(mm(0.15)); fp.Reference().SetPosition(fp.GetPosition() if prt_fp.get(fp.GetReference(), '').startswith('WIRE2') else fp.GetBoundingBox(False, False).Centre())
    fp.Reference().SetTextAngle(pcbnew.EDA_ANGLE(0, pcbnew.DEGREES_T))
    fp.Value().SetLayer(pcbnew.F_Fab); fp.Value().SetVisible(False)
board.Save(PCB)
# the board's own footprints, as a library the schematic's footprint fields point at
LIBDIR = os.path.join(OUT, 'spider.pretty'); os.makedirs(LIBDIR, exist_ok=True)
for f in os.listdir(LIBDIR): os.remove(os.path.join(LIBDIR, f))
seen = set()
for fp in placed.values():
    fid = fp.GetFPID()
    if str(fid.GetLibNickname()) == 'spider' and str(fid.GetLibItemName()) not in seen:
        seen.add(str(fid.GetLibItemName())); pcbnew.FootprintSave(LIBDIR, fp)
open(os.path.join(OUT, 'fp-lib-table'), 'w').write('(fp_lib_table\n  (lib (name "spider")(type "KiCad")(uri "${KIPRJMOD}/spider.pretty")(options "")(descr "PowerBoard footprints"))\n)\n')
FPIDS = {ref: f'{fp.GetFPID().GetLibNickname()}:{fp.GetFPID().GetLibItemName()}' for ref, fp in placed.items()}
json.dump(FPIDS, open(os.path.join(OUT, 'fpids.json'), 'w'), indent=1)
json.dump({ref: [[str(p.GetNumber()), p.GetNetname(), *L(p.GetPosition())] for p in fp.Pads()] for ref, fp in placed.items()},
          open(os.path.join(OUT, 'pads.json'), 'w'), indent=1)

# ------------------------------------------------------------------ project: net classes and rules
pro = json.load(open('/usr/share/kicad/template/kicad.kicad_pro'))
base = {"name": "Default", "clearance": 0.2, "track_width": 0.25, "via_diameter": 0.6, "via_drill": 0.3,
        "diff_pair_gap": 0.25, "diff_pair_width": 0.2, "microvia_diameter": 0.3, "microvia_drill": 0.1,
        "wire_width": 6, "bus_width": 12, "line_style": 0, "schematic_color": "rgba(0, 0, 0, 0.000)",
        "pcb_color": "rgba(0, 0, 0, 0.000)"}
classes = [base]; patterns = []
for name, c in D.NETCLASSES.items():
    d = dict(base); d.update(name=name, clearance=c['clearance'], track_width=c['width'], via_diameter=0.8, via_drill=0.4)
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
