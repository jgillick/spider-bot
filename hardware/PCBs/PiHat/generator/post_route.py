"""Import the Freerouting session, add outer GND pours, fill zones, run DRC."""
import os, sys, json
import pcbnew
sys.path.insert(0, os.path.dirname(__file__))
import design as D
OUT = os.path.join(os.path.dirname(__file__), 'out')
src = os.path.join(OUT, 'spider_hat.kicad_pcb')
dst = os.path.join(OUT, 'spider_hat_routed.kicad_pcb')
OX = OY = 100.0
mm = pcbnew.FromMM

b = pcbnew.LoadBoard(src)
import re
def import_ses(board, path):
    txt = open(path).read()
    net_out = txt[txt.index('(network_out'):]
    layers = {board.GetLayerName(l): l for l in (pcbnew.F_Cu, pcbnew.In1_Cu, pcbnew.In2_Cu, pcbnew.B_Cu)}
    sc = 1e-4   # 0.1 um -> mm
    P = lambda x, y: pcbnew.VECTOR2I(mm(float(x) * sc), mm(-float(y) * sc))
    nw = nv = 0
    seen_vias = set(); seen_segs = set()
    for t in board.GetTracks():
        if t.GetClass() == 'PCB_VIA':
            X, Y = pcbnew.ToMM(t.GetPosition().x), pcbnew.ToMM(t.GetPosition().y)
            seen_vias.add((round(X * 1e4 / 100), round(-Y * 1e4 / 100)))
    # split per net
    for chunk in re.split(r'\n\s*\(net ', net_out)[1:]:
        first, body = chunk.split('\n', 1) if '\n' in chunk else (chunk, '')
        name = first.strip().strip('"')
        ni = board.FindNet(name)
        if ni is None: print('unknown net', name); continue
        for w in re.finditer(r'\(path\s+(\S+)\s+(\d+)\s+([-\d\s]+)\)', body):
            lyr, width, coords = w.group(1), int(w.group(2)), w.group(3).split()
            pts = list(zip(coords[0::2], coords[1::2]))
            for a, c in zip(pts, pts[1:]):
                k = (lyr, tuple(sorted([a, c])))
                if k in seen_segs or a == c: continue
                seen_segs.add(k)
                t = pcbnew.PCB_TRACK(board); t.SetStart(P(*a)); t.SetEnd(P(*c))
                t.SetWidth(mm(width * sc)); t.SetLayer(layers[lyr]); t.SetNet(ni); board.Add(t); nw += 1
        for v in re.finditer(r'\(via\s+"Via\[0-3\]_(\d+):(\d+)_um"\s+(-?\d+)\s+(-?\d+)', body):
            d, dr, x, y = int(v.group(1)), int(v.group(2)), v.group(3), v.group(4)
            key = (round(float(x) / 100), round(float(y) / 100))
            if key in seen_vias: continue
            seen_vias.add(key)
            via = pcbnew.PCB_VIA(board); via.SetPosition(P(x, y)); via.SetWidth(mm(d / 1000)); via.SetDrill(mm(dr / 1000))
            via.SetViaType(pcbnew.VIATYPE_THROUGH); via.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu); via.SetNet(ni); board.Add(via); nv += 1
    print('imported segments', nw, 'vias', nv)
for t in list(b.GetTracks()):
    if not t.IsLocked(): b.Delete(t)   # locked fan-out stays; the session carries the rest
import_ses(b, os.path.join(OUT, 'spider_hat.ses'))
# fix two capacitor reference designators routed under old names
for fp in b.GetFootprints():
    if fp.GetReference() == 'R4': fp.SetReference('C10')
    elif fp.GetReference() == 'R9': fp.SetReference('C16')

# tie the Pololu's duplicated pins together (they are joined on the module too)
u1 = [f for f in b.GetFootprints() if f.GetReference() == 'U1'][0]
upads = {p.GetNumber(): p for p in u1.Pads()}
for a, c in (('3', '4'), ('5', '6'), ('7', '8'), ('9', '10'), ('7', '9'), ('11', '12')):
    t = pcbnew.PCB_TRACK(b); t.SetStart(upads[a].GetPosition()); t.SetEnd(upads[c].GetPosition())
    t.SetWidth(mm(0.8)); t.SetLayer(pcbnew.B_Cu); t.SetNet(upads[a].GetNet()); b.Add(t)
# swap the bridged CAN-ground jumpers for the open version (same pad geometry)
for ref in ('JP2', 'JP4'):
    old = [f for f in b.GetFootprints() if f.GetReference() == ref][0]
    new = pcbnew.FootprintLoad('/usr/share/kicad/footprints/Jumper.pretty', 'SolderJumper-2_P1.3mm_Open_RoundedPad1.0x1.5mm')
    b.Add(new); new.SetReference(ref); new.SetValue('CANGND')
    new.SetOrientation(old.GetOrientation()); new.SetPosition(old.GetPosition())
    nets = {p.GetNumber(): p.GetNet() for p in old.Pads()}
    for p in new.Pads(): p.SetNet(nets[p.GetNumber()])
    b.Remove(old)
# close tiny gaps the router left between a pad and its track
b.BuildConnectivity()
for fp in b.GetFootprints():
    for pad in fp.Pads():
        if pad.GetNetCode() <= 0: continue
        pc = pad.GetPosition(); best = None
        for t in b.GetTracks():
            if t.GetNetCode() != pad.GetNetCode() or t.GetClass() != 'PCB_TRACK' or not pad.IsOnLayer(t.GetLayer()): continue
            for e in (t.GetStart(), t.GetEnd()):
                dd = (e - pc).EuclideanNorm()
                if best is None or dd < best[0]: best = (dd, e, t)
        if best and 0 < best[0] < mm(1.0) and not pad.HitTest(best[1]):
            dd, e, t = best
            nt = pcbnew.PCB_TRACK(b); nt.SetStart(e); nt.SetEnd(pc); nt.SetWidth(t.GetWidth()); nt.SetLayer(t.GetLayer()); nt.SetNet(pad.GetNet()); b.Add(nt)
            print('bridged gap', fp.GetReference(), pad.GetNumber(), round(pcbnew.ToMM(dd), 3))
# 5 V copper pour from the ideal-diode FET drain to the header 5 V pins (both outer layers)
q1 = [f for f in b.GetFootprints() if f.GetReference() == 'Q1'][0]
dy = max(pcbnew.ToMM(p.GetPosition().y) - OY for p in q1.Pads() if p.GetNet().GetNetname() == '5V') + 1.2
dx = max(pcbnew.ToMM(p.GetPosition().x) - OX for p in q1.Pads() if p.GetNet().GetNetname() == '5V') + 1.2
pts5 = [(0.6, 0.6), (12.4, 0.6), (12.4, 10.8), (0.6, 10.8)]   # one solid block, Q1 drain to header pins 2/4
for lyr in (pcbnew.F_Cu, pcbnew.B_Cu):
    z = pcbnew.ZONE(b); z.SetLayer(lyr); z.SetNet(b.FindNet('5V')); z.SetAssignedPriority(5)
    ol = z.Outline(); ol.NewOutline()
    for (x, y) in pts5: ol.Append(mm(OX + x), mm(OY + y))
    z.SetMinThickness(mm(0.25)); z.SetLocalClearance(mm(0.25)); z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL)
    b.Add(z)
# LM74700 EN tie (router left pin 3 open): run along the board edge to the FET source
def addtrack(pts, netname, w=0.3, layer=pcbnew.F_Cu):
    for a, c in zip(pts, pts[1:]):
        t = pcbnew.PCB_TRACK(b); t.SetStart(pcbnew.VECTOR2I(mm(OX + a[0]), mm(OY + a[1]))); t.SetEnd(pcbnew.VECTOR2I(mm(OX + c[0]), mm(OY + c[1])))
        t.SetWidth(mm(w)); t.SetLayer(layer); t.SetNet(b.FindNet(netname)); b.Add(t)
u2p = {p.GetNumber(): p for p in [f for f in b.GetFootprints() if f.GetReference() == 'U2'][0].Pads()}
ex, ey = pcbnew.ToMM(u2p['3'].GetPosition().x) - OX, pcbnew.ToMM(u2p['3'].GetPosition().y) - OY
pass  # EN tie is pre-routed (locked) in fanout.py
# nudge the hand-placed VISO via 0.18 mm off C27's pad (done after routing so the router input stays fixed)
for t in list(b.GetTracks()):
    if t.GetNetname() != 'VISO': continue
    for getter, setter in ((t.GetStart, t.SetStart), (t.GetEnd, t.SetEnd)):
        e = getter()
        if abs(pcbnew.ToMM(e.x) - 157.95) < 0.01 and abs(pcbnew.ToMM(e.y) - 145.9) < 0.01:
            setter(pcbnew.VECTOR2I(mm(157.95), mm(145.72)))
    if t.GetClass() == 'PCB_VIA' and abs(pcbnew.ToMM(t.GetPosition().x) - 157.95) < 0.01 and abs(pcbnew.ToMM(t.GetPosition().y) - 145.9) < 0.01:
        t.SetPosition(pcbnew.VECTOR2I(mm(157.95), mm(145.72)))
# outer-layer GND pours (same outline as In1, the isolated corner excluded)
W, H = D.BOARD_W, D.BOARD_H
src_zones = [z for z in b.Zones()]
for z in src_zones:
    if z.GetIsRuleArea() or z.GetLayer() != pcbnew.In1_Cu: continue
    for lyr in (pcbnew.F_Cu, pcbnew.B_Cu):
        nz = z.Duplicate(); nz.SetLayer(lyr); b.Add(nz)
# values from design (BOM-level edits after routing)
vals = {q['ref']: q['value'] for q in D.P}
for fp in b.GetFootprints():
    if fp.GetReference() in vals: fp.SetValue(vals[fp.GetReference()])
# silkscreen/fab tidy: small refs, hide values on silk
for fp in b.GetFootprints():
    r = fp.Reference(); r.SetTextSize(pcbnew.VECTOR2I(mm(0.8), mm(0.8))); r.SetTextThickness(mm(0.15))
    fp.Value().SetVisible(False)
for t in list(b.GetTracks()):
    if t.GetClass() == 'PCB_TRACK' and t.GetLength() < mm(0.01): b.Delete(t)
for z in list(b.Zones()):          # router-only keep-outs go away; the pour keep-outs stay
    if z.GetIsRuleArea() and z.GetZoneName().startswith('router'):
        b.Remove(z)
pcbnew.ZONE_FILLER(b).Fill(b.Zones())
pcbnew.SaveBoard(dst, b)
# copy project settings
pro = json.load(open(src.replace('.kicad_pcb', '.kicad_pro')))
json.dump(pro, open(dst.replace('.kicad_pcb', '.kicad_pro'), 'w'), indent=2)
import shutil; shutil.copy(src.replace('.kicad_pcb', '.kicad_dru'), dst.replace('.kicad_pcb', '.kicad_dru'))

b = pcbnew.LoadBoard(dst)
b.BuildConnectivity()
unrouted = b.GetConnectivity().GetUnconnectedCount(False)
print('unconnected items:', unrouted)
tracks = [t for t in b.GetTracks()]
print('tracks+vias:', len(tracks), 'vias:', sum(1 for t in tracks if t.GetClass() == 'PCB_VIA'))
pcbnew.WriteDRCReport(b, os.path.join(OUT, 'drc.rpt'), pcbnew.EDA_UNITS_MILLIMETRES, True)
print(open(os.path.join(OUT, 'drc.rpt')).read()[:200])

import re as _re
rpt = open(os.path.join(OUT, 'drc.rpt')).read()
dang = []
for m in _re.finditer(r'\[track_dangling\].*?\n.*?\n\s+@\(([\d.]+) mm, ([\d.]+) mm\): Track \[([^\]]+)\].*?length ([\d.]+) mm', rpt):
    dang.append((float(m.group(1)), float(m.group(2)), m.group(3), float(m.group(4))))
if dang:
    b = pcbnew.LoadBoard(dst)
    for (x, y, n, L) in dang:
        for t in list(b.GetTracks()):
            if t.GetClass() == 'PCB_TRACK' and t.GetNetname() == n and abs(pcbnew.ToMM(t.GetLength()) - L) < 0.002:
                ends = [(pcbnew.ToMM(e.x), pcbnew.ToMM(e.y)) for e in (t.GetStart(), t.GetEnd())]
                if any(abs(ex - x) < 0.01 and abs(ey - y) < 0.01 for ex, ey in ends):
                    b.Delete(t); print('removed dangling stub', n, L); break
    pcbnew.ZONE_FILLER(b).Fill(b.Zones()); pcbnew.SaveBoard(dst, b)
    b = pcbnew.LoadBoard(dst); b.BuildConnectivity()
    print('unconnected items after cleanup:', b.GetConnectivity().GetUnconnectedCount(False))
    pcbnew.WriteDRCReport(b, os.path.join(OUT, 'drc.rpt'), pcbnew.EDA_UNITS_MILLIMETRES, True)
