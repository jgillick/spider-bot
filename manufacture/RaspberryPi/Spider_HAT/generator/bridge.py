"""Close leftover unrouted links with a via -> inner/bottom track -> via bridge.

usage: python3 bridge.py board.kicad_pcb drc.rpt
For every 'unconnected_items' pair in the DRC report, searches via sites near
both ends and a straight or L-shaped track on In2.Cu or B.Cu between them,
accepting the first candidate whose copper clears every existing item by the
net-class clearance. Writes the board back in place (zones refilled).
"""
import itertools, math, re, sys, os
import pcbnew
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design as D

mm = pcbnew.FromMM
brd_path, rpt = sys.argv[1], sys.argv[2]
b = pcbnew.LoadBoard(brd_path)
NET_CLR = {n: c['clearance'] for c in D.NETCLASSES.values() for n in c['nets']}
ISO = set(D.NETCLASSES['ISO']['nets'])
def clr(n1, n2):
    c = max(0.15, NET_CLR.get(n1, 0.15), NET_CLR.get(n2, 0.15))
    if (n1 in ISO) != (n2 in ISO):
        c = max(c, 1.0)
    return c + 0.02

VIA_D, VIA_DR, W = 0.6, 0.3, 0.2
edge = b.GetBoardEdgesBoundingBox()
X0, Y0, X1, Y1 = [pcbnew.ToMM(v) for v in (edge.GetLeft(), edge.GetTop(), edge.GetRight(), edge.GetBottom())]

SMD = []
def items_on(layer):
    out = []
    for t in b.GetTracks():
        if t.GetClass() == 'PCB_VIA' or t.GetLayer() == layer:
            out.append((t.GetNetname(), t.GetEffectiveShape(layer)))
    for f in b.GetFootprints():
        for p in f.Pads():
            if p.IsOnLayer(layer) or p.GetDrillSize().x > 0:
                out.append((p.GetNetname(), p.GetEffectiveShape(layer)))
                if p.GetAttribute() == pcbnew.PAD_ATTRIB_SMD:
                    SMD.append((p.GetNetname(), p.GetEffectiveShape(layer)))
    return out
LAYERS = {l: items_on(l) for l in (pcbnew.F_Cu, pcbnew.In1_Cu, pcbnew.In2_Cu, pcbnew.B_Cu)}

def seg_shape(a, c, w):
    return pcbnew.SHAPE_SEGMENT(pcbnew.VECTOR2I(mm(a[0]), mm(a[1])), pcbnew.VECTOR2I(mm(c[0]), mm(c[1])), mm(w))
def circ_shape(p, d):
    return pcbnew.SHAPE_CIRCLE(pcbnew.VECTOR2I(mm(p[0]), mm(p[1])), mm(d / 2))
def clear(shape, layer, net, plane_ok=False):
    for n, s in LAYERS[layer]:
        if n == net:
            continue
        if s.Collide(shape, mm(clr(n, net))):
            return False
    return True
def via_ok(p, net):
    if not (X0 + 0.8 < p[0] < X1 - 0.8 and Y0 + 0.8 < p[1] < Y1 - 0.8):
        return False
    sh = circ_shape(p, VIA_D)
    if any(n == net and s.Collide(sh, mm(0.15)) for n, s in SMD):   # never a via in (or touching) a pad
        return False
    return all(clear(sh, l, net) for l in LAYERS)
def seg_ok(a, c, layer, net, w=W):
    return clear(seg_shape(a, c, w), layer, net)

def add_track(a, c, layer, net, w=W):
    t = pcbnew.PCB_TRACK(b); t.SetStart(pcbnew.VECTOR2I(mm(a[0]), mm(a[1]))); t.SetEnd(pcbnew.VECTOR2I(mm(c[0]), mm(c[1])))
    t.SetWidth(mm(w)); t.SetLayer(layer); t.SetNet(b.FindNet(net)); b.Add(t)
    LAYERS[layer].append((net, t.GetEffectiveShape(layer)))
def add_via(p, net):
    v = pcbnew.PCB_VIA(b); v.SetPosition(pcbnew.VECTOR2I(mm(p[0]), mm(p[1]))); v.SetWidth(mm(VIA_D)); v.SetDrill(mm(VIA_DR))
    v.SetViaType(pcbnew.VIATYPE_THROUGH); v.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu); v.SetNet(b.FindNet(net)); b.Add(v)
    for l in LAYERS:
        LAYERS[l].append((net, v.GetEffectiveShape(l)))

def anchors(pt, net):
    """copper points of `net` on F.Cu near pt: pad centres and track points"""
    out = []
    for t in b.GetTracks():
        if t.GetNetname() == net and t.GetClass() == 'PCB_TRACK' and t.GetLayer() == pcbnew.F_Cu:
            for e in (t.GetStart(), t.GetEnd()):
                out.append((pcbnew.ToMM(e.x), pcbnew.ToMM(e.y)))
    return out

txt = open(rpt).read()
pairs = re.findall(r'\[unconnected_items\].*?\n.*?\n\s+@\(([\d.]+) mm, ([\d.]+) mm\): .*?\[([^\]]+)\].*?\n\s+@\(([\d.]+) mm, ([\d.]+) mm\)', txt)
done = 0
for x1, y1, net, x2, y2 in pairs:
    p1, p2 = (float(x1), float(y1)), (float(x2), float(y2))
    best = None
    # via sites on a grid around each end, reached by a short straight F.Cu stub
    def sites(p):
        s = []
        for r in (0.0, 0.7, 1.0, 1.3, 1.6, 2.0, 2.4):
            for k in range(0, 24 if r else 1):
                a = 2 * math.pi * k / 24
                q = (round(p[0] + r * math.cos(a), 3), round(p[1] + r * math.sin(a), 3))
                if via_ok(q, net) and (r == 0 or seg_ok(p, q, pcbnew.F_Cu, net)):
                    s.append((r, q))
        return s
    s1, s2 = sites(p1), sites(p2)
    for (r1, v1), (r2, v2) in sorted(itertools.product(s1, s2), key=lambda t: t[0][0] + t[1][0] + math.dist(t[0][1], t[1][1])):
        for layer in (pcbnew.In2_Cu, pcbnew.B_Cu):
            for mid in (None, (v1[0], v2[1]), (v2[0], v1[1])):
                path = [v1, v2] if mid is None else [v1, mid, v2]
                if all(seg_ok(a, c, layer, net) for a, c in zip(path, path[1:])):
                    best = (path, layer, p1, p2, r1, r2); break
            if best: break
        if best: break
    if not best:
        print('no bridge for', net, p1, p2); continue
    path, layer, p1, p2, r1, r2 = best
    v1, v2 = path[0], path[-1]
    if r1: add_track(p1, v1, pcbnew.F_Cu, net)
    if r2: add_track(p2, v2, pcbnew.F_Cu, net)
    add_via(v1, net); add_via(v2, net)
    for a, c in zip(path, path[1:]):
        add_track(a, c, layer, net)
    print('bridged', net, 'via', v1, '->', v2, 'on', b.GetLayerName(layer), 'path', path)
    done += 1
if done:
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())
    pcbnew.SaveBoard(brd_path, b)
print('bridges added:', done)
