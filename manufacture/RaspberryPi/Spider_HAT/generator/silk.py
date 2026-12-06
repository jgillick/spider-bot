"""Silkscreen clean-up for the routed Spider HAT.

- Re-places every reference designator so it sits upright, beside its part,
  clear of pads, other parts, other text and the board edge (smaller text or
  hidden only when nothing fits).
- Labels each connector and solder jumper with what it is ("J2 CAN A").
- Wraps the Pololu module label onto two lines inside its outline.
Electrical content is untouched: only silkscreen text changes.

usage: python3 silk.py in.kicad_pcb out.kicad_pcb
"""
import re, sys, pcbnew

src, dst = sys.argv[1], sys.argv[2]
txt = open(src).read()
txt = txt.replace('(fp_text user "Pololu D42V55F5 (on 2x6 header)" (at 10.5 12.7 180)',
                  '(fp_text user "POLOLU D42V55F5\\non 2x6 header" (at 9.5 12.7 180)')
tmp = dst + '.tmp.kicad_pcb'
open(tmp, 'w').write(txt)
import os, shutil
src_pro = src[:-len('.kicad_pcb')] + '.kicad_pro'
if os.path.exists(src_pro):
    shutil.copy(src_pro, tmp[:-len('.kicad_pcb')] + '.kicad_pro')
    pro_text = open(src_pro).read()
b = pcbnew.LoadBoard(tmp)

mm = pcbnew.FromMM
def V(x, y): return pcbnew.VECTOR2I(mm(x), mm(y))
def box(bb, pad=0.0):
    return (bb.GetX() / 1e6 - pad, bb.GetY() / 1e6 - pad, bb.GetRight() / 1e6 + pad, bb.GetBottom() / 1e6 + pad)
def hit(a, c):
    return a[0] < c[2] and c[0] < a[2] and a[1] < c[3] and c[1] < a[3]

LABEL = {
    'J1': ['J1 BATT 36-50V', 'J1 BATT'], 'J2': ['J2 CAN A', 'CAN A'], 'J3': ['J3 CAN B', 'CAN B'],
    'J4': ['J4 IMU', 'IMU'], 'J5': ['J5 LEDS', 'LEDS'], 'J6': ['J6 E-STOP', 'E-STOP'],
    'J7': ['J7 MOTOR EN', 'MOTOR EN'], 'J8': ['J8 QWIIC', 'QWIIC'], 'J10': ['J10 BMS', 'BMS'],
    'JP1': ['JP1 TERM', 'TERM'], 'JP3': ['JP3 TERM', 'TERM'], 'JP2': ['JP2 CANGND', 'JP2'], 'JP4': ['JP4 CANGND', 'JP4'],
    'JP5': ['JP5 LED 3V3|5V', 'JP5'], 'JP6': ['JP6 TERM', 'TERM'], 'JP7': ['JP7 EE WE', 'EE WE'],
}
X0, Y0, X1, Y1 = 100.0, 100.0, 165.0, 156.5
EDGE = 0.45

obst = []                      # fixed obstacles: pads and part bodies
fps = list(b.GetFootprints())
body = {}
for fp in fps:
    for p in fp.Pads():
        obst.append(box(p.GetBoundingBox(), 0.12))
    if fp.GetReference().startswith('H'):
        continue
    bb = box(fp.GetBoundingBox(False, False), -0.3)
    body[fp.GetReference()] = bb
    if fp.GetReference() != 'J9':           # J9 sits underneath
        obst.append(bb)
texts = []                     # placed silkscreen text boxes

def ok(bb, self_ref=None):
    if bb[0] < X0 + EDGE or bb[2] > X1 - EDGE or bb[1] < Y0 + EDGE or bb[3] > Y1 - EDGE:
        return False
    return not any(hit(bb, o) for o in obst) and not any(hit(bb, t) for t in texts)

def set_t(t, s, h, ang, rot0, x, y):
    t.SetText(s); t.SetTextSize(V(h, h)); t.SetTextThickness(mm(max(0.12, h * 0.15)))
    t.SetTextAngle(pcbnew.EDA_ANGLE(ang - rot0, pcbnew.DEGREES_T))
    t.SetPosition(V(x, y))
    if isinstance(t, pcbnew.FP_TEXT):
        t.SetLocalCoord()
    return box(t.GetBoundingBox())

def gap(a, c):
    dx = max(c[0] - a[2], a[0] - c[2], 0); dy = max(c[1] - a[3], a[1] - c[3], 0)
    return (dx * dx + dy * dy) ** 0.5

def place(t, body_bb, strings, sizes=(0.8,), maxgap=1.3, rot0=0.0, step=0.2, angles=(0, 90)):
    """Grid-search the nearest clear, upright spot beside the part; longer strings and bigger text first."""
    cx, cy = (body_bb[0] + body_bb[2]) / 2, (body_bb[1] + body_bb[3]) / 2
    bw, bh = body_bb[2] - body_bb[0], body_bb[3] - body_bb[1]
    for s in strings:
        for h in sizes:
            best = None
            for ang in angles:
                tb = set_t(t, s, h, ang, rot0, cx, cy)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                rx, ry = bw / 2 + tw / 2 + maxgap, bh / 2 + th / 2 + maxgap
                near = [o for o in obst + texts if o[0] < cx + rx + tw and o[2] > cx - rx - tw and o[1] < cy + ry + th and o[3] > cy - ry - th]
                nx, ny = int(rx / step), int(ry / step)
                for i in range(-nx, nx + 1):
                    x = cx + i * step
                    for j in range(-ny, ny + 1):
                        y = cy + j * step
                        cand = (x - tw / 2, y - th / 2, x + tw / 2, y + th / 2)
                        g = gap(cand, body_bb)
                        if g > maxgap or g < 0.15:
                            continue
                        score = g * 4 + ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5 * 0.3 + (1.5 if ang else 0)
                        if best is not None and score >= best[0]:
                            continue
                        if cand[0] < X0 + EDGE or cand[2] > X1 - EDGE or cand[1] < Y0 + EDGE or cand[3] > Y1 - EDGE:
                            continue
                        if any(hit(cand, o) for o in near):
                            continue
                        best = (score, x, y, ang)
            if best:
                _, x, y, ang = best
                q = set_t(t, s, h, ang, rot0, x, y); texts.append((q[0] - .12, q[1] - .12, q[2] + .12, q[3] + .12))
                return s, h
    return None

btexts = {d.GetText(): d for d in b.GetDrawings() if d.GetClass() == 'PCB_TEXT' and d.GetLayer() == pcbnew.F_SilkS}
def board_text(s, near, sizes=(1.0, 0.9, 0.8)):
    t = btexts[s]
    t.SetHorizJustify(pcbnew.GR_TEXT_H_ALIGN_CENTER); t.SetVertJustify(pcbnew.GR_TEXT_V_ALIGN_CENTER)
    r = place(t, near, [s], sizes, maxgap=12.0, step=0.3)
    if not r:
        t.SetVisible(False)
    return r

report = []
retry = []
print('ISOLATED ->', board_text('ISOLATED', (158.5, 130.0, 160.5, 131.0), (0.8,)))
order = sorted([fp for fp in fps if not fp.GetReference().startswith('H')],
               key=lambda f: (0 if f.GetReference().startswith('JP') else 1 if f.GetReference() in LABEL else 2, -((body[f.GetReference()][2] - body[f.GetReference()][0]) * (body[f.GetReference()][3] - body[f.GetReference()][1]))))
for fp in [f for f in fps if f.GetReference().startswith('H')]:
    f_t = fp.Reference(); f_t.SetVisible(False)
for fp in order:
    ref = fp.GetReference()
    t = fp.Reference()
    if ref == 'J9':               # bottom-side socket keeps its own bottom silkscreen
        continue
    if ref.startswith('H'):       # mounting holes need no label
        t.SetVisible(False); continue
    t.SetVisible(True); t.SetKeepUpright(True)
    t.SetHorizJustify(pcbnew.GR_TEXT_H_ALIGN_CENTER); t.SetVertJustify(pcbnew.GR_TEXT_V_ALIGN_CENTER)
    if ref == 'U1':               # module: ref inside its outline, top-left
        t.SetText('U1'); t.SetTextSize(V(1.0, 1.0)); t.SetTextThickness(mm(0.15))
        t.SetTextAngle(pcbnew.EDA_ANGLE(-fp.GetOrientationDegrees(), pcbnew.DEGREES_T))
        bb = body['U1']; t.SetPosition(V(bb[0] + 7.5, bb[1] + 4.0)); t.SetLocalCoord()
        report.append((ref, 'U1', 1.0)); continue
    if ref in LABEL:              # keep the designator itself; draw the label as board text
        t.SetVisible(False)
        lt = pcbnew.PCB_TEXT(b); lt.SetLayer(pcbnew.F_SilkS); b.Add(lt)
        lt.SetHorizJustify(pcbnew.GR_TEXT_H_ALIGN_CENTER); lt.SetVertJustify(pcbnew.GR_TEXT_V_ALIGN_CENTER)
        ang_ok = (0,) if ref == 'J1' else (0, 90)
        r = place(lt, body[ref], LABEL[ref], angles=ang_ok) or place(lt, body[ref], LABEL[ref], maxgap=2.4, angles=ang_ok)
        report.append((ref,) + (r or ('HIDDEN', 0)))
        if not r:
            lt.SetText(''); lt.SetVisible(False)
        continue
    r = place(t, body[ref], [ref], rot0=fp.GetOrientationDegrees())
    if r:
        report.append((ref,) + r)
    else:
        retry.append(fp)
for fp in retry:                  # second pass: allow a little more distance
    ref = fp.GetReference(); t = fp.Reference()
    r = place(t, body[ref], [ref], sizes=(0.8,), maxgap=2.4, rot0=fp.GetOrientationDegrees())
    if r:
        report.append((ref,) + r)
    else:
        t.SetVisible(False); report.append((ref, 'HIDDEN', 0))

iso = (155.0, 131.0, 164.0, 150.0)
print('title ->', board_text('SPIDER HAT v0.2', (118.0, 147.0, 126.0, 149.0), (1.0, 0.9, 0.8)))

# placement used 0.12 mm strokes; print everything at JLCPCB's 0.15 mm minimum
for d in b.GetDrawings():
    if d.GetClass() in ('PTEXT', 'PCB_TEXT') and d.GetLayer() == pcbnew.F_SilkS and pcbnew.ToMM(d.GetTextThickness()) < 0.15:
        d.SetTextThickness(mm(0.15))
for f in fps:
    for t in [f.Reference(), f.Value()] + [g for g in f.GraphicalItems() if g.GetClass() in ('MTEXT', 'FP_TEXT')]:
        if t.GetLayer() == pcbnew.F_SilkS and pcbnew.ToMM(t.GetTextThickness()) < 0.15:
            t.SetTextThickness(mm(0.15))
pcbnew.SaveBoard(dst, b)
os.remove(tmp)
for ext in ('.kicad_pro', '.kicad_prl'):
    p = tmp[:-len('.kicad_pcb')] + ext
    if os.path.exists(p):
        os.remove(p)
if os.path.exists(src_pro):     # keep the real design rules and netclasses
    open(dst[:-len('.kicad_pcb')] + '.kicad_pro', 'w').write(pro_text)
hidden = [r[0] for r in report if r[1] == 'HIDDEN']
small = [f'{r[0]}@{r[2]}' for r in report if r[1] != 'HIDDEN' and r[2] < 0.8]
print('placed', len(report) - len(hidden), 'hidden', hidden, 'smaller', small)
print('labels', [r for r in report if r[0] in LABEL])
