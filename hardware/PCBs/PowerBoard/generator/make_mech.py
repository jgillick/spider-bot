"""Mechanical outputs for designing the tray in Fusion (run with a Python that has OCP: pip install cadquery-ocp):
  - spider_powerboard_envelope.step          board + envelope blocks, board coordinates (origin = front-left corner, z = 0 board bottom)
  - spider_powerboard_envelope_in_body.step  the same, placed in the SpiderBody.step frame
  - spider_powerboard_mechanical.png / .pdf  dimensioned top view
  - optional fit check: python3 make_mech.py /path/to/SpiderBody.step  -> fit_check.txt
Heights are envelopes (part + mated plug where noted); check them against the real parts.
"""
import os, sys, json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.gp import gp_Pnt, gp_Trsf, gp_Ax2, gp_Dir, gp_Ax1, gp_Vec
from OCP.BRep import BRep_Builder
from OCP.TopoDS import TopoDS_Compound
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import design as D
FAB = os.path.abspath(f'{HERE}/../fab')
W, H, T = D.BOARD_W, D.BOARD_H, 1.6
pads = json.load(open(f'{HERE}/../out/pads.json'))

# (name, x0, y0, x1, y1, z0 above the board top, height, colour, label) in board coords (y down)
BODIES = []
PLUG_H = 25.0     # mated XT30 plug and 16 AWG bend above the socket: an estimate, check with real parts
SH = D.SOCKET_H
for i, (leg, x) in enumerate(D.LEGS, 1):
    BODIES.append((f'F{i}', x - 3.4, D.Y_FUSE_IN - 3.15, x + 3.4, D.Y_FUSE_IN + 16.65, 0, D.FUSE['stack_h'], '#dddddd', f'fuse\n{D.FUSE["stack_h"]:g}'))
    BODIES.append((f'J{i}', x - 2.6, D.Y_LEG_P - 2.6, x + 2.6, D.Y_LEG_N + 2.6, 0, SH, '#f3e3a0', f'XT30\n{SH:g}'))
    BODIES.append((f'J{i} plug + cable', x - 2.6, D.Y_LEG_P - 2.6, x + 2.6, D.Y_LEG_N + 2.6, SH, PLUG_H, None, ''))
BODIES.append(('F9', 52.8 - 3.4, 28.15 - 3.15, 52.8 + 3.4, 28.15 + 16.65, 0, D.FUSE['stack_h'], '#dddddd', f'F9\n{D.FUSE["stack_h"]:g}'))
BODIES.append(('J12', 86 - 2.0, 40.5 - 3.75, 86 + 5.96, 40.5 + 4.85, 0, 16.0, '#cfe0f3', 'VH\n~16'))
BODIES.append(('J13', 97 - 2.45, 41 - 2.35, 97 + 4.95, 41 + 3.4, 0, 11.0, '#cfe0f3', 'XH\n~11'))
WIRES = [(x, y, lab) for ref, labs in (('J9', ('BAT+', 'BAT-')), ('J10', ('ASW+', 'ASW-')), ('J11', ('BUS+', 'BUS-')))
         for (num, net, x, y), lab in zip(sorted(pads[ref]), labs)]
TAILS = 4.0      # solder joints and trimmed leads under the board

# ---------------------------------------------------------------- STEP
def box(x0, y0, x1, y1, z0, z1):          # board coords, y down -> STEP y up (H - y)
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, H - y1, z0), gp_Pnt(x1, H - y0, z1)).Shape()
pcb = box(0, 0, W, H, 0, T)
for (hx, hy, _, hd, _) in D.HOLES:
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(hx, H - hy, -1), gp_Dir(0, 0, 1)), hd / 2, T + 2).Shape()
    pcb = BRepAlgoAPI_Cut(pcb, cyl).Shape()
shapes = [('pcb', pcb)] + [(n, box(x0, y0, x1, y1, T + z0, T + z0 + h)) for (n, x0, y0, x1, y1, z0, h, _, _) in BODIES]
shapes.append(('solder tails', box(1, 1, W - 1, H - 1, -TAILS, 0)))
def write(named, path):
    bb = BRep_Builder(); c = TopoDS_Compound(); bb.MakeCompound(c)
    for _, s in named: bb.Add(c, s)
    w = STEPControl_Writer(); w.Transfer(c, STEPControl_AsIs); w.Write(path)
write(shapes, f'{FAB}/spider_powerboard_envelope.step')
# into the body frame: board x -> robot -Y, board y (down) -> robot -X, board top surface at robot Z = z_top
R = D.ROBOT
def to_body(s):
    t1 = gp_Trsf(); t1.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), -3.14159265358979 / 2)   # STEP +x -> robot -Y, STEP +y -> robot +X
    t2 = gp_Trsf(); t2.SetTranslation(gp_Vec(R['x0'] - H, R['y0'], R['z_top'] - T))
    return BRepBuilderAPI_Transform(BRepBuilderAPI_Transform(s, t1, True).Shape(), t2, True).Shape()
body_shapes = [(n, to_body(s)) for n, s in shapes]
write(body_shapes, f'{FAB}/spider_powerboard_envelope_in_body.step')

# ---------------------------------------------------------------- optional fit check against SpiderBody.step
if len(sys.argv) > 1:
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    rd = STEPControl_Reader(); rd.ReadFile(sys.argv[1]); rd.TransferRoots(); body = rd.OneShape()
    def bbox(s):
        b = Bnd_Box(); BRepBndLib.Add_s(s, b); a, c = b.CornerMin(), b.CornerMax()
        return (a.X(), a.Y(), a.Z(), c.X(), c.Y(), c.Z())
    solids = []; ex = TopExp_Explorer(body, TopAbs_SOLID)
    while ex.More(): solids.append((ex.Current(), bbox(ex.Current()))); ex.Next()
    lines = []
    for n, s in body_shapes:
        b = bbox(s); best = 99.0
        for so, sb in solids:
            if any(sb[i + 3] < b[i] - 12 or sb[i] > b[i + 3] + 12 for i in range(3)): continue
            d = BRepExtrema_DistShapeShape(s, so); d.Perform()
            if d.IsDone(): best = min(best, d.Value())
        lines.append(f'{n:22s} robot x {b[0]:7.1f}..{b[3]:7.1f}  y {b[1]:6.1f}..{b[4]:6.1f}  z {b[2]:6.1f}..{b[5]:6.1f}   nearest body part: {best:5.1f} mm')
    open(f'{FAB}/fit_check.txt', 'w').write('Envelope clearances in the SpiderBody.step frame (0.0 = touching or overlapping)\n' + '\n'.join(lines) + '\n')
    print('\n'.join(lines))

# ---------------------------------------------------------------- dimensioned drawing
fig, ax = plt.subplots(figsize=(16, 8.2))
ax.add_patch(FancyBboxPatch((0, 0), W, H, boxstyle=f'round,pad=0,rounding_size={D.CORNER_R}', fc='#e8f0e8', ec='k', lw=1.2))
for z in (D.BAT_ISLAND, D.BAT_TAB):
    ax.add_patch(Rectangle((z[0], z[1]), z[2] - z[0], z[3] - z[1], fc='#f6dcdc', ec='#b04040', ls='--', lw=0.8))
ax.text(44.5, 35.0, 'BAT+ (always live)', ha='center', va='center', fontsize=6.5, color='#b04040')
ax.add_patch(Rectangle((D.ROD_STRIP[0], 0), D.ROD_STRIP[1] - D.ROD_STRIP[0], H, fc='none', ec='#3060b0', ls=':', lw=0.9))
ax.text(75, 28, 'centre rods:\n13 mm above,\n7 mm below', ha='center', fontsize=6.5, color='#3060b0')
for (name, x0, y0, x1, y1, z0, h, col, lab) in BODIES:
    if col is None: continue
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=col, ec='#666', lw=0.8, alpha=0.9))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, lab, ha='center', va='center', fontsize=6.5)
for (x, y, lab) in WIRES:
    ax.add_patch(Circle((x, y), D.WIRE['pad'] / 2, fc='#d9b25e', ec='k', lw=0.6)); ax.add_patch(Circle((x, y), D.WIRE['drill'] / 2, fc='white', ec='k', lw=0.4))
    ax.text(x, y - 5.0 if y < 35 else y + 5.6, lab, ha='center', fontsize=7, weight='bold')
for i, (hx, hy, hr, hd, scr) in enumerate(D.HOLES, 1):
    ax.add_patch(Circle((hx, hy), hd / 2, fc='white', ec='k', lw=1)); ax.add_patch(Circle((hx, hy), hr, fill=False, ec='#888', ls='--', lw=0.6))
    ax.text(hx, hy + 6.2 if hy < 20 else hy - 4.6, f'H{i} {scr} ({hx:g}, {hy:g})', ha='center', fontsize=7)
for leg, x in D.LEGS:
    ax.text(x, H + 2.2, leg, ha='center', fontsize=9, weight='bold')
def dim(a, b, off, label, vertical=False):
    if vertical:
        ax.annotate('', (off, a), (off, b), arrowprops=dict(arrowstyle='<->', lw=0.7)); ax.text(off - 1.0, (a + b) / 2, label, rotation=90, va='center', ha='right', fontsize=8)
    else:
        ax.annotate('', (a, off), (b, off), arrowprops=dict(arrowstyle='<->', lw=0.7)); ax.text((a + b) / 2, off - 0.8, label, ha='center', fontsize=8)
dim(0, W, H + 7.5, f'{W:g} mm'); dim(0, H, -4.5, f'{H:g} mm', vertical=True)
ax.text(W / 2, -3.4, f'FRONT (toward the head): robot X = {R["x0"]:g} at this edge', ha='center', fontsize=8.5, weight='bold')
ax.text(-2.0, H / 2, f'robot left, Y = +{R["y0"]:g}', rotation=90, ha='right', va='center', fontsize=8)
ax.text(W + 2.0, H / 2, f'robot right, Y = -{R["y0"]:g}', rotation=270, ha='left', va='center', fontsize=8)
ax.text(0, H + 10.5,
        'H1-H4: M3, 3.2 mm holes, head or washer up to 6 mm. H5/H6: M2.5, 2.7 mm holes, low head up to 4.5 mm, no washer (hip clamp 2.6 mm behind). No copper within the dashed circles on either side; use insulating washers and standoffs.\n'
        f'Board 1.6 mm, origin front-left corner, view from the component side, heights in mm above the board top. Position: top surface at robot Z = {R["z_top"]:g}; robot X = {R["x0"]:g} - y, robot Y = {R["y0"]:g} - x.\n'
        f'Battery underside is 23.5 mm above the board top and covers y < 24.5 between x = 39 and 111. Fuse height is holder + low-profile fuse (estimate). Leg plugs go in from above: allow {SH + PLUG_H:g} mm including the cable bend (estimate).\n'
        'Under the board: solder joints and XT30 pins, keep 4 mm clear and insulated. H3/H4 are under the battery. H5/H6 hold the socket rows down when plugs are pulled.',
        fontsize=7.5, va='top')
ax.set_xlim(-9, W + 9); ax.set_ylim(H + 24, -6); ax.set_aspect('equal'); ax.axis('off')
ax.set_title(f'Spider PowerBoard v{D.VERSION}: mechanical (top view)', fontsize=11)
fig.savefig(f'{FAB}/spider_powerboard_mechanical.png', dpi=150, bbox_inches='tight'); fig.savefig(f'{FAB}/spider_powerboard_mechanical.pdf', bbox_inches='tight')
print('mechanical outputs written')
