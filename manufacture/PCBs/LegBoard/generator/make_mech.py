"""Mechanical outputs for designing the bracket in Fusion:
  - legboard_envelope.step: board + simple envelope blocks for the tall parts and plugs
  - legboard_mechanical.png / .pdf: dimensioned top view (outline, holes, connector faces)
Connector heights are approximate envelopes; check them against the real parts.
"""
import os, sys
import cadquery as cq
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import design as D
FAB = os.path.abspath(f'{HERE}/../fab')
W, H, T = D.BOARD_W, D.BOARD_H, 1.6

# (name, x0, y0, x1, y1, height, note) in board coords (y down); bodies from the footprints' fab outlines
BODIES = []
for x in D.XT30_X:
    BODIES.append(('XT30 2+2', x - 3.25, D.Y_PAD + 2.86, x + 12.25, H, 5.2, 'Amass drawing: 15.5 wide, 5.2 tall'))
for ref in ('J5', 'J6'):       # GH on the short sides: body 8.25 mm along the edge, 4.05 mm deep, face 0.75 mm in
    cx, cy, rot = [p for p in D.P if p['ref'] == ref][0]['place']
    x0, x1 = (cx - 2.45, cx + 1.6) if rot == 270 else (cx - 1.6, cx + 2.45)
    BODIES.append(('GH-4', x0, cy - 4.125, x1, cy + 4.125, 4.3, 'approx. height'))
cx, cy, _ = [p for p in D.P if p['ref'] == 'C1'][0]['place']
BODIES.append(('C1', cx - 3.3, cy - 3.3, cx + 3.3, cy + 3.3, 7.7, '7.7 mm can (tallest part)'))
PT = D.PIGTAIL

# ---------------------------------------------------------------- STEP (z up, y flipped so it reads like the top view)
pcb = (cq.Workplane('XY').rect(W, H, centered=False).extrude(T).edges('|Z').fillet(D.CORNER_R))
for (hx, hy) in D.HOLES:
    pcb = pcb.cut(cq.Workplane('XY').center(hx, H - hy).circle(1.6).extrude(T))
asm = cq.Assembly(name='legboard_envelope')
asm.add(pcb, name='pcb', color=cq.Color(0.1, 0.4, 0.2))
for i, (name, x0, y0, x1, y1, h, _) in enumerate(BODIES):
    blk = cq.Workplane('XY').box(x1 - x0, y1 - y0, h, centered=False).translate((x0, H - y1, T))
    asm.add(blk, name=f'{i}_{name.replace(" ", "_")}', color=cq.Color(0.85, 0.75, 0.2) if 'XT' in name else cq.Color(0.6, 0.6, 0.6))
asm.save(f'{FAB}/legboard_envelope.step')

# ---------------------------------------------------------------- dimensioned drawing
fig, ax = plt.subplots(figsize=(11, 7.6))
ax.add_patch(FancyBboxPatch((0, 0), W, H, boxstyle=f'round,pad=0,rounding_size={D.CORNER_R}', fc='#e8f0e8', ec='k', lw=1.2))
for (name, x0, y0, x1, y1, h, note) in BODIES:
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc='#f3e3a0' if 'XT' in name else '#dddddd', ec='#7a6a20', lw=0.8, alpha=0.85))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, f'{name}\n~{h} mm' if 'approx' in note else f'{name}\n{h} mm', ha='center', va='center', fontsize=7.5)
for (hx, hy) in D.HOLES:
    ax.add_patch(Circle((hx, hy), 1.6, fc='white', ec='k', lw=1))
    ax.add_patch(Circle((hx, hy), D.HOLE_KEEPOUT_R, fill=False, ec='#888', ls='--', lw=0.6))
    ax.text(hx, hy + 5.0, f'({hx:g}, {hy:g})', ha='center', fontsize=7.5)
def dim(a, b, off, label, vertical=False):
    if vertical:
        x = off; ax.annotate('', (x, a), (x, b), arrowprops=dict(arrowstyle='<->', lw=0.7))
        ax.text(x - 1.0, (a + b) / 2, label, rotation=90, va='center', ha='right', fontsize=8)
    else:
        y = off; ax.annotate('', (a, y), (b, y), arrowprops=dict(arrowstyle='<->', lw=0.7))
        ax.text((a + b) / 2, y - 0.8, label, ha='center', fontsize=8)
dim(0, W, H + 6.8, f'{W:g} mm'); dim(0, H, -4.5, f'{H:g} mm', vertical=True)
dim(D.HOLES[0][0], D.HOLES[1][0], H + 10.3, f'holes {D.HOLES[1][0] - D.HOLES[0][0]:g} mm c-c')
ax.text(W / 2, -2.4, 'BODY-CENTRE EDGE: 16 AWG pigtail (+ / -) to an XT30U-M plug, bends any direction', ha='center', fontsize=8.5, weight='bold')
for xx, lab in ((PT['x_vbat'], '+'), (PT['x_gnd'], '-')):
    ax.add_patch(Circle((xx, PT['y']), PT['pad'] / 2, fc='#d9b25e', ec='k', lw=0.6)); ax.add_patch(Circle((xx, PT['y']), PT['drill'] / 2, fc='white', ec='k', lw=0.4))
    ax.text(xx, PT['y'] + 3.4, lab, ha='center', fontsize=9, weight='bold')
ax.text(-1.5, 6.4, 'CAN', rotation=90, ha='right', va='center', fontsize=8.5, weight='bold')
ax.text(W + 1.5, 6.4, 'CAN', rotation=90, ha='left', va='center', fontsize=8.5, weight='bold')
ax.text(W / 2, H + 3.2, 'HIP EDGE: 3 actuator plugs, XT30(2+2) faces flush with the board edge', ha='center', fontsize=8.5, weight='bold')
ax.text(0, H + 12.6, 'M3 holes 3.2 mm, no copper within 3.5 mm radius (dashed) on either side. Board 1.6 mm, origin top-left, view from the component side.\n'
        'Mated plugs stick out past the hip edge and both short sides; leave room for the pigtail bend at the top. Heights marked ~ are rough envelopes: check the real parts.\n'
        'Copper on the bottom is ground; keep the board at least 3 mm off carbon fibre or aluminium, or mount it on printed standoffs.',
        fontsize=7.5, va='top')
ax.set_xlim(-9, W + 9); ax.set_ylim(H + 18, -6); ax.set_aspect('equal'); ax.axis('off')
ax.set_title('LegBoard: mechanical (top view)', fontsize=11)
fig.savefig(f'{FAB}/legboard_mechanical.png', dpi=170, bbox_inches='tight')
fig.savefig(f'{FAB}/legboard_mechanical.pdf', bbox_inches='tight')
print('mechanical outputs written')
