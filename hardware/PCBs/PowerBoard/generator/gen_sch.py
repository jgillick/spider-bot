"""Schematic for the Spider PowerBoard, generated from design.py.

Parts are joined with wires. Each net carries one label so its name matches the PCB; the
netlist is checked pad for pad against the board by verify_sch.py.
"""
import os, sys, uuid
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kiutils.items.common import Position, Stroke, TitleBlock
from kiutils.items.schitems import Connection
import design as D
from schbuild import Builder, box_symbol, snap

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'out', 'spider_powerboard.kicad_sch'))
parts = {p['ref']: p for p in D.P if p['sym']}
G = 2.54
def g(n): return round(n * G, 4)

b = Builder(parts, paper='A3')
import json
b.fpids = json.load(open(os.path.join(HERE, '..', 'out', 'fpids.json')))     # the footprint IDs actually on the board
for i in range(1, 9):
    b.custom[f'J{i}'] = box_symbol('XT30_F', [(2, '+', 'L'), (1, '-', 'L')], w=10.16)
for ref in ('J9', 'J10', 'J11'):
    b.custom[ref] = box_symbol('WIRE_PADS', [(1, '+', 'R'), (2, '-', 'R')], w=10.16)

frames = []
def frame(x0, y0, x1, y1, title, notes=()):
    frames.append((x0, y0, x1, y1))
    b.text(title, (x0 + 2.54, y0 + 3.81), h=1.8, bold=True)
    for i, n in enumerate(notes):
        b.text(n, (x0 + 2.54, y1 - 2.54 * (len(notes) - i)), h=1.1)
def note(s, pt): b.text(s, pt, h=1.1)

# ================================================================ battery side
frame(12.7, 20.32, 205.74, 111.76, 'Battery side: BAT+ is live when the pack is connected',
      ['The anti-spark switch, regen clamp and main fuse are off the board.',
       'GND is one plane shared with the motor side, so the anti-spark switch must break the + lead.'])
XP, XN = g(27), g(25)                      # BAT+ and GND vertical buses
b.place('J9', g(16), g(22)); b.place('J10', g(16), g(31))
for ref in ('J9', 'J10'):
    p, n = b.tip(ref, 1), b.tip(ref, 2)
    b.W(p, (XP, p[1])); b.W(n, (XN, n[1]))
y_top, y_bot = g(16), g(37)
b.W((XP, b.tip('J10', 1)[1]), (XP, y_top))                     # BAT+ bus up to the Pi fuse
b.W((XN, b.tip('J9', 2)[1]), (XN, y_bot))                      # GND bus down to the return
b.place_pin('F9', 1, (g(38), y_top), rot=90)
b.W((XP, y_top), b.tip('F9', 1)); b.label('BAT+', (g(29), y_top))
b.place_pin('J12', 1, (g(54), y_top))
b.W(b.tip('F9', 2), b.tip('J12', 1)); b.label('PISW_A', (g(44), y_top))
b.place_pin('J13', 1, (g(54), g(27)))
s2 = b.tip('J12', 2)
b.W(s2, (g(50), s2[1]), (g(50), g(27)), b.tip('J13', 1)); b.label('PISW_B', (g(50), g(23)), 'right')
r2 = b.tip('J13', 2)
b.W(r2, (g(48), r2[1]), (g(48), y_bot), (XN, y_bot)); b.label('GND', (g(30), y_bot))
note('from the pack, after the inline', (g(6), g(24.6))); note('MAXI 58 V 25 A main fuse', (g(6), g(25.5)))
note('to the anti-spark switch input', (g(6), g(33.6)))
note('to the guarded Pi main switch (in series, >= 60 V DC)', (g(60), g(16.5)))
note('to Spider HAT J1, pin to pin (pin 1 = +)', (g(60), g(27.5)))

# ================================================================ motor side
frame(12.7, 116.84, 398.78, 251.46, 'Motor side: BUS+ is live only when the anti-spark switch is on',
      [f'F1-F9: {D.HOLDER_MPN} holders. F1-F8: {D.FUSE_LEG}. F9: {D.FUSE_PI}. Ordinary 32 V blade fuses also fit and must not be used.',
       'J1-J8: Amass XT30UPB-F; + is the straight end of the housing. Leg boards have no reverse-polarity protection.'])
YP, YN = g(54), g(56)                      # BUS+ and GND horizontal headers
COLS = {0: g(16), 1: g(84)}                # x of each column's BUS+ riser; GND riser is 2 grid to the right
ROWS = [g(62), g(71), g(80), g(89)]
b.place('J11', g(120), g(49))
p, n = b.tip('J11', 1), b.tip('J11', 2)
X_LED = g(138)
b.W(p, (g(128), p[1]), (g(128), YP)); b.W(n, (g(130), n[1]), (g(130), YN))
note('from the regen clamp output', (g(107), g(51.2)))
b.W((COLS[0], YP), (X_LED, YP)); b.label('BUS+', (g(40), YP))
b.W((COLS[0] + g(2), YN), (g(134), YN)); b.label('GND', (g(40), YN))
for col in (0, 1):
    xp, xn = COLS[col], COLS[col] + g(2)
    b.W((xp, YP), (xp, ROWS[-1])); b.W((xn, YN), (xn, ROWS[-1] + G))
    for row, y in enumerate(ROWS):
        i = col * 4 + row + 1
        leg = D.LEGS[i - 1][0]
        b.place_pin(f'F{i}', 1, (xp + g(10), y), rot=90)
        b.W((xp, y), b.tip(f'F{i}', 1))
        b.place_pin(f'J{i}', 2, (xp + g(28), y))
        b.W(b.tip(f'F{i}', 2), b.tip(f'J{i}', 2)); b.label(f'LEG_{leg}', (xp + g(16), y))
        m = b.tip(f'J{i}', 1)
        b.W(m, (xn, m[1]))
        note(f'to leg {leg}', (xp + g(34), y + 0.6))
# bus LED: BUS+ -> R1 -> D1 -> GND (return runs on the left, clear of the part labels)
b.place_pin('R1', 1, (X_LED, g(60)))
b.W((X_LED, YP), b.tip('R1', 1))
b.place_pin('D1', 2, (X_LED, g(68)), rot=90)
b.W(b.tip('R1', 2), b.tip('D1', 2)); b.label('LED_A', (X_LED, g(65.5)), 'right')
k = b.tip('D1', 1)
b.W(k, (X_LED, g(74)), (g(134), g(74)), (g(134), YN))
note('"motor bus live" LED, about 1 mA', (X_LED + g(4), g(62)))

missing = b.unplaced()
assert not missing, missing
b.finalize()
for (x0, y0, x1, y1) in frames:
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    c = Connection(type='polyline', points=[Position(snap(px), snap(py)) for px, py in pts], uuid=str(uuid.uuid4()))
    c.stroke = Stroke(width=0.15, type='dash'); b.sch.graphicalItems.append(c)
tb = TitleBlock(title='Spider PowerBoard', date='2026-12-11', revision=D.VERSION, company='Spider robot')
tb.comments = {1: 'Generated from design.py by gen_sch.py; netlist checked against the PCB',
               2: 'Battery junction + Pi tap, and the 8-way fused star for the legs'}
b.sch.titleBlock = tb
b.sch.to_file(OUT)
print('wrote', OUT)
