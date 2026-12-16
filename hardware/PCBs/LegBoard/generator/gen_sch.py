"""Schematic for the spider leg board, generated from design.py.

Small board, so each pin gets a short wire ending in a power symbol (VBAT, GND)
or a net label; parts are grouped into three framed blocks.
"""
import os, sys, uuid
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kiutils.items.common import Position, Stroke, TitleBlock
from kiutils.items.schitems import Connection
import design as D
import schbuild
from schbuild import Builder, box_symbol, snap

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'out', 'legboard.kicad_sch'))
parts = {p['ref']: p for p in D.P if p['sym']}
POWER = {'VBAT', 'GND'}
DIRS = {(-1, 0): 'left', (1, 0): 'right', (0, -1): 'up', (0, 1): 'down'}

b = Builder(parts, paper='A4')
for ref in ('J2', 'J3', 'J4'):
    b.custom[ref] = box_symbol('XT30_2plus2', [(D.XT30_VBAT_PAD, 'PWR+', 'L'), (D.XT30_CANH_PAD, 'CANH_UPPER', 'L'),
                                               (D.XT30_CANL_PAD, 'CANL_LOWER', 'L'), (D.XT30_GND_PAD, 'PWR-', 'L')], w=20.32)
b.custom['J1'] = box_symbol('PIGTAIL_16AWG', [(1, '+', 'R'), (2, '-', 'R')], w=10.16)

def hook(ref, skip=()):
    """wire every pin of ref out to a power symbol or a label"""
    for pin, net in parts[ref]['pins'].items():
        pin = str(pin)
        if pin in skip or pin == 'MP' or pin not in b.tips[ref]:
            continue
        if not net:
            b.nc(ref, pin); continue
        d = DIRS[b.out(ref, pin)]
        e = b.stub(ref, pin, 2 if net in POWER else 1)
        if net in POWER:
            if d in ('left', 'right'):
                b.pwr(net, e)
            else:
                b.pwr(net, e, d)
        else:
            b.label(net, e, d)

frames = []
def frame(x0, y0, x1, y1, title, notes=()):
    frames.append((x0, y0, x1, y1))
    b.text(title, (x0 + 2.54, y0 + 3.81), h=1.8, bold=True)
    for i, n in enumerate(notes):
        b.text(n, (x0 + 2.54, y1 - 2.54 * (len(notes) - i)), h=1.1)

# ---------------------------------------------------------------- block 1: 48 V in
frame(12.7, 20.32, 142.24, 96.52, '48 V input (36-50.4 V) from the leg fuse, 16 AWG pigtail to an XT30',
      ['J1: two plated holes for the 16 AWG leads (+ / -); XT30U-M plug on the far end. Tie the pigtail down close to the board.',
       'C1: local bulk; its ESR damps ringing with the feed inductance. D1: ESD / spike insurance only.',
       'R1/D2: "48 V present" LED, about 1 mA; also drains C1 after power-off. Not hot-pluggable.'])
b.place('J1', 30.48, 50.8); hook('J1')
b.place('C1', 55.88, 48.26); hook('C1')
b.place('D1', 76.2, 48.26, rot=270); hook('D1')
b.place('R1', 104.14, 40.64); hook('R1', skip=('2',))
b.place_pin('D2', 2, (b.tip('R1', 2)[0], b.tip('R1', 2)[1] + 5.08), rot=90); hook('D2', skip=('2',))
b.W(b.tip('R1', 2), b.tip('D2', 2)); b.label('LED_A', (b.tip('R1', 2)[0], b.tip('R1', 2)[1] + 2.54), 'right')

# ---------------------------------------------------------------- block 2: actuators
frame(149.86, 20.32, 284.48, 96.52, 'Actuator plugs: XT30(2+2), power + CAN',
      ['Same right-angle XT30PW(2+2)-M as the Steadywin driver; harness is pin-to-pin, female both ends.',
       'Signal pins: CANH = upper (pad 3), CANL = lower (pad 4). CAN stubs: keep harness under 30 cm, twisted.'])
for ref, y in (('J2', 38.1), ('J3', 55.88), ('J4', 73.66)):
    b.place(ref, 205.74, y); hook(ref)

# ---------------------------------------------------------------- block 3: CAN chain
frame(12.7, 104.14, 284.48, 190.5, 'CAN chain pass-through, ESD, termination and debug ground',
      ['J5 / J6: JST-GH 4, Dronecode pinout, on the short sides; either can be in or out. Pin 1 (V+) not connected.',
       'JP1 / JP2 open by default: bridge one to ground that connector\'s pin 4 for a USB-CAN adapter (only on the board you debug from).',
       'JP3 bridged = 120 ohm termination. Only on the last board of each chain.'])
b.place('J5', 38.1, 132.08, mir='y'); hook('J5')
b.place('J6', 38.1, 157.48, mir='y'); hook('J6')
b.place('JP1', 88.9, 134.62); hook('JP1')
b.place('JP2', 88.9, 160.02); hook('JP2')
b.place('D3', 139.7, 137.16); hook('D3')
b.place('JP3', 190.5, 134.62); hook('JP3')
b.place('R2', 228.6, 137.16); hook('R2')

missing = b.unplaced()
assert not missing, missing
b.finalize()
for (x0, y0, x1, y1) in frames:
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    c = Connection(type='polyline', points=[Position(snap(px), snap(py)) for px, py in pts], uuid=str(uuid.uuid4()))
    c.stroke = Stroke(width=0.15, type='dash'); b.sch.graphicalItems.append(c)
tb = TitleBlock(title='LegBoard (SPIDER LEG)', date='2026-12-12', company='Spider robot')
tb.comments = {1: 'Generated from design.py by gen_sch.py; netlist checked against the PCB',
               2: 'One per leg: 16 AWG feed -> 3 x XT30(2+2) actuator plugs, CAN pass-through'}
b.sch.titleBlock = tb
b.sch.to_file(OUT)
print('wrote', OUT)
