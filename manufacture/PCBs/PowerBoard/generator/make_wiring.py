"""Wiring diagram: what each pad and connector on the board goes to in the rest of the robot.
Writes fab/spider_powerboard_wiring.pdf and .png. Runs after make_fab.py (which clears the fab folder)."""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
HERE = os.path.dirname(os.path.abspath(__file__)); import sys; sys.path.insert(0, HERE); import design as D; FAB = os.path.abspath(f'{HERE}/../fab')
LIVE, SWITCHED, OFFB, PAD = '#f6dcdc', '#dcefe6', '#f2f2f2', '#ffffff'
fig, ax = plt.subplots(figsize=(13, 8.6))
def box(x, y, w, h, title, sub='', fc=OFFB, ec='#444', bold=True, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec=ec, lw=1))
    n = sub.count('\n') + 1 if sub else 0
    ax.text(x + w / 2, y + h / 2 + (0.9 + 0.75 * n if sub else 0), title, ha='center', va='center', fontsize=fs, weight='bold' if bold else 'normal')
    if sub: ax.text(x + w / 2, y + h / 2 - 1.3, sub, ha='center', va='center', fontsize=7.8, color='#444', linespacing=1.25)
def arrow(a, b, both=False, label='', dy=1.3):
    ax.annotate('', b, a, arrowprops=dict(arrowstyle='<->' if both else '->', lw=1.3, color='#222'))
    if label: ax.text(min(a[0], b[0]) + 1.0, (a[1] + b[1]) / 2 + dy, label, ha='left', fontsize=7.5, color='#333')
# the board
ax.add_patch(FancyBboxPatch((44, 6), 42, 84, boxstyle='round,pad=0,rounding_size=1.5', fc='#fafafa', ec='k', lw=1.4))
ax.text(46, 87, 'PowerBoard', fontsize=11, weight='bold', va='center')
ax.add_patch(FancyBboxPatch((46, 44), 38, 40, boxstyle='round,pad=0,rounding_size=1', fc=LIVE, ec='#b04040', lw=0.9))
ax.text(47.5, 81.6, 'BAT+ side (always live)', fontsize=7.8, color='#8a2a2a', va='center')
ax.add_patch(FancyBboxPatch((46, 8), 38, 33, boxstyle='round,pad=0,rounding_size=1', fc=SWITCHED, ec='#2a7a5a', lw=0.9))
ax.text(47.5, 38.6, 'BUS+ side (switched)', fontsize=7.8, color='#1f5c44', va='center')
box(48, 72, 34, 7, 'J9   BAT+ / BAT−', 'solder pads; pigtail ends in XT90 male', PAD)
box(48, 63, 34, 7, 'J10   ASW+ / ASW−', 'solder pads; wired straight to the switch', PAD)
box(48, 54, 34, 7, 'J12   PI SW', 'JST VH-2, after F9 (2 A)', PAD)
box(48, 45.5, 34, 7, 'J13   PI + / −', 'JST XH-2, pin 1 = +', PAD)
box(48, 27, 34, 7, 'J11   BUS+ / BUS−', 'solder pads; wired straight to the clamp', PAD)
box(48, 10, 34, 14, 'J1–J8   leg sockets', 'XT30 female, one per leg\neach behind its own 10 A fuse (F1–F8)\nsilkscreen 1 2 3 4 | 4 3 2 1, 1 = outer socket', PAD)
# off-board, power path (left)
box(0, 80, 28, 8, 'Battery pack', '12S, BMS inside, XT90-S (female)')
box(0, 68.5, 28, 8, 'Main fuse', 'MAXI 58 V 25 A, inline')
box(0, 52, 28, 10, 'Anti-spark switch', 'must break the + lead; button loop in\nseries with HAT relay and E-stop')
box(0, 25.5, 28, 10, 'Regen clamp', 'with brake resistor')
arrow((14, 80), (14, 76.5))
arrow((28, 73.5), (48, 75.5), label='battery in', dy=1.6)
arrow((48, 66.5), (28, 58.5), label='to switch input', dy=3.0)
arrow((14, 52), (14, 35.5), label='')
ax.text(15.5, 43.5, 'switch output\nto clamp input', fontsize=7.5, color='#333', va='center')
arrow((28, 30.5), (48, 30.5), label='clamp output')
# off-board, loads (right)
box(100, 52.5, 30, 10, 'Pi main switch', 'guarded, rated ≥ 60 V DC\nin series with the Pi feed')
box(100, 43, 30, 8, 'Spider HAT J1', 'pin to pin; powers the Pi')
box(100, 10, 30, 14, '8 leg boards', '16 AWG feed, XT30 male plug\nIN+ / IN− pigtail on each board\nthen 3 actuators per leg')
arrow((86.6, 57.5), (100, 57.5), both=True, label='2 wires')
arrow((86.6, 48.5), (100, 47), label='Pi power', dy=1.8)
arrow((86.6, 17), (100, 17), label='8 cables')
ax.text(65, 2.2, 'BAT+ is live when the pack is connected; BUS+ only when the anti-spark switch is on. Each pad pair is a + and a − wire; J12 is two wires in the + feed.\n'
        'All − pads share one ground plane on the board, so the switch (and anything else between BAT and BUS) must act on the + lead. The − wires to the switch and clamp\nare reference wires: most return current stays in the board. No connectors on the J10 or J11 leads. Plug legs only with the bus off: check with a meter, not only the LED.',
        ha='center', va='center', fontsize=8.2)
ax.set_xlim(-2, 132); ax.set_ylim(-1, 92); ax.set_aspect('equal'); ax.axis('off')
ax.set_title(f'Spider PowerBoard v{D.VERSION}: what each pad connects to', fontsize=12)
fig.savefig(f'{FAB}/spider_powerboard_wiring.pdf', bbox_inches='tight'); fig.savefig(f'{FAB}/spider_powerboard_wiring.png', dpi=140, bbox_inches='tight')
print('wiring diagram written')
