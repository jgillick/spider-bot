"""Spider PowerBoard (the robot's power distribution board): parts, nets, placement and hand routes.

One board for the whole robot, mounted flat under the battery's tail end.

  BAT+   live whenever the pack is plugged in: battery in (after the inline main fuse), out to the
         anti-spark switch, and the Pi tap: F9 (2 A) -> Pi main switch -> Pi feed.
  BUS+   live only when the anti-spark switch is on: bus in from the regen clamp -> 8 x 10 A fuses
         -> 8 leg sockets.
  GND    one plane for everything. Battery -, switch -, clamp - and all leg returns join on the board,
         so the anti-spark switch MUST break the positive lead (a negative-switching switch would be
         bypassed by this plane and the motors would never turn off).

Coordinates: board-local mm, origin = front-left corner, x right, y down, viewed from the top
(component side). In the robot (SpiderBody.step frame): robot X = -111 - y, robot Y = 75 - x,
so the top edge of the drawing faces the head, the left end is the robot's left (L legs)
and the board top surface sits near robot Z = -8.
"""
VERSION = '1.0'        # first version ordered; 0.1-0.7 were design iterations that were never built
BOARD_W, BOARD_H = 150.0, 46.0
CORNER_R = 2.0
ROBOT = dict(x0=-111.0, y0=75.0, z_top=-8.0)      # robot X at board y=0, robot Y at board x=0, Z of the top surface
ROD_STRIP = (69.0, 81.0)                          # board x under/over the two centre rods (robot |Y| < 6): keep leads and screws out

SOCKET_FP = 'Connector_AMASS:AMASS_XT30UPB-F_1x02_P5.0mm_Vertical'   # leg socket; pad 1 = chamfered end = -
SOCKET_H = 10.5                                   # XT30UPB-F height above the board: estimate, check a real part
FUSEH = 'FUSE3557'            # Keystone 3557-2 "2 in 1" holder: Low Profile MINI or standard-size (ATO/ATC) blade fuses, not regular MINI. Keystone sheet K75 p.47
HOLDER_MPN, FUSE_LEG, FUSE_PI = 'Keystone 3557-2', 'Littelfuse 0891010.NXS (Low Profile MINI 58 V 10 A, the largest allowed: the XT30 sockets are 15 A parts)', 'Littelfuse 0891002.NXS (Low Profile MINI 58 V 2 A)'
FUSE = dict(pitch=13.5, row=3.4, drill=1.8, pad=2.9, body=(19.8, 6.8, 7.4), stack_h=10.5)   # stack_h: holder + LP MINI fuse, estimate
VH2 = 'Connector_JST:JST_VH_B2P-VH-B_1x02_P3.96mm_Vertical'
XH2 = 'Connector_JST:JST_XH_B2B-XH-A_1x02_P2.50mm_Vertical'

P = []
def part(ref, sym, value, fp, pins, place, mpn='', note='', lcsc='', hand=True):
    P.append(dict(ref=ref, sym=sym, value=value, fp=fp, pins=pins, place=place, mpn=mpn, note=note, lcsc=lcsc, hand=hand))

# ---------------------------------------------------------------- leg columns
# Legs are numbered front to rear on each side: L1..L4 on the robot's left, R1..R4 on its right.
# Outermost column = front leg. J1-J4 / F1-F4 = L1-L4, J5-J8 / F5-F8 = R1-R4.
COL_PITCH = 9.5
LEGS = [('L1', 5.2), ('L2', 14.7), ('L3', 24.2), ('L4', 33.7), ('R1', 144.8), ('R2', 135.3), ('R3', 125.8), ('R4', 116.3)]
LEG_X = dict(LEGS)
Y_FUSE_IN, Y_FUSE_OUT = 9.4, 22.9         # fuse holder pads: BUS+ side, leg side (13.5 mm apart)
Y_LEG_P, Y_LEG_N = 31.0, 36.0             # socket pins: + (toward the fuse), - (toward the rear edge)
Y_BUS_BAND = 18.5                         # BUS+ pour over the fuse rows: front edge to here
LEG_ZONE = (19.3, 33.3)                   # per-leg + island, y range
GND_STRIP = (34.2, BOARD_H - 0.8)         # top-side GND strip behind the sockets, y range
for i, (leg, x) in enumerate(LEGS, 1):
    part(f'F{i}', 'Device:Fuse', '10A 58V LP MINI', FUSEH, {1: 'BUS+', 2: f'LEG_{leg}'}, (x + 1.7, Y_FUSE_IN, 270),
         'Keystone 3557-2 fuse holder (2 in 1, vertical, black)', f'leg {leg} fuse holder; fit a {FUSE_LEG}')
    part(f'J{i}', 'custom:XT30', f'LEG {leg}', SOCKET_FP, {1: 'GND', 2: f'LEG_{leg}'}, (x, Y_LEG_N, 90),
         'Amass XT30UPB-F30.G.Y (female, vertical PCB mount, 3.0 mm tails), 15 A 500 V',
         f'leg {leg} feed; + is the straight end of the housing, - the chamfered end', 'C108769')

# ---------------------------------------------------------------- trunk wire pads (8-12 AWG, soldered pigtails)
# All behind the battery and clear of the centre rods. + and - of each pair are 18.5 mm apart.
WIRE = dict(drill=5.0, pad=8.0)
part('J9', 'custom:WIRE2', 'BATTERY IN', 'WIRE2:18.5:0', {1: 'BAT+', 2: 'GND'}, (44.5, 29.5, 0),
     '8-12 AWG silicone pigtail to an XT90', 'from the pack, after the inline 25 A main fuse')
part('J10', 'custom:WIRE2', 'TO ANTI-SPARK SWITCH', 'WIRE2:18.5:0', {1: 'BAT+', 2: 'GND'}, (44.5, 40.0, 0),
     '8-12 AWG silicone pigtail', 'to the anti-spark switch input (switch must break the + lead)')
part('J11', 'custom:WIRE2', 'BUS IN', 'WIRE2:-18.5:0', {1: 'BUS+', 2: 'GND'}, (105.5, 29.5, 0),
     '8-12 AWG silicone pigtail', 'from the regen clamp output')
BAT_ISLAND = (39.6, 24.5, 49.6, 44.5)             # BAT+ copper joining the J9 and J10 + pads
BAT_TAB = (49.0, 26.55, 56.1, 29.75)               # ...and reaching F9

# ---------------------------------------------------------------- Pi tap
part('F9', 'Device:Fuse', '2A 58V LP MINI', FUSEH, {1: 'BAT+', 2: 'PISW_A'}, (54.5, 28.15, 270),
     'Keystone 3557-2 fuse holder (2 in 1, vertical, black)', f'Pi branch fuse holder; fit a {FUSE_PI}')
part('J12', 'Connector_Generic:Conn_01x02', 'PI SWITCH', VH2, {1: 'PISW_A', 2: 'PISW_B'}, (86.0, 40.5, 0),
     'JST B2P-VH-B (VH, 3.96 mm, 250 V 10 A)', 'to the guarded Pi main switch (>= 60 V DC); not polarised')
part('J13', 'Connector_Generic:Conn_01x02', 'PI FEED', XH2, {1: 'PISW_B', 2: 'GND'}, (97.0, 41.0, 0),
     'JST B2B-XH-A (XH, 2.5 mm, 250 V 3 A)', 'to Spider HAT J1, pin to pin: pin 1 = +')

# ---------------------------------------------------------------- bus LED (rear right, visible behind the battery)
part('R1', 'Device:R', '47k', 'Resistor_SMD:R_1206_3216Metric', {1: 'BUS+', 2: 'LED_A'}, (105.5, 37.2, 180),
     'UNI-ROYAL 1206W4F4702T5E, 47 k 1% 250 mW 200 V', '~1 mA at 50 V', 'C25833')
part('D1', 'Device:LED', 'green', 'LED_SMD:LED_0603_1608Metric', {1: 'GND', 2: 'LED_A'}, (105.5, 40.6, 180),
     'any green 0603 LED (e.g. Everlight 19-217/GHC-YR1S2/3T)', 'motor bus live', 'C72043')

# ---------------------------------------------------------------- mechanical
# (x, y, copper keepout radius, drill, screw). None sit over the centre rods.
# H5/H6 hold the socket rows down; they stay M2.5 so the carrier's bosses still match (XT30 sockets since v0.6 leave more room).
HOLES = [(3.0, 3.0, 4.5, 3.2, 'M3'), (BOARD_W - 3.0, 3.0, 4.5, 3.2, 'M3'), (57.0, 4.5, 4.5, 3.2, 'M3'), (93.0, 4.5, 4.5, 3.2, 'M3'),
         (19.45, 43.4, 3.5, 2.7, 'M2.5'), (BOARD_W - 19.45, 43.4, 3.5, 2.7, 'M2.5')]
for i, (x, y, _, _, scr) in enumerate(HOLES, 1):
    part(f'H{i}', None, scr, f'MHOLE_{i}', {}, (x, y, 0))

# ---------------------------------------------------------------- net classes (everything is at pack voltage)
ALL_NETS = ['BAT+', 'BUS+', 'GND', 'PISW_A', 'PISW_B', 'LED_A'] + [f'LEG_{leg}' for leg, _ in LEGS]
NETCLASSES = {'HV48': dict(nets=ALL_NETS, width=1.2, clearance=0.6)}      # IPC-2221 B2, 31-100 V: 0.6 mm

# ---------------------------------------------------------------- routes
ROUTES, VIAS = [], []
def R(net, layer, *pts, w=None): ROUTES.append(dict(net=net, layer=layer, pts=list(pts), w=w))
def VIA(net, x, y, d=1.2, drill=0.6): VIAS.append(dict(net=net, x=x, y=y, d=d, drill=drill))
# Pi tap: F9 leg side -> between the BAT-/ASW- pads -> J12 pin 1; J12 pin 2 -> J13 pin 1 (2 A, 1.2 mm)
R('PISW_A', 'F', (51.1, 41.65), (54.5, 41.65), (54.5, 34.75), (57.5, 34.75))
R('PISW_A', 'F', (57.5, 34.75), (68.5, 34.75), w=0.7)       # narrow between the bare BAT-/ASW- pads: 0.9 mm each side
R('PISW_A', 'F', (68.5, 34.75), (82.5, 34.75), (82.5, 40.5), ('J12', 1))
R('PISW_B', 'F', ('J12', 2), (89.96, 37.7), (97.0, 37.7), ('J13', 1))
# LED
R('LED_A', 'F', ('R1', 2), (104.04, 40.6), ('D1', 2), w=0.4)
R('GND', 'F', ('D1', 1), (108.4, 40.6), w=0.4); VIA('GND', 108.4, 40.6)

# ---------------------------------------------------------------- pours: (layer, net, (x0, y0, x1, y1), priority)
E = 0.8            # GND pours to here from the board edge
EP = 1.5           # positive pours stay this far from the board edge
ZONES = [('B', 'GND', (E, E, BOARD_W - E, BOARD_H - E), 0),
         ('F', 'BUS+', (EP, EP, BOARD_W - EP, Y_BUS_BAND), 0),
         ('F', 'BUS+', (39.2, Y_BUS_BAND - 1.0, 111.3, 22.5), 0),        # wider trunk across the centre
         ('F', 'BUS+', (99.6, 21.5, 111.3, 38.7), 0),                    # down to the BUS+ pad and R1
         ('F', 'BAT+', BAT_ISLAND, 1), ('F', 'BAT+', BAT_TAB, 1),
         ('F', 'GND', (E, GND_STRIP[0], 38.6, GND_STRIP[1]), 1),
         ('F', 'GND', (BOARD_W - 38.6, GND_STRIP[0], BOARD_W - E, GND_STRIP[1]), 1)]
for leg, x in LEGS:
    ZONES.append(('F', f'LEG_{leg}', (max(x - 4.4, EP), LEG_ZONE[0], min(x + 4.4, BOARD_W - EP), LEG_ZONE[1]), 1))
SOLID_REFS = [f'J{i}' for i in range(1, 9)] + [f'F{i}' for i in range(1, 10)] + ['J9', 'J10', 'J11']   # no thermal reliefs

# ---------------------------------------------------------------- silkscreen (1.0 mm minimum)
SILK_TOP = [('BAT+', 44.5, 23.7, 1.1), ('BAT-', 63.0, 23.7, 1.1), ('ASW+', 44.5, 45.1, 1.0), ('ASW-', 63.0, 45.1, 1.0),
            ('BUS+', 105.5, 23.7, 1.1), ('BUS-', 87.0, 23.7, 1.1),
            ('F9 2A 58V', 53.6, 23.7, 1.0), ('PI SW', 76.4, 42.6, 1.0), ('PI', 99.8, 35.9, 1.0),
            ('+', 97.0, 35.9, 1.0), ('LIVE', 44.5, 34.75, 1.0), ('BUS LED', 105.5, 43.3, 1.0),
            ('58V ONLY  10A MAX', 19.45, 2.8, 1.0), ('58V ONLY  10A MAX', BOARD_W - 19.45, 2.8, 1.0),
            ('PLUG LEGS ONLY WITH THE BUS OFF', 75.0, 11.5, 1.0), ('BAT+ IS LIVE WHEN THE PACK IS CONNECTED', 75.0, 15.0, 1.0),
            ('SWITCH THE + LEAD ONLY', 75.0, 18.5, 1.0)]
for leg, x in LEGS:
    SILK_TOP += [(leg[1], x, 44.3, 1.3)]   # number only: the board may be fitted either way round. The library footprint prints + and - itself
SILK_BOT = [(f'SPIDER POWERBOARD v{VERSION}', 75.0, 8.5, 1.5), ('2 OZ COPPER', 75.0, 11.5, 1.0),
            ('GND PLANE', 75.0, 43.5, 1.0),      # warnings are on the top, the side that shows
            ('BAT+', 44.5, 23.7, 1.0), ('BAT-', 63.0, 23.7, 1.0), ('ASW+', 44.5, 45.1, 1.0), ('ASW-', 63.0, 45.1, 1.0),
            ('BUS+', 105.5, 23.7, 1.0), ('BUS-', 87.0, 23.7, 1.0)]
for leg, x in LEGS:
    SILK_BOT += [('+', x, 26.3, 1.0), ('-', x, 43.2, 1.0)]

# ---------------------------------------------------------------- not on the board, but needed to use it
MATING = [
    ('Leg fuses', 8, 'Littelfuse Low Profile MINI 58 V 10 A, 0891010.NXS', 'plus spares; do not fit anything larger than 10 A (.NXS is the bulk code; DigiKey sells singles). Ordinary 32 V blade fuses also fit the holder and must not be used'),
    ('Pi fuse', 1, 'Littelfuse Low Profile MINI 58 V 2 A, 0891002.NXS', 'plus spares'),
    ('Main fuse', 1, 'Littelfuse MAXI 58 V Slo-Blo 25 A, 0999025.ZXN', 'between the pack and J9. Sized to the regen clamp (ODrive: 20 A forward in free air); the board copper is good for 40 A'),
    ('Main fuse holder', 1, 'NOT CHOSEN: inline MAXI holder with a stated rating of 58 V DC or more', "Littelfuse's own inline MAXI holders are 32 V parts; alternatively a bolt-down 58 V fuse and holder"),
    ('Leg cable plugs', 8, 'Amass XT30U-M (male, cable type)', 'on the PowerBoard end of each leg feed. Use 16 AWG silicone wire: it is what the XT30 cups are made for (Amass lists 20 A for 16 AWG) and it fits the leg board pigtail holes'),
    ('Pack connector', 1, 'Amass XT90 male, on the J9 pigtail', "mates with the pack's female XT90-S. This is the only connector in the trunk"),
    ('J10 and J11 leads', 2, 'no connector: solder or crimp-splice straight to the anti-spark switch and the regen clamp', 'a connector here could accept the pack or a leg cable and bypass the switch and E-stop. If J11 must unplug, use an XT60 (not an XT30, which a leg cable fits), never an XT90'),
    ('Pi switch plug', 1, 'JST VHR-2N housing + 2 x SVH-21T-P1.1 contacts', 'J12, 18-22 AWG'),
    ('Pi feed plug', 2, 'JST XHP-2 housing + 2 x SXH-001T-P0.6 contacts each', 'J13 to HAT J1, 22 AWG, pin to pin'),
    ('Pi main switch', 1, 'NOT CHOSEN: guarded toggle rated 60 V DC or more at 2 A', 'in series with the Pi feed'),
    ('Anti-spark switch', 1, 'NOT CHOSEN: must switch the positive lead', 'candidate: Flipsky Anti Spark Switch Aluminum PCB/CASE V1.0, if confirmed positive-side'),
    ('Regen clamp + brake resistor', 1, 'NOT CHOSEN: ODrive Regen Clamp preferred', 'between the switch and J11'),
    ('Mounting hardware', 6, '4 x M3 and 2 x M2.5 (H5, H6) screws, insulating standoffs', 'M3 head or washer up to 6 mm; M2.5 head up to 4.5 mm, low head, no washer'),
    ('Trunk wire', 1, '10 AWG silicone, red and black (8-12 AWG fits the pads)', 'J9, J10, J11'),
    ('Leg wire', 1, '16 AWG silicone, red and black', 'about 3 m per colour for all eight legs'),
    ('Small wire and heat-shrink', 1, '18-22 AWG; heat-shrink boots for the trunk joints', 'J12, J13; cover the BAT+ joints on both faces'),
]
