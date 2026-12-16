"""LegBoard (silkscreen "SPIDER LEG", no version number): parts, nets, placement and hand routes.

One board per leg. It takes the feed from the fused star junction on a soldered
16 AWG pigtail (XT30U-M plug on its far end) and fans it out to the three actuators (hip, femur, knee) on XT30(2+2)
plugs that carry both power and CAN. The CAN chain passes straight through
(GH on each short side), with a solder-jumper 120 ohm termination for the last
board on each chain.

Coordinates: board-local mm, origin = top-left corner, x right, y down,
viewed from the top (component side). The top edge faces the body centre
(16 AWG power pigtail), the bottom edge faces the hip (actuator plugs), and the CAN
chain plugs into the two short sides (front/back along the body).
"""

BOARD_W, BOARD_H = 51.0, 26.0
CORNER_R = 2.0

# ---------------------------------------------------------------- XT30 2+2 pin map
# LCSC C19268030 (Amass XT30PW(2+2)-M.G.B), right-angle male. Pad geometry from Amass's
# "installation hole dimensions" drawing: power pins 1.9 mm holes, 5.00 mm apart, 11.73 mm
# from the mating face; signal pins 0.6 mm square, 3.85 mm past power pin 2, 1.23 and 3.23 mm
# toward the face. No locating pegs. Pad 3 lands further from the face, so it is the UPPER
# signal pin on the connector face (CANH on the Steadywin driver, as Jeremy measured).
# Power polarity (confirmed 2026-12-07): GND = pad 2, next to the CAN pins; + = pad 1, the far pin.
XT30_VBAT_PAD, XT30_GND_PAD = 1, 2          # confirmed by Jeremy: GND is next to the CAN pins, + is the far pin
XT30_CANH_PAD, XT30_CANL_PAD = 3, 4

R0603 = 'Resistor_SMD:R_0603_1608Metric'
C0805 = 'Capacitor_SMD:C_0805_2012Metric'
GH4 = 'Connector_JST:JST_GH_SM04B-GHS-TB_1x04-1MP_P1.25mm_Horizontal'
JMP = 'Jumper:SolderJumper-2_P1.3mm_Open_RoundedPad1.0x1.5mm'

P = []
def part(ref, sym, value, fp, pins, place, mpn='', note='', lcsc='', hand=False):
    P.append(dict(ref=ref, sym=sym, value=value, fp=fp, pins=pins, place=place, mpn=mpn,
                  note=note, lcsc=lcsc, hand=hand))

XT30_FACE = 11.73               # power-pin row to mating face (Amass drawing)
XT30_P2 = 5.00                  # power pin pitch
XT30_SIG = (8.85, 1.23, 3.23)   # signal pins: x from pad 1, y (pad 3, pad 4) toward the face
Y_PAD = BOARD_H - XT30_FACE      # XT30 power-pad row (mating faces flush with the bottom edge)
XT30_X = (4.25, 21.15, 38.05)    # pad 1 of each actuator plug (16.9 mm pitch, ears 1 mm apart)
PIGTAIL = dict(x_vbat=22.75, x_gnd=28.25, y=2.7, drill=2.0, pad=4.2)   # 16 AWG leads, soldered through

# ---------------------------------------------------------------- connectors
part('J1', 'custom:PIGTAIL', 'POWER IN', 'PIGTAIL16',
     {1: 'VBAT', 2: 'GND'}, (PIGTAIL['x_vbat'], PIGTAIL['y'], 0), '16 AWG silicone pigtail, red + / black -, Amass XT30U-M plug on the far end',
     'solder through the holes; tie the pigtail to the bracket close to the board', '', hand=True)
for ref, x, label in zip(('J2', 'J3', 'J4'), XT30_X, ('M1', 'M2', 'M3')):
    pins = {XT30_VBAT_PAD: 'VBAT', XT30_GND_PAD: 'GND', XT30_CANH_PAD: 'CANH', XT30_CANL_PAD: 'CANL'}
    part(ref, 'custom:XT30_2P2', f'ACTUATOR {label}', 'XT30PW22M', pins, (x, Y_PAD, 0),
         'Amass XT30PW(2+2)-M.G.B (right angle, male)', 'power + CAN to one actuator', 'C19268030', hand=True)
# GH connectors on the short sides, faces 0.75 mm inside the edge. Dronecode: 1 V+, 2 CANH, 3 CANL, 4 GND.
# Pin 1 not connected; pin 4 reaches ground only through its jumper (JP1 / JP2), for a debug adapter.
part('J5', 'Connector_Generic:Conn_01x04', 'CAN', GH4, {1: '', 2: 'CANH', 3: 'CANL', 4: 'CAN_GND_A', 'MP': ''},
     (3.2, 6.4, 270), 'JST SM04B-GHS-TB', 'CAN chain (either direction)', 'C189895')
part('J6', 'Connector_Generic:Conn_01x04', 'CAN', GH4, {1: '', 2: 'CANH', 3: 'CANL', 4: 'CAN_GND_B', 'MP': ''},
     (BOARD_W - 3.2, 6.4, 90), 'JST SM04B-GHS-TB', 'CAN chain (either direction)', 'C189895')

# ---------------------------------------------------------------- 48 V input
part('C1', 'Device:C_Polarized', '22uF 63V', 'Capacitor_SMD:CP_Elec_6.3x7.7', {1: 'VBAT', 2: 'GND'}, (25.5, 8.7, 0),
     'Lelon VZH220M1JTR-0607, 22 uF 63 V, 6.3 x 7.7 mm SMD, 105 C',
     'local bulk; its ESR damps feed-inductance ringing (the drives carry their own bulk)', 'C249868')
part('D1', 'Diode:SMAJ51A', 'SMAJ51A', 'Diode_SMD:D_SMA', {1: 'VBAT', 2: 'GND'}, (16.8, 2.6, 180),
     'SMAJ51A (MDD), unidirectional, 51 V standoff, 62.7 V breakdown, 400 W', 'pad 1 = cathode; ESD / spike insurance only', 'C173506')
part('R1', 'Device:R', '47k', 'Resistor_SMD:R_1206_3216Metric', {1: 'VBAT', 2: 'LED_A'}, (35.0, 2.0, 180),
     'UNI-ROYAL 1206W4F4702T5E, 47 k 1% 250 mW 200 V', '~1 mA at 50 V, 50 mW; also bleeds C1 after power-off', 'C25833')
part('D2', 'Device:LED', 'green', 'LED_SMD:LED_0603_1608Metric', {1: 'GND', 2: 'LED_A'}, (35.0, 4.5, 180),
     'Everlight 19-217/GHC-YR1S2/3T, green 0603', '48 V present on this leg', 'C72043')

# ---------------------------------------------------------------- CAN
part('D3', 'Power_Protection:NUP2105L', 'NUP2105L', 'Package_TO_SOT_SMD:SOT-23', {1: 'CANH', 2: 'CANL', 3: 'GND'},
     (9.4, 3.8, 90), 'onsemi NUP2105LT1G', 'CAN ESD', 'C14486')
part('R2', 'Device:R', '120R', R0603, {1: 'TJ', 2: 'CANL'}, (41.95, 9.8, 270), 'UNI-ROYAL 0603WAF1200T5E, 120 ohm 1% 0603', 'CAN termination', 'C22787')
part('JP3', 'Jumper:SolderJumper_2_Open', 'TERM', JMP, {1: 'CANH', 2: 'TJ'}, (42.6, 7.025, 180), '',
     'bridge on the last board of each chain: 120 ohm across CANH/CANL')
part('JP1', 'Jumper:SolderJumper_2_Open', 'GND', JMP, {1: 'CAN_GND_A', 2: 'GND'}, (8.1, 8.9, 0), '',
     'open by default; bridge to ground J5 pin 4 (debug adapter)')
part('JP2', 'Jumper:SolderJumper_2_Open', 'GND', JMP, {1: 'GND', 2: 'CAN_GND_B'}, (42.6, 4.4, 0), '',
     'open by default; bridge to ground J6 pin 4 (debug adapter)')

# ---------------------------------------------------------------- mechanical
HOLES = [(17.0, 9.6), (34.0, 9.6)]
for i, (x, y) in enumerate(HOLES, 1):
    part(f'H{i}', None, 'M3', 'MHOLE_M3', {}, (x, y, 0))
HOLE_KEEPOUT_R = 3.5        # no copper on either layer: an M3 washer is 7 mm across

# ---------------------------------------------------------------- net classes
NETCLASSES = {
    'HV48': dict(nets=['VBAT', 'LED_A'], width=1.0, clearance=0.6),     # IPC-2221 B2, 31-100 V: 0.6 mm
    'CAN':  dict(nets=['CANH', 'CANL', 'TJ'], width=0.25, clearance=0.2),
    'SIG':  dict(nets=['CAN_GND_A', 'CAN_GND_B'], width=0.3, clearance=0.2),
}

# ---------------------------------------------------------------- routes
Y_CANH = Y_PAD + 2.45           # CANH trunk (top), under the plug bodies
Y_CANL = Y_PAD + XT30_SIG[2]    # CANL trunk (bottom), straight through every pad 4
XL_H, XL_L = 1.3, 2.0           # left drops (bottom), outside J2's + pin
ROUTES = []
def R(net, layer, *pts, w=None):
    ROUTES.append(dict(net=net, layer=layer, pts=list(pts), w=w))
VIAS = []
def VIA(net, x, y, d=0.6, drill=0.3):
    VIAS.append(dict(net=net, x=x, y=y, d=d, drill=drill))

# left GH (J5): pins at x 5.05; CANH y 5.775, CANL y 7.025. Vias at the pad tips, then down the left edge on the bottom.
R('CANH', 'F', ('J5', 2), (6.5, 5.775)); VIA('CANH', 6.5, 5.775)
R('CANH', 'B', (6.5, 5.775), (XL_H, 5.775), (XL_H, Y_CANH)); VIA('CANH', XL_H, Y_CANH)
R('CANL', 'F', ('J5', 3), (6.5, 7.025)); VIA('CANL', 6.5, 7.025)
R('CANL', 'B', (6.5, 7.025), (XL_L, 7.025), (XL_L, Y_CANL))
# CANH trunk (top), jogging up to each pad 3; ends at J4 pad 3
canh = [(XL_H, Y_CANH)]
for i, x0 in enumerate(XT30_X):
    sx, s3, _ = XT30_SIG
    canh += [(x0 + 7.3, Y_CANH), (x0 + 7.3, Y_PAD + s3), (x0 + sx, Y_PAD + s3)]
    if i < 2:
        canh += [(x0 + 10.5, Y_PAD + s3), (x0 + 10.5, Y_CANH)]
R('CANH', 'F', *canh)
# CANL trunk (bottom) through every pad 4
R('CANL', 'B', (XL_L, Y_CANL), (XT30_X[2] + XT30_SIG[0], Y_CANL))
# right GH (J6): pins at x 45.95; CANL y 5.775, CANH y 7.025
XR_H = XT30_X[2] + 7.3          # 45.35: same x as J4's CANH jog
R('CANH', 'F', ('J6', 2), (44.5, 7.025), (44.5, 11.0), (XR_H, 11.0), (XR_H, Y_PAD + XT30_SIG[1]))
R('CANL', 'F', ('J6', 3), (48.3, 5.775)); VIA('CANL', 48.3, 5.775)
R('CANL', 'B', (48.3, 5.775), (48.3, Y_CANL), (XT30_X[2] + XT30_SIG[0], Y_CANL))
# ESD clamp next to the left GH
R('CANH', 'F', (6.5, 5.775), (8.45, 5.775), ('D3', 1))
R('CANL', 'F', (6.5, 7.025), (10.35, 7.025), ('D3', 2))
R('GND', 'F', ('D3', 3), (9.4, 1.6), w=0.4); VIA('GND', 9.4, 1.6)
# termination: jumper from CANH, 120 ohm to CANL (via to the bottom CANL drop)
R('CANH', 'F', (44.5, 7.025), ('JP3', 1))
R('TJ', 'F', ('JP3', 2), ('R2', 1))
R('CANL', 'F', ('R2', 2), (41.95, 11.6)); VIA('CANL', 41.95, 11.6)
R('CANL', 'B', (41.95, 11.6), (48.3, 11.6))
# GH pin 4 jumpers
R('CAN_GND_A', 'F', ('J5', 4), (7.45, 8.275), ('JP1', 1))
R('GND', 'F', ('JP1', 2), (10.0, 8.9), w=0.4); VIA('GND', 10.0, 8.9)
R('CAN_GND_B', 'F', ('J6', 4), ('JP2', 2))
R('GND', 'F', ('JP2', 1), (40.6, 4.4), w=0.4); VIA('GND', 40.6, 4.4)
# LED
R('LED_A', 'F', ('R1', 2), (33.54, 4.5), ('D2', 2), w=0.4)
R('GND', 'F', ('D2', 1), (37.0, 4.5), w=0.4); VIA('GND', 37.0, 4.5)

# power-part ground vias (0.8 / 0.4 mm), to the bottom GND plane
for y in (7.3, 10.1):
    VIA('GND', 29.4, y, 0.8, 0.4); R('GND', 'F', ('C1', 2), (29.4, y), w=0.8)       # C1 negative pad
VIA('GND', 14.0, 4.6, 0.8, 0.4); R('GND', 'F', ('D1', 2), (14.0, 4.6), w=0.8)       # D1 anode

# ---------------------------------------------------------------- silkscreen (top, then bottom)
SILK_TOP = [
    ('IN+', 19.4, 5.3, 0.8), ('IN-', 31.4, 5.3, 0.8),
    ('CAN', 3.2, 11.9, 0.8), ('CAN', BOARD_W - 3.2, 11.9, 0.8),
    ('TERM', 38.9, 7.6, 0.8), ('GND', 8.1, 10.6, 0.8), ('GND', 42.6, 2.2, 0.8),
    ('48V', 35.0, 6.1, 0.8),
]
SILK_BOT = [                    # given in top-view coordinates; KiCad mirrors bottom text
    ('IN+', PIGTAIL['x_vbat'], 5.6, 0.8), ('IN-', PIGTAIL['x_gnd'], 5.6, 0.8),
    ('SPIDER LEG', 25.5, 7.2, 1.0),
    ('NOT HOT-PLUGGABLE', 25.5, 8.8, 0.8),
    ('GH: 2=H 3=L', 25.5, 10.4, 0.8),
    ('TERM ON LAST', 25.5, 12.0, 0.8),
]
