"""Wired schematic for the Spider HAT, generated from design.py.

Each functional block is drawn with real wires between pins, power symbols for
supply nets, and global labels only where a signal leaves the block (mostly to
the Pi header). Two passes: the first measures every block, the second packs
the blocks onto an A2 sheet.
"""
import os, sys, uuid
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kiutils.items.common import Position, Stroke
from kiutils.items.schitems import Connection
from kiutils.items.common import TitleBlock
import design as D
from schbuild import Builder, box_symbol, snap

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out', 'spider_hat.kicad_sch')
PAPER = 'A2'
PAPER_WH = {'A1': (841, 594), 'A2': (594, 420), 'A3': (420, 297)}[PAPER]

parts = {p['ref']: p for p in D.P}
GPIO = {3: 'GPIO2', 5: 'GPIO3', 8: 'GPIO14', 10: 'GPIO15', 11: 'GPIO17 RTS', 19: 'GPIO10', 21: 'GPIO9', 23: 'GPIO11',
        24: 'GPIO8 CE0', 26: 'GPIO7 CE1', 22: 'GPIO25', 18: 'GPIO24', 35: 'GPIO19', 38: 'GPIO20', 40: 'GPIO21',
        12: 'GPIO18', 15: 'GPIO22', 32: 'GPIO12', 37: 'GPIO26', 31: 'GPIO6', 27: 'GPIO0', 28: 'GPIO1'}
POWER = {'GND', '3V3', '5V', 'VIN48', '5V_BUCK', '5V_LED', 'VISO', 'GND_ISO', '3V3_ISO_SUP'}

b = None
ORIG = {}
blocks = []


def decap(ref, x, y, fields=None):
    """vertical capacitor with pin 1 at block-local (x, y); power symbols on both ends"""
    p = parts[ref]
    b.place_pin(ref, 1, b.P(x, y), fields=fields)
    b.pwr(p['pins'][1], b.tip(ref, 1))
    b.pwr(p['pins'][2], b.tip(ref, 2))


def shunt(ref, pt, bottom_net=None, fields=None):
    """vertical 2-pin part hanging down from pt (pin 1 on top); power symbol on pin 2"""
    b.place_pin(ref, 1, pt, fields=fields)
    if bottom_net:
        b.pwr(bottom_net, b.tip(ref, 2))


def block(key, title):
    x, y = ORIG.get(key, (0, 0))
    b.origin(x, y)
    blocks.append(dict(key=key, title=title, w0=len(b.wires), bb0=len(b.bboxes), g0=len(b.sch.globalLabels),
                       l0=len(b.sch.labels)))


# ===================================================================== Pi header
def header_block():
    block('hdr', 'Raspberry Pi 40-pin header')
    b.place('J9', 0, 0, fields=((1.27, -26.67, 'center'), (1.27, 30.48, 'center')))
    for n in range(1, 41):
        net = D.PI_PINS.get(n, '')
        odd = n % 2 == 1
        d = 'left' if odd else 'right'
        if not net:
            b.nc('J9', n); continue
        e = b.stub('J9', n, 2 if net in POWER else 1)
        if net in POWER:
            b.pwr(net, e, d)
        else:
            b.glabel(net, e, d)
        if n in GPIO:
            ty = b.tip('J9', n)[1]
            b.text(GPIO[n], (b.ox + (-30.48 if odd else 35.56), ty), h=1.0, just='right' if odd else 'left')


# ===================================================================== 12S -> 5 V
def power_block():
    block('pwr', 'Power: 12S pack -> 5 V buck -> ideal diode -> 5 V rail (Pi + logic)')
    b.place('J1', 0, 0, mir='y', fields=((-1.27, -3.81, 'center'), (-3.81, 13.97, 'left')))
    vin = b.tip('J1', 1)                                        # (5.08, 0)
    e = b.stub('J1', 2); e = b.go(e, dy=2); b.pwr('GND', e)
    b.flag(b.P(10.16, 0)); b.pwr('VIN48', b.P(15.24, 0))
    b.place_pin('D1', 1, b.P(17.78, 0), rot=270, fields=((0, 12.4, 'center'), (0, 14.2, 'center'))); b.pwr('GND', b.tip('D1', 2))
    shunt('C1', b.P(35.56, 0), 'GND')
    shunt('C30', b.P(27.94, 0), 'GND', fields=((0, 12.7, 'center'), (0, 14.5, 'center')))
    shunt('C2', b.P(48.26, 0), 'GND', fields=((0, 12.7, 'center'), (0, 14.5, 'center')))
    b.place_pin('U1', 5, b.P(60.96, 0), fields=((-7.62, -12.7, 'left'), (-7.62, 12.7, 'left')))
    b.W(vin, b.tip('U1', 5))
    b.W(b.tip('U1', 5), b.tip('U1', 6))
    e = b.stub('U1', 2); b.label('U1_EN', e, 'left')
    b.W(b.tip('U1', 3), b.tip('U1', 4)); e = b.stub('U1', 3); b.label('U1_VRP', e, 'left')
    e = b.stub('U1', 1); b.label('U1_PG', e, 'right')
    b.W(b.tip('U1', 11), b.tip('U1', 12))
    b.W(b.tip('U1', 7), b.tip('U1', 8), b.tip('U1', 9), b.tip('U1', 10))
    b.pwr('GND', b.go(b.tip('U1', 10), dy=1))
    vout = b.tip('U1', 11)                                      # (81.28, 0)
    b.pwr('5V_BUCK', b.P(86.36, 0))
    shunt('C4', b.P(93.98, 0), 'GND')
    b.flag(b.P(99.06, 0))
    xq = 132.08
    # Q1: rot 90 + mirror y -> S left, D right, G bottom
    b.place('Q1', xq, 2.54, rot=90, mir='y', fields=((-1.27, -8.89, 'center'), (-1.27, -6.6, 'center')))
    s_ = b.tip('Q1', 1); d_ = b.tip('Q1', 5); gt = b.tip('Q1', 4)
    b.W(vout, s_)
    b.place('U2', xq, 20.32)
    b.W(gt, b.tip('U2', 5))
    b.label('LM_GATE', (gt[0], gt[1] + 1.27), 'right')
    an = b.tip('U2', 6); b.W(an, (an[0], b.oy))
    ca = b.tip('U2', 4); b.W(ca, (ca[0], b.oy))
    vc = b.tip('U2', 1)                                         # (xq-12.7, 22.86)
    xc3 = vc[0] - 10.16
    b.W(vc, (xc3, vc[1]))
    b.place_pin('C3', 1, (xc3, vc[1] - 5.08), rot=180, fields='left')
    b.W((xc3, vc[1]), b.tip('C3', 1))
    b.W(b.tip('C3', 2), (xc3, b.oy))
    b.label('LM_VCAP', (xc3 + 1.27, vc[1]), 'right')
    en = b.tip('U2', 3); xen = xc3 - 5.08
    b.W(en, (xen, en[1]), (xen, b.oy))
    b.pwr('GND', b.tip('U2', 2))
    # 5 V rail
    x5 = b.P(xq + 45.72, 0)
    b.W(d_, x5)
    b.pwr('5V', b.P(xq + 15.24, 0))
    shunt('C5', b.P(xq + 22.86, 0), 'GND', fields='left')
    b.place_pin('D5', 1, b.P(xq + 30.48, 0), rot=270, fields='right'); b.pwr('GND', b.tip('D5', 2))
    b.place_pin('R1', 1, x5, fields='right')
    e = b.W(b.tip('R1', 2), (x5[0], b.tip('R1', 2)[1] + 2.54))
    b.label('PWR_LED', (x5[0], e[1] - 1.27), 'right')
    b.place_pin('D2', 2, e, rot=90, fields='right')
    b.pwr('GND', b.tip('D2', 1))
    b.text('D42V55F5 EN / VRP / PG unused; labelled so their pads get high-voltage spacing', b.P(0, 27.94), h=1.0)
    b.text('U2 + Q1: ideal diode (blocks USB-C back-feed into the buck).  C30: damps hot-plug ringing.  D5: 5 V clamp.', b.P(0, 30.48), h=1.0)


# ===================================================================== CAN channel
def can_block(n, refs, extra_decap=None):
    u_ctl, u_xcv, y, d, jp_t, jp_g, rt1, rt2, ct, cy1, cy2, cv1, cx1, cx2, rint, rcs = refs
    s = f'CAN{n}'
    J = 'J2' if n == 0 else 'J3'
    block(f'can{n}', f'CAN {"A" if n == 0 else "B"} (can{n}): MCP2518FD controller + MCP2562FD transceiver')
    b.place(u_ctl, 0, 0)
    for pin, net in (('11', 'SPI0_MOSI'), ('12', 'SPI0_MISO'), ('10', 'SPI0_SCLK')):
        b.glabel(net, b.stub(u_ctl, pin), 'left')
    j = b.W(b.tip(u_ctl, 13), b.P(-38.1, -2.54))
    b.place_pin(rcs, 1, j, rot=180, fields='left'); b.pwr('3V3', b.tip(rcs, 2))
    b.glabel(f'{s}_CS', b.go(j, dx=-1), 'left')
    # crystal + load caps
    o2 = b.tip(u_ctl, 5); o1 = b.tip(u_ctl, 6)
    b.place(y, -27.94, 25.4, mir='y', fields=((0, 12.7, 'center'), (0, 14.5, 'center')))
    p1 = b.tip(y, 1); p3 = b.tip(y, 3)
    b.W(o1, (p1[0], o1[1]), p1)
    b.W(o2, (p3[0], o2[1]), p3)
    b.label(f'{s}_OSC1', (p1[0], p1[1] - 6.35), 'up')
    b.label(f'{s}_OSC2', (p3[0], p3[1] - 6.35), 'up')
    e = b.W(p1, (p1[0] + 6.35, p1[1])); shunt(cy1, e, 'GND', fields='right')
    e = b.W(p3, (p3[0] - 6.35, p3[1])); shunt(cy2, e, 'GND', fields='left')
    b.pwr('GND', b.tip(y, 4)); b.pwr('GND', b.tip(y, 2), 'up')
    b.pwr('3V3', b.tip(u_ctl, 14)); b.pwr('GND', b.tip(u_ctl, 7))
    for pin in ('3', '8', '9'):
        b.nc(u_ctl, pin)
    # transceiver
    b.place(u_xcv, 50.8, 0)
    b.W(b.tip(u_ctl, 1), b.tip(u_xcv, 1))
    b.label(f'{s}_TXD', b.P(17.78, -5.08), 'right')
    b.W(b.tip(u_ctl, 2), b.P(30.48, -7.62), b.P(30.48, -2.54), b.tip(u_xcv, 4))
    b.label(f'{s}_RXD', b.P(17.78, -7.62), 'right')
    # INT + pull-up
    j = b.W(b.tip(u_ctl, 4), b.P(17.78, 2.54), b.P(17.78, 20.32), b.P(25.4, 20.32))
    b.place_pin(rint, 1, j, rot=180, fields='right'); b.pwr('3V3', b.tip(rint, 2))
    b.glabel(f'{s}_INT', b.go(j, dx=1), 'right')
    b.pwr('3V3', b.stub(u_xcv, 5), 'left')
    e = b.stub(u_xcv, 8); b.pwr('GND', b.go(e, dy=1))
    b.pwr('5V', b.tip(u_xcv, 3)); b.pwr('GND', b.tip(u_xcv, 2))
    # bus side
    yl = 27.94
    ch = b.tip(u_xcv, 7); cl = b.tip(u_xcv, 6)
    b.place(d, 81.28, 10.16, rot=90, mir='x', fields=((3.81, -3.81, 'left'), (3.81, -1.9, 'left')))
    b.place_pin(J, 2, b.P(121.92, -2.54), fields=((0, -6.35, 'center'), (5.08, 7.62, 'left')))
    b.W(ch, b.tip(J, 2))
    b.label(f'{s}_H', b.P(76.2, -2.54), 'right')
    b.W(cl, b.P(66.04, 2.54), b.P(66.04, yl), b.P(116.84, yl), b.P(116.84, 0), b.tip(J, 3))
    b.label(f'{s}_L', b.P(76.2, yl), 'right')
    b.W(b.P(73.66, -2.54), b.P(73.66, 7.62), b.tip(d, 1))
    b.W(b.P(71.12, yl), b.P(71.12, 12.7), b.tip(d, 2))
    b.pwr('GND', b.go(b.tip(d, 3), dx=1))
    b.nc(J, 1)
    # split termination ladder
    b.place_pin(rt1, 1, b.P(99.06, -2.54), fields='left')
    e = b.W(b.tip(rt1, 2), b.P(99.06, 7.62))
    b.place_pin(rt2, 1, e, fields='left')
    e = b.W(b.tip(rt2, 2), b.P(99.06, 17.78))
    b.label(f'{s}_TJ', b.P(99.06, 16.51), 'right')
    b.place_pin(jp_t, 1, e, rot=270, fields='left')
    b.W(b.tip(jp_t, 2), b.P(99.06, yl))
    e = b.W(b.P(99.06, 7.62), b.P(111.76, 7.62))
    b.label(f'{s}_TMID', b.P(101.6, 7.62), 'right')
    shunt(ct, e, 'GND')
    # CAN ground jumper
    e = b.W(b.tip(J, 4), b.P(119.38, 2.54), b.P(119.38, 35.56))
    b.label(f'{s}_GND', b.P(119.38, 33.02), 'left')
    b.place_pin(jp_g, 1, e, rot=270, fields='left')
    b.pwr('GND', b.tip(jp_g, 2))
    # decoupling
    rs = [cv1, cx2, cx1] + ([extra_decap] if extra_decap else [])
    for i, r in enumerate(rs):
        decap(r, 17.78 + 12.7 * i, 38.1)
    b.text(f'{cv1}: {u_ctl} VDD   {cx2}: {u_xcv} VIO   {cx1}: {u_xcv} VDD' + (f'   {extra_decap}: 3V3 bulk' if extra_decap else ''),
           b.P(15.24, 53.34), h=1.0)
    b.text('TERM: bridge only on the board at the end of the chain (2 x 60.4R split + 4.7nF)', b.P(68.58, 53.34), h=1.0)
    b.text('CANGND: open by default (GH pin 4 isolated unless bridged)', b.P(68.58, 55.88), h=1.0)


# ===================================================================== IMU / EEPROM / Qwiic
def imu_block():
    block('imu', 'IMU (SPI1), HAT ID EEPROM, Qwiic I2C')
    b.place('J4', 60.96, 0, fields=((0, -10.16, 'center'), (0, 13.97, 'center')))
    e = b.go(b.tip('J4', 1), dx=-1); b.pwr('3V3', b.go(e, dy=-1))
    b.pwr('GND', b.stub('J4', 2), 'left')
    b.pwr('GND', b.stub('J4', 4), 'left')
    # fan-out to series resistors (rows spaced 5.08)
    rows = {3: (None, -2.54), 5: (45.72, 12.7), 6: (48.26, 17.78), 7: (50.8, 22.86), 8: (53.34, 27.94)}
    xr = 33.02
    ends = {}
    for pin, (xj, yt) in rows.items():
        t = b.tip('J4', pin)
        if xj is None:
            ends[pin] = b.W(t, b.P(xr, yt))
        else:
            ends[pin] = b.W(t, (b.P(xj, 0)[0], t[1]), b.P(xj, yt), b.P(xr if pin != 8 else 22.86, yt))
    for pin, ref, rot, rn, gl, lab in ((3, 'R12', 90, 2, 'SPI1_SCLK', 'IMU_SCLK'), (5, 'R13', 90, 2, 'SPI1_MOSI', 'IMU_MOSI'),
                                       (6, 'R14', 270, 1, 'SPI1_MISO', 'IMU_MISO'), (7, 'R15', 90, 2, 'IMU_CS_G', 'IMU_CS')):
        b.place_pin(ref, rn, ends[pin], rot=rot, fields=((-0.635, -1.9, 'right'), (0.635, -1.9, 'left')))
        other = 1 if rn == 2 else 2
        b.glabel(gl, b.go(b.tip(ref, other), dx=-1), 'left')
        b.label(lab, (ends[pin][0] + 3.81, ends[pin][1]), 'right')
    b.glabel('IMU_INT', ends[8], 'left')
    decap('C19', 73.66, -7.62)
    b.text('33R series resistors at the connector (cable to the IMU 27 click)', b.P(10.16, 33.02), h=1.0)

    # ---- HAT ID EEPROM
    ey = 12.7
    b.place('U11', 0, 50.8 + ey)
    a = [b.stub('U11', p) for p in (1, 2, 3)]
    b.W(a[0], a[1], a[2], b.P(-12.7, 58.42 + ey)); b.pwr('GND', b.P(-12.7, 58.42 + ey))
    b.pwr('3V3', b.tip('U11', 8)); b.pwr('GND', b.tip('U11', 4))
    j = b.W(b.tip('U11', 5), b.P(12.7, 48.26 + ey), b.P(12.7, 35.56 + ey), b.P(25.4, 35.56 + ey))
    b.place_pin('R24', 1, j, rot=180, fields='left'); b.pwr('3V3', b.tip('R24', 2))
    b.glabel('ID_SD', b.go(j, dx=1), 'right')
    j = b.W(b.tip('U11', 6), b.P(17.78, 50.8 + ey))
    b.place_pin('R25', 1, j, rot=180, fields='right'); b.pwr('3V3', b.tip('R25', 2))
    b.glabel('ID_SC', b.W(j, b.P(27.94, 50.8 + ey)), 'right')
    j = b.W(b.tip('U11', 7), b.P(20.32, 53.34 + ey))
    b.label('EE_WP', b.P(11.43, 53.34 + ey), 'right')
    b.place_pin('JP7', 1, j, rot=270, fields='left'); b.pwr('GND', b.tip('JP7', 2))
    e = b.W(j, b.P(25.4, 53.34 + ey))
    b.place_pin('R23', 1, e, rot=90, fields='below')
    b.pwr('3V3', b.tip('R23', 2), 'right')
    decap('C29', -25.4, 45.72 + ey)
    b.text('EE_WE: bridge to write the HAT ID EEPROM', b.P(-12.7, 69.85 + ey), h=1.0)

    # ---- Qwiic (connector mirrored so GND is the bottom pin)
    b.place('J8', 101.6, 48.26 + ey, mir='x', fields=((0, -8.89, 'center'), (0, 8.89, 'center')))
    e = b.stub('J8', 1); b.pwr('GND', b.go(e, dy=1))
    b.pwr('3V3', b.stub('J8', 2), 'left')
    for pin, net in ((3, 'I2C_SDA'), (4, 'I2C_SCL')):
        t = b.tip('J8', pin)
        b.glabel(net, b.W(t, (t[0] - 12.7, t[1])), 'left')


# ===================================================================== Eye LEDs
def led_block():
    block('led', 'Eye LEDs: PTC-fused 5 V, data direct at 3.3 V or via 74AHCT1G125')
    b.place('U7', 0, 0, fields=((7.62, -10.16, 'left'), (7.62, -8.38, 'left')))
    b.pwr('5V', b.tip('U7', 5)); b.pwr('GND', b.tip('U7', 1), 'up'); b.pwr('GND', b.tip('U7', 3))
    a = b.tip('U7', 2)
    b.W(a, b.P(-27.94, 0)); b.glabel('LED_GPIO', b.P(-27.94, 0), 'left')
    b.place('JP5', 0, 22.86, mir='y', fields=((0, -2.54, 'center'), (-6.35, 3.81, 'right')))
    b.W(b.P(-20.32, 0), b.P(-20.32, 22.86), b.tip('JP5', 3))
    b.W(b.tip('U7', 4), b.P(17.78, 0), b.P(17.78, 22.86), b.tip('JP5', 1))
    b.label('LED_BUF', b.P(7.62, 22.86), 'right')
    e = b.W(b.tip('JP5', 2), b.P(0, 31.75))
    b.label('LED_SEL', b.P(0, 30.48), 'right')
    b.place_pin('R16', 1, e)
    b.place_pin('J5', 2, b.P(58.42, 39.37), fields=((0, -6.35, 'center'), (2.54, 0, 'left')))
    b.W(b.tip('R16', 2), b.P(0, 39.37), b.tip('J5', 2))
    b.label('LED_DATA', b.P(12.7, 39.37), 'right')
    e = b.W(b.tip('J5', 3), b.P(55.88, 41.91)); b.pwr('GND', b.go(e, dy=1))
    b.place_pin('F1', 1, b.P(22.86, 10.16), rot=90, fields='above')
    e = b.W(b.tip('F1', 1), b.P(20.32, 10.16)); b.pwr('5V', b.go(e, dy=-1))
    b.W(b.tip('F1', 2), b.P(55.88, 10.16), b.P(55.88, 36.83), b.tip('J5', 1))
    shunt('C21', b.P(38.1, 10.16), 'GND')
    shunt('C22', b.P(48.26, 10.16), 'GND')
    b.pwr('5V_LED', b.P(35.56, 10.16))
    decap('C20', 30.48, -15.24)
    b.text('JP5 1-2 (default): data through the 74AHCT1G125 at 5 V logic (WS2812 VIH = 0.7 VDD)', b.P(-27.94, 46.99), h=1.0)
    b.text('JP5 2-3: GPIO12 drives the LED data line directly at 3.3 V', b.P(-27.94, 49.53), h=1.0)


# ===================================================================== Motor enable / E-stop
def motor_block():
    block('mot', 'Motor enable (OptoMOS) and E-stop sense')
    b.place('U8', 0, 0, fields=((0, -6.35, 'center'), (0, 6.35, 'center')))
    b.place_pin('R17', 2, b.P(-22.86, -2.54), rot=90, fields='above')
    b.W(b.tip('U8', 1), b.tip('R17', 2))
    b.label('RELAY_LEDA', b.P(-21.59, -2.54), 'right')
    e = b.stub('R17', 1); shunt('R26', e, 'GND', fields='left')
    b.glabel('RELAY_GPIO', b.go(e, dx=-1), 'left')
    e = b.W(b.tip('U8', 2), b.P(-10.16, 2.54)); b.pwr('GND', b.go(e, dy=1))
    b.place_pin('J7', 1, b.P(27.94, -2.54), fields=((0, -3.81, 'center'), (2.54, 1.27, 'left')))
    b.W(b.tip('U8', 4), b.tip('J7', 1))
    b.W(b.tip('U8', 3), b.P(25.4, 2.54), b.P(25.4, 0), b.tip('J7', 2))
    b.label('RELAY_OUT_A', b.P(8.89, -2.54), 'right')
    b.label('RELAY_OUT_B', b.P(8.89, 2.54), 'right')
    b.text('J7 goes in series with the E-stop contact, across the anti-spark switch button input', b.P(-33.02, 12.7), h=1.0)
    # E-stop
    b.place_pin('J6', 1, b.P(33.02, 30.48), fields=((0, -3.81, 'center'), (2.54, 1.27, 'left')))
    e = b.W(b.tip('J6', 2), b.P(30.48, 33.02)); b.pwr('GND', b.go(e, dy=1))
    b.W(b.tip('J6', 1), b.P(5.08, 30.48))
    b.label('ESTOP_IN', b.P(19.05, 30.48), 'right')
    shunt('C23', b.P(15.24, 30.48), 'GND')
    b.place_pin('R18', 1, b.P(10.16, 30.48), rot=180, fields='left'); b.pwr('3V3', b.tip('R18', 2))
    b.place_pin('R19', 1, b.P(5.08, 30.48), rot=270, fields='below')
    b.glabel('ESTOP_GPIO', b.stub('R19', 2), 'left')


# ===================================================================== RS485
def rs485_block():
    block('rs', 'Isolated RS485 to the BMS (ADM2587E, half duplex)')
    b.place('U9', 0, 0, fields=((-7.62, -19.05, 'left'), (-7.62, 17.78, 'left')))
    v8 = b.stub('U9', 8); v2 = b.stub('U9', 2)
    b.W(v2, v8, b.P(-17.78, -27.94), b.P(-50.8, -27.94))
    b.place_pin('U12', 2, b.P(-50.8, -27.94), fields=((0, -5.08, 'center'), (0, -3.3, 'center')))
    b.pwr('GND', b.tip('U12', 1))
    b.pwr('3V3_ISO_SUP', b.P(-22.86, -27.94))
    shunt('C25', b.P(-40.64, -27.94), 'GND', fields='right')
    shunt('C26', b.P(-30.48, -27.94), 'GND', fields='right')
    e = b.W(b.tip('U12', 3), b.P(-78.74, -27.94))
    b.pwr('5V', b.P(-71.12, -27.94))
    shunt('C24', e, 'GND', fields='left')
    j = b.W(b.tip('U9', 4), b.P(-45.72, -7.62))
    b.place_pin('R21', 1, j, rot=180, fields='left'); b.pwr('3V3', b.tip('R21', 2))
    b.glabel('UART_RX', b.go(j, dx=-1), 'left')
    re = b.stub('U9', 5); de = b.stub('U9', 6)
    b.W(re, de)
    j = b.W(de, b.P(-45.72, -2.54))
    shunt('R20', j, 'GND', fields='right')
    b.glabel('RS485_DE', b.go(j, dx=-1), 'left')
    b.glabel('UART_TX', b.stub('U9', 7), 'left')
    for i, r in enumerate(('C33', 'C31', 'C32')):
        decap(r, -58.42 + 15.24 * i, 15.24)
    b.text('C26, C33: U9 pin 2.   C31, C32: U9 pin 8', b.P(-66.04, 31.75), h=1.0)
    b.W(b.tip('U9', 1), b.tip('U9', 3), b.tip('U9', 9), b.tip('U9', 10))
    b.pwr('GND', b.go(b.tip('U9', 10), dy=1))
    # isolated side
    vo = b.stub('U9', 12); vi = b.stub('U9', 19)
    b.W(vi, vo, b.P(17.78, -27.94), b.P(63.5, -27.94))
    shunt('C34', b.P(50.8, -27.94), 'GND_ISO', fields='right')
    shunt('C35', b.P(63.5, -27.94), 'GND_ISO', fields='right')
    b.pwr('VISO', b.P(20.32, -27.94))
    shunt('C27', b.P(25.4, -27.94), 'GND_ISO', fields='right')
    shunt('C28', b.P(38.1, -27.94), 'GND_ISO', fields='right')
    b.W(b.tip('U9', 11), b.tip('U9', 14), b.tip('U9', 16), b.tip('U9', 20))
    b.pwr('GND_ISO', b.go(b.tip('U9', 20), dy=1))
    b.label('RS485_A', b.stub('U9', 13), 'right')
    b.label('RS485_B', b.stub('U9', 15), 'right')
    b.place_pin('J10', 1, b.P(68.58, -7.62), fields=((0, -5.08, 'center'), (2.54, 0, 'left')))
    b.W(b.tip('U9', 18), b.tip('J10', 1))
    b.label('RS485_A', b.P(30.48, -7.62), 'right')
    b.W(b.tip('U9', 17), b.P(40.64, -5.08), b.P(40.64, 15.24), b.P(63.5, 15.24), b.P(63.5, -5.08), b.tip('J10', 2))
    b.label('RS485_B', b.P(43.18, 15.24), 'right')
    e = b.W(b.tip('J10', 3), b.P(66.04, -2.54)); b.pwr('GND_ISO', b.go(e, dy=1))
    b.place_pin('R22', 1, b.P(48.26, -7.62), fields='left')
    e = b.W(b.tip('R22', 2), b.P(48.26, 5.08))
    b.label('RS485_TJ', b.P(48.26, 2.54), 'right')
    b.place_pin('JP6', 1, e, rot=270, fields='right')
    b.W(b.tip('JP6', 2), b.P(48.26, 15.24))
    for ya, yb in ((-33.02, -20.32), (17.78, 25.4)):
        c = Connection(type='polyline', points=[Position(*b.P(0, ya)), Position(*b.P(0, yb))], uuid=str(uuid.uuid4()))
        c.stroke = Stroke(width=0.3, type='dash')
        b.sch.graphicalItems.append(c)
    b.text('isolation barrier', b.P(1.27, 24.13), h=1.0)
    b.text('Y-A and Z-B tied for half duplex. RS485_TERM: bridge to terminate the BMS link', b.P(-22.86, 29.21), h=1.0)


CAN0 = ['U3', 'U4', 'Y1', 'D3', 'JP1', 'JP2', 'R2', 'R3', 'C6', 'C7', 'C8', 'C9', 'C11', 'C10', 'R5', 'R6']
CAN1 = ['U5', 'U6', 'Y2', 'D4', 'JP3', 'JP4', 'R7', 'R8', 'C12', 'C13', 'C14', 'C15', 'C17', 'C16', 'R10', 'R11']


def frames():
    out = {}
    for i, bl in enumerate(blocks):
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        ws = b.wires[bl['w0']:(nxt['w0'] if nxt else len(b.wires))]
        bbs = b.bboxes[bl['bb0']:(nxt['bb0'] if nxt else len(b.bboxes))]
        xs = [w[0] for w in ws] + [w[2] for w in ws] + [q[0] for q in bbs] + [q[2] for q in bbs]
        ys = [w[1] for w in ws] + [w[3] for w in ws] + [q[1] for q in bbs] + [q[3] for q in bbs]
        for g in b.sch.globalLabels[bl['g0']:(nxt['g0'] if nxt else len(b.sch.globalLabels))]:
            L = len(g.text) * 1.1 + 4
            a = g.position.angle
            xs.append(g.position.X + (L if a == 0 else -L if a == 180 else 0)); ys.append(g.position.Y)
        out[bl['key']] = (min(xs) - 5, min(ys) - 11, max(xs) + 5, max(ys) + 5)
    return out


def custom_symbols(bb):
    bb.custom['U1'] = box_symbol('Pololu_D42V55F5', [
        (5, 'VIN', 'L'), (6, 'VIN', 'L'), (2, 'EN', 'L'), (3, 'VRP', 'L'), (4, 'VRP', 'L'),
        (11, 'VOUT', 'R'), (12, 'VOUT', 'R'), (1, 'PG', 'R'), (7, 'GND', 'R'), (8, 'GND', 'R'), (9, 'GND', 'R'), (10, 'GND', 'R')])


def build():
    global b, blocks
    blocks = []
    b = Builder(parts, paper=PAPER)
    custom_symbols(b)
    header_block()
    power_block()
    rs485_block()
    can_block(0, CAN0, extra_decap='C18')
    can_block(1, CAN1)
    imu_block()
    led_block()
    motor_block()
    return frames()


# ---------------------------------------------------------------- pass 1: measure
rel = build()
# ---------------------------------------------------------------- pack rows
ROWS = [['hdr', 'pwr', 'rs'], ['can0', 'imu', 'led'], ['can1', 'mot']]
GAP = 7.62
cy = 17.78
for row in ROWS:
    cx = 17.78
    h = 0
    for k in row:
        x0, y0, x1, y1 = rel[k]
        ORIG[k] = (round((cx - x0) / 2.54) * 2.54, round((cy - y0) / 2.54) * 2.54)
        cx += (x1 - x0) + GAP
        h = max(h, y1 - y0)
    print('row', row, 'right edge', round(cx, 1))
    cy += h + GAP
print('bottom', round(cy, 1), 'paper', PAPER_WH)
# ---------------------------------------------------------------- pass 2: draw
fr = build()
missing = b.unplaced()
if missing:
    print('UNPLACED', missing)
wires = b.finalize()
for bl in blocks:
    x0, y0, x1, y1 = fr[bl['key']]
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    c = Connection(type='polyline', points=[Position(snap(px), snap(py)) for px, py in pts], uuid=str(uuid.uuid4()))
    c.stroke = Stroke(width=0.15, type='dash')
    b.sch.graphicalItems.append(c)
    b.text(bl['title'], (x0 + 2.54, y0 + 3.81), h=2.0, bold=True)

tb = TitleBlock(title='Spider HAT (Raspberry Pi 5, 16 mm stack)',
                date='2026-12-04', revision='0.2', company='Spider robot')
tb.comments = {1: 'Generated from design.py by gen_sch.py; netlist checked against the routed PCB',
               2: '12S power, 2x CAN FD, isolated RS485, IMU, eye LEDs, motor enable, E-stop'}
b.sch.titleBlock = tb
b.sch.to_file(OUT)
print('wrote', OUT, len(b.sch.schematicSymbols), 'symbols', len(wires), 'wires')
