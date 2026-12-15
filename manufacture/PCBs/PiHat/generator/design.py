"""Spider HAT — single source of truth for parts, nets and placement.

Coordinates are board-local mm: origin = top-left corner of the 65 x 56.5 HAT,
x to the right, y down, viewed from the TOP (component side).
"""

BOARD_W, BOARD_H = 65.0, 56.5

# ---------------------------------------------------------------- Pi header
# Physical pin -> net. Pins not listed are left unconnected.
PI_PINS = {
    1: '3V3', 17: '3V3',
    2: '5V', 4: '5V',
    6: 'GND', 9: 'GND', 14: 'GND', 20: 'GND', 25: 'GND', 30: 'GND', 34: 'GND', 39: 'GND',
    3: 'I2C_SDA', 5: 'I2C_SCL',             # GPIO2/3  -> Qwiic
    8: 'UART_TX', 10: 'UART_RX',            # GPIO14/15 -> RS485 (BMS)
    11: 'RS485_DE',                         # GPIO17 (UART0 RTS: hardware RS485 direction)
    19: 'SPI0_MOSI', 21: 'SPI0_MISO', 23: 'SPI0_SCLK',   # GPIO10/9/11
    24: 'CAN0_CS', 26: 'CAN1_CS',           # GPIO8 (CE0) / GPIO7 (CE1)
    22: 'CAN0_INT', 18: 'CAN1_INT',         # GPIO25 / GPIO24
    35: 'SPI1_MISO', 38: 'SPI1_MOSI', 40: 'SPI1_SCLK',   # GPIO19/20/21
    12: 'IMU_CS_G',                         # GPIO18 (SPI1 CE0)
    15: 'IMU_INT',                          # GPIO22
    32: 'LED_GPIO',                         # GPIO12
    37: 'RELAY_GPIO',                       # GPIO26
    31: 'ESTOP_GPIO',                       # GPIO6
    27: 'ID_SD', 28: 'ID_SC',               # GPIO0/1 HAT EEPROM
}

R0603 = 'Resistor_SMD:R_0603_1608Metric'
C0603 = 'Capacitor_SMD:C_0603_1608Metric'
C1206 = 'Capacitor_SMD:C_1206_3216Metric'
GH = lambda n: f'Connector_JST:JST_GH_SM0{n}B-GHS-TB_1x0{n}-1MP_P1.25mm_Horizontal'

# Part tuple fields:
#  ref, symbol ('lib:name' or 'custom'), value, footprint, {pad: net}, (x, y, rot, side), mpn, note
P = []
def part(ref, sym, value, fp, pins, place, mpn='', note='', dnp=False):
    P.append(dict(ref=ref, sym=sym, value=value, fp=fp, pins=pins, place=place,
                  mpn=mpn, note=note, dnp=dnp))

def R(ref, val, a, b, place, mpn=''):
    part(ref, 'Device:R', val, R0603, {1: a, 2: b}, place, mpn or f'0603 {val} 1%')
def C(ref, val, a, b, place, fp=C0603, mpn=''):
    part(ref, 'Device:C', val, fp, {1: a, 2: b}, place, mpn or val)

# ------------------------------------------------------------ connectors
part('J9', 'Connector_Generic:Conn_02x20_Odd_Even', 'Pi 40-pin socket 13.5 mm',
     'Connector_PinSocket_2.54mm:PinSocket_2x20_P2.54mm_Vertical',
     {n: PI_PINS.get(n, '') for n in range(1, 41)}, ('HEADER',), 'SparkFun PRT-16764 (2x20 female, 13.5 mm body) for a 16 mm stack', 'trim pins flush after soldering')

part('J1', 'Connector_Generic:Conn_01x02', 'BATT 12S (36-50.4 V)',
     'Connector_JST:JST_XH_B2B-XH-A_1x02_P2.50mm_Vertical',
     {1: 'VIN48', 2: 'GND'}, (2.6, 22.2, 90, 'F'), 'JST B2B-XH-A', 'pin 1 = +')
part('J2', 'Connector_Generic:Conn_01x04', 'CAN A (can0)', GH(4),
     {1: '', 2: 'CAN0_H', 3: 'CAN0_L', 4: 'CAN0_GND', 'MP': ''}, (61.6, 12.6, 'R', 'F'), 'JST SM04B-GHS-TB (LCSC C189895)', 'Dronecode: 1 V+ (NC), 2 CANH, 3 CANL, 4 GND')
part('J3', 'Connector_Generic:Conn_01x04', 'CAN B (can1)', GH(4),
     {1: '', 2: 'CAN1_H', 3: 'CAN1_L', 4: 'CAN1_GND', 'MP': ''}, (61.6, 25.4, 'R', 'F'), 'JST SM04B-GHS-TB (LCSC C189895)')
part('J4', 'Connector_Generic:Conn_01x08', 'IMU (SPI1)', GH(8),
     {1: '3V3', 2: 'GND', 3: 'IMU_SCLK', 4: 'GND', 5: 'IMU_MOSI', 6: 'IMU_MISO', 7: 'IMU_CS', 8: 'IMU_INT', 'MP': ''},
     (15.0, 53.3, 'D', 'F'), 'JST SM08B-GHS-TB (LCSC C265111)')
part('J5', 'Connector_Generic:Conn_01x03', 'Eye LEDs', GH(3),
     {1: '5V_LED', 2: 'LED_DATA', 3: 'GND', 'MP': ''}, (34.5, 53.3, 'D', 'F'), 'JST SM03B-GHS-TB')
part('J6', 'Connector_Generic:Conn_01x02', 'E-stop sense', GH(2),
     {1: 'ESTOP_IN', 2: 'GND', 'MP': ''}, (51.5, 53.3, 'D', 'F'), 'JST SM02B-GHS-TB', 'to E-stop NC contact 2')
part('J7', 'Connector_Generic:Conn_01x02', 'Motor enable loop', 'Connector_JST:JST_PH_B2B-PH-K_1x02_P2.00mm_Vertical',
     {1: 'RELAY_OUT_A', 2: 'RELAY_OUT_B'}, (42.0, 52.8, 0, 'F'), 'JST B2B-PH-K-S', 'in series with E-stop contact 1, across anti-spark button input')
part('J8', 'Connector_Generic:Conn_01x04', 'Qwiic I2C', 'Connector_JST:JST_SH_SM04B-SRSS-TB_1x04-1MP_P1.00mm_Horizontal',
     {1: 'GND', 2: '3V3', 3: 'I2C_SDA', 4: 'I2C_SCL', 'MP': ''}, (25.5, 53.7, 'D', 'F'), 'JST SM04B-SRSS-TB')
part('J10', 'Connector_Generic:Conn_01x03', 'BMS RS485 (isolated)', GH(3),
     {1: 'RS485_A', 2: 'RS485_B', 3: 'GND_ISO', 'MP': 'GND_ISO'}, (61.6, 41.0, 'R', 'F'), 'JST SM03B-GHS-TB', 'isolated from robot ground')

# ------------------------------------------------------------ 12S -> 5 V
part('D1', 'Device:D_Zener', 'SMBJ51A', 'Diode_SMD:D_SMB', {1: 'VIN48', 2: 'GND'}, (3.6, 31.0, 90, 'F'), 'Littelfuse SMBJ51A', 'unidirectional; pad 1 = cathode')
C('C1', '1uF 100V', 'VIN48', 'GND', (7.6, 21.2, 90, 'F'), 'Capacitor_SMD:C_0805_2012Metric', 'X7S 1uF 100V 0805')
C('C2', '1uF 100V', 'VIN48', 'GND', (7.6, 25.4, 90, 'F'), 'Capacitor_SMD:C_0805_2012Metric', 'X7S 1uF 100V 0805')
part('C30', 'Device:C_Polarized', '33uF 100V', 'Capacitor_THT:CP_Radial_D8.0mm_P3.50mm', {1: 'VIN48', 2: 'GND'}, (9.6, 40.5, 0, 'F'),
     '33uF 100V aluminium electrolytic, 8 mm dia, 3.5 mm pitch (e.g. Panasonic EEU-FC2A330 or similar)', 'input damping: ESR tames hot-plug ringing; hand-solder')
part('U1', 'custom', 'Pololu D42V55F5', 'POLOLU_D42V55',
     {1: 'U1_PG', 2: 'U1_EN', 3: 'U1_VRP', 4: 'U1_VRP', 5: 'VIN48', 6: 'VIN48', 7: 'GND', 8: 'GND', 9: 'GND', 10: 'GND', 11: '5V_BUCK', 12: '5V_BUCK'},
     (9.6, 8.6, 'POLOLU', 'F'), 'Pololu #5571 D42V55F5', 'mount on 2x6 male header, component side up')
part('U2', 'Power_Management:LM74700', 'LM74700-Q1', 'Package_TO_SOT_SMD:SOT-23-6',
     {1: 'LM_VCAP', 2: 'GND', 3: '5V_BUCK', 4: '5V', 5: 'LM_GATE', 6: '5V_BUCK'}, (3.6, 16.6, 0, 'F'), 'TI LM74700QDBVRQ1 (LCSC C2941042)', 'ideal diode: blocks USB-C back-feed into the buck')
C('C3', '100nF', 'LM_VCAP', '5V_BUCK', (6.6, 17.6, 90, 'F'))
part('Q1', 'Transistor_FET:IRF8721PBF-1', 'AO4406A', 'Package_SO:SOIC-8_3.9x4.9mm_P1.27mm',
     {1: '5V_BUCK', 2: '5V_BUCK', 3: '5V_BUCK', 4: 'LM_GATE', 5: '5V', 6: '5V', 7: '5V', 8: '5V'}, (4.0, 11.4, 90, 'F'), 'AOS AO4406A (LCSC C3279852)', '30 V, 11 mohm N-MOSFET')
C('C4', '22uF', '5V_BUCK', 'GND', (8.2, 13.4, 90, 'F'), C1206, '22uF 10V X5R 1206')
C('C5', '22uF', '5V', 'GND', (7.2, 7.6, 0, 'F'), C1206, '22uF 10V X5R 1206')
part('D5', 'Device:D_Zener', 'SMAJ6.0A', 'Diode_SMD:D_SMA', {1: '5V', 2: 'GND'}, (13.4, 7.0, 0, 'F'), 'Littelfuse SMAJ6.0A',
     '5 V rail clamp: if the buck fails short, conducts and opens the 2 A battery fuse')
part('D2', 'Device:LED', 'green', 'LED_SMD:LED_0603_1608Metric', {1: 'GND', 2: 'PWR_LED'}, (38.2, 36.0, 0, 'F'), 'green 0603 LED', '5 V present')
R('R1', '1k', '5V', 'PWR_LED', (38.2, 37.6, 0, 'F'))

# ------------------------------------------------------------ CAN channel helper
def can_channel(n, ox, oy, refs):
    u_ctl, u_xcv, y, d, jp_t, jp_g, rt1, rt2, ct, cy1, cy2, cv1, cx1, cx2, rint, rcs = refs
    s = f'CAN{n}'
    part(u_ctl, 'Interface_CAN_LIN:MCP2517FD-xSL', 'MCP2518FD-E/SL', 'Package_SO:SOIC-14_3.9x8.7mm_P1.27mm',
         {1: f'{s}_TXD', 2: f'{s}_RXD', 3: '', 4: f'{s}_INT', 5: f'{s}_OSC2', 6: f'{s}_OSC1', 7: 'GND', 8: '', 9: '',
          10: 'SPI0_SCLK', 11: 'SPI0_MOSI', 12: 'SPI0_MISO', 13: f'{s}_CS', 14: '3V3'},
         (ox + 0.0, oy + 0.0, 90, 'F'), 'Microchip MCP2518FDT-E/SL (LCSC C626758)', 'pin-compatible with MCP2517FD-xSL symbol')
    part(y, 'Device:Crystal_GND24', '40 MHz', 'Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm',
         {1: f'{s}_OSC1', 2: 'GND', 3: f'{s}_OSC2', 4: 'GND'}, (ox - 1.0, oy + 4.6, 0, 'F'), 'Suzhou Liming 3225-40-10-10-10/A, 40 MHz, CL 10 pF, 10 ppm (LCSC C2981710)')
    C(cy1, '12pF', f'{s}_OSC1', 'GND', (ox - 4.0, oy + 4.6, 90, 'F'), mpn='12pF C0G 0603')
    C(cy2, '12pF', f'{s}_OSC2', 'GND', (ox + 2.0, oy + 4.6, 90, 'F'), mpn='12pF C0G 0603')
    C(cv1, '100nF', '3V3', 'GND', (ox - 4.0, oy - 3.4, 0, 'F'))
    R(rint, '10k', f'{s}_INT', '3V3', (ox - 4.0, oy - 1.8, 0, 'F'))
    R(rcs, '10k', f'{s}_CS', '3V3', (ox - 4.0, oy - 0.2, 0, 'F'))
    part(u_xcv, 'Interface_CAN_LIN:MCP2562-E-SN', 'MCP2562FD-E/SN', 'Package_SO:SOIC-8_3.9x4.9mm_P1.27mm',
         {1: f'{s}_TXD', 2: 'GND', 3: '5V', 4: f'{s}_RXD', 5: '3V3', 6: f'{s}_L', 7: f'{s}_H', 8: 'GND'},
         (ox + 7.2, oy + 0.0, 90, 'F'), 'Microchip MCP2562FD-E/SN (LCSC C124016)', 'STBY tied low = always on')
    C(cx1, '100nF', '5V', 'GND', (ox + 7.2, oy - 4.0, 0, 'F'))
    C(cx2, '100nF', '3V3', 'GND', (ox + 7.2, oy + 4.0, 0, 'F'))
    part(d, 'Power_Protection:NUP2105L', 'NUP2105L', 'Package_TO_SOT_SMD:SOT-23',
         {1: f'{s}_H', 2: f'{s}_L', 3: 'GND'}, (ox + 12.0, oy + 3.2, 0, 'F'), 'onsemi NUP2105LT1G', 'CAN ESD')
    R(rt1, '60.4R', f'{s}_H', f'{s}_TMID', (ox + 12.0, oy - 3.6, 0, 'F'))
    R(rt2, '60.4R', f'{s}_TMID', f'{s}_TJ', (ox + 12.0, oy - 2.0, 0, 'F'))
    C(ct, '4.7nF', f'{s}_TMID', 'GND', (ox + 12.0, oy - 0.4, 0, 'F'))
    part(jp_t, 'Jumper:SolderJumper_2_Open', 'TERM', 'Jumper:SolderJumper-2_P1.3mm_Open_RoundedPad1.0x1.5mm',
         {1: f'{s}_TJ', 2: f'{s}_L'}, (ox + 15.0, oy - 2.4, 90, 'F'), '', 'bridge on the board at the end of the chain (120 ohm split)')
    part(jp_g, 'Jumper:SolderJumper_2_Open', 'CANGND', 'Jumper:SolderJumper-2_P1.3mm_Open_RoundedPad1.0x1.5mm',
         {1: f'{s}_GND', 2: 'GND'}, (ox + 15.0, oy + 2.6, 90, 'F'), '', 'open by default; bridge to tie GH pin 4 to ground')

can_channel(0, 41.2, 12.6, ['U3', 'U4', 'Y1', 'D3', 'JP1', 'JP2', 'R2', 'R3', 'C6', 'C7', 'C8', 'C9', 'C11', 'C10', 'R5', 'R6'])
can_channel(1, 41.2, 25.4, ['U5', 'U6', 'Y2', 'D4', 'JP3', 'JP4', 'R7', 'R8', 'C12', 'C13', 'C14', 'C15', 'C17', 'C16', 'R10', 'R11'])
C('C18', '10uF', '3V3', 'GND', (37.0, 19.0, 90, 'F'), 'Capacitor_SMD:C_0805_2012Metric', '10uF 10V X5R 0805')

# ------------------------------------------------------------ IMU
R('R12', '33R', 'SPI1_SCLK', 'IMU_SCLK', (11.0, 46.4, 90, 'F'))
R('R13', '33R', 'SPI1_MOSI', 'IMU_MOSI', (12.6, 46.4, 90, 'F'))
R('R14', '33R', 'IMU_MISO', 'SPI1_MISO', (14.2, 46.4, 90, 'F'))
R('R15', '33R', 'IMU_CS_G', 'IMU_CS', (15.8, 46.4, 90, 'F'))
C('C19', '1uF', '3V3', 'GND', (9.4, 46.4, 90, 'F'))

# ------------------------------------------------------------ Eye LEDs
part('U7', '74xGxx:74AHCT1G125', '74AHCT1G125', 'Package_TO_SOT_SMD:SOT-23-5',
     {1: 'GND', 2: 'LED_GPIO', 3: 'GND', 4: 'LED_BUF', 5: '5V'}, (33.0, 41.6, 0, 'F'), 'TI SN74AHCT1G125DBVR', '3.3 -> 5 V level shifter')
C('C20', '100nF', '5V', 'GND', (33.0, 38.8, 0, 'F'))
part('JP5', 'Jumper:SolderJumper_3_Bridged12', 'LED_SRC', 'Jumper:SolderJumper-3_P1.3mm_Bridged12_RoundedPad1.0x1.5mm_NumberLabels',
     {1: 'LED_BUF', 2: 'LED_SEL', 3: 'LED_GPIO'}, (36.6, 41.6, 90, 'F'), '', '1-2 (default) = via 5 V level shifter; 2-3 = 3.3 V direct')
R('R16', '330R', 'LED_SEL', 'LED_DATA', (36.6, 45.6, 90, 'F'))
part('F1', 'Device:Polyfuse', '1.1A hold', 'Fuse:Fuse_1812_4532Metric', {1: '5V', 2: '5V_LED'}, (29.0, 41.6, 90, 'F'), 'Bourns MF-MSMF110-2, 1812 PTC, 1.1 A hold, 6 V (LCSC C89647)', 'LED supply; matches the 1 A GH connector')
C('C21', '22uF', '5V_LED', 'GND', (31.4, 46.2, 90, 'F'), C1206, '22uF 10V X5R 1206')
C('C22', '22uF', '5V_LED', 'GND', (33.8, 46.2, 90, 'F'), C1206, '22uF 10V X5R 1206')

# ------------------------------------------------------------ Motor enable relay
part('U8', 'Relay_SolidState:CPC1017N', 'CPC1008N', 'Package_SO:SOP-4_3.8x4.1mm_P2.54mm',
     {1: 'RELAY_LEDA', 2: 'GND', 3: 'RELAY_OUT_B', 4: 'RELAY_OUT_A'}, (42.6, 46.2, 0, 'F'), 'Littelfuse CPC1008NTR (LCSC C150411)', '100 V, 150 mA OptoMOS; symbol shared with CPC1017N')
R('R17', '390R', 'RELAY_GPIO', 'RELAY_LEDA', (39.2, 46.2, 90, 'F'))
R('R26', '10k', 'RELAY_GPIO', 'GND', (40.8, 46.2, 90, 'F'))  # relay off while the Pi boots

# ------------------------------------------------------------ E-stop sense
R('R18', '2.2k', 'ESTOP_IN', '3V3', (49.6, 49.0, 90, 'F'))
R('R19', '4.7k', 'ESTOP_IN', 'ESTOP_GPIO', (51.2, 49.0, 90, 'F'))
C('C23', '100nF', 'ESTOP_IN', 'GND', (52.8, 49.0, 90, 'F'))

# ------------------------------------------------------------ Isolated RS485 (BMS)
part('U12', 'Regulator_Linear:AMS1117-3.3', 'AZ1117C-3.3', 'Package_TO_SOT_SMD:SOT-223-3_TabPin2',
     {1: 'GND', 2: '3V3_ISO_SUP', 3: '5V'}, (43.2, 39.4, 90, 'F'), 'Diodes AZ1117CH-3.3TRG1 (LCSC C92102)', 'ceramic-stable 1117; local 3.3 V for the RS485 isoPower')
C('C24', '10uF', '5V', 'GND', (40.4, 34.8, 0, 'F'), 'Capacitor_SMD:C_0805_2012Metric', '10uF 10V X5R 0805')
C('C25', '22uF', '3V3_ISO_SUP', 'GND', (47.0, 43.6, 90, 'F'), 'Capacitor_SMD:C_0805_2012Metric', '22uF 10V X5R 0805')
part('U9', 'Interface_UART:ADM2587E', 'ADM2587EBRWZ', 'Package_SO:SOIC-20W_7.5x12.8mm_P1.27mm',
     {1: 'GND', 2: '3V3_ISO_SUP', 3: 'GND', 4: 'UART_RX', 5: 'RS485_DE', 6: 'RS485_DE', 7: 'UART_TX', 8: '3V3_ISO_SUP',
      9: 'GND', 10: 'GND', 11: 'GND_ISO', 12: 'VISO', 13: 'RS485_A', 14: 'GND_ISO', 15: 'RS485_B', 16: 'GND_ISO',
      17: 'RS485_B', 18: 'RS485_A', 19: 'VISO', 20: 'GND_ISO'},
     (53.0, 39.4, 0, 'F'), 'Analog Devices ADM2587EBRWZ (LCSC C12081)', 'half duplex: Y-A and Z-B tied')
C('C26', '100nF', '3V3_ISO_SUP', 'GND', (47.0, 36.0, 90, 'F'))          # U9 pin 2
C('C31', '100nF', '3V3_ISO_SUP', 'GND', (47.0, 42.4, 90, 'F'))          # U9 pin 8
C('C32', '10uF', '3V3_ISO_SUP', 'GND', (47.0, 44.9, 90, 'F'), C0603, '10uF 10V X5R 0603')  # U9 pin 8
C('C33', '10nF', '3V3_ISO_SUP', 'GND', (47.0, 32.0, 90, 'F'))           # U9 pin 2
C('C34', '100nF', 'VISO', 'GND_ISO', (58.6, 33.4, 180, 'F'))            # U9 pin 19
C('C35', '10nF', 'VISO', 'GND_ISO', (61.8, 33.4, 180, 'F'))             # U9 pin 19
C('C27', '10uF', 'VISO', 'GND_ISO', (59.4, 34.2, 0, 'F'), 'Capacitor_SMD:C_0805_2012Metric', '10uF 10V X5R 0805')
C('C28', '100nF', 'VISO', 'GND_ISO', (59.4, 32.6, 0, 'F'))
R('R20', '10k', 'RS485_DE', 'GND', (47.0, 39.8, 90, 'F'))
R('R21', '10k', 'UART_RX', '3V3', (48.6, 46.6, 90, 'F'))
R('R22', '120R', 'RS485_A', 'RS485_TJ', (59.4, 46.0, 0, 'F'))
part('JP6', 'Jumper:SolderJumper_2_Open', 'RS485_TERM', 'Jumper:SolderJumper-2_P1.3mm_Open_RoundedPad1.0x1.5mm',
     {1: 'RS485_TJ', 2: 'RS485_B'}, (59.4, 47.8, 0, 'F'), '', 'bridge to terminate the BMS link')

# ------------------------------------------------------------ HAT ID EEPROM
part('U11', 'Memory_EEPROM:24LC32', '24LC32', 'Package_SO:SOIC-8_3.9x4.9mm_P1.27mm',
     {1: 'GND', 2: 'GND', 3: 'GND', 4: 'GND', 5: 'ID_SD', 6: 'ID_SC', 7: 'EE_WP', 8: '3V3'}, (22.0, 42.6, 0, 'F'), 'Microchip 24LC32AT-I/SN', 'HAT ID EEPROM')
C('C29', '100nF', '3V3', 'GND', (22.0, 46.2, 0, 'F'))
R('R23', '1k', 'EE_WP', '3V3', (25.6, 46.2, 0, 'F'))
part('JP7', 'Jumper:SolderJumper_2_Open', 'EE_WE', 'Jumper:SolderJumper-2_P1.3mm_Open_RoundedPad1.0x1.5mm',
     {1: 'EE_WP', 2: 'GND'}, (26.4, 42.6, 90, 'F'), '', 'bridge to write the EEPROM')
R('R24', '3.9k', 'ID_SD', '3V3', (17.6, 41.4, 0, 'F'))
R('R25', '3.9k', 'ID_SC', '3V3', (17.6, 43.0, 0, 'F'))

# ------------------------------------------------------------ mechanical
for i, (x, y) in enumerate([(3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5)], 1):
    part(f'H{i}', None, 'M2.5', 'MountingHole:MountingHole_2.7mm_M2.5', {}, (x, y, 0, 'F'))

# ------------------------------------------------------------ net classes
NETCLASSES = {
    'HV48':  dict(nets=['VIN48', 'U1_EN', 'U1_VRP'], width=0.6, clearance=0.6),
    'PWR5V': dict(nets=['5V_BUCK'], width=1.2, clearance=0.25),
    'PWR5VD': dict(nets=['5V'], width=0.8, clearance=0.2),
    'PWR':   dict(nets=['5V_LED', '3V3', '3V3_ISO_SUP'], width=0.4, clearance=0.2),
    'REL':   dict(nets=['RELAY_OUT_A', 'RELAY_OUT_B'], width=0.3, clearance=0.6),
    'ISO':   dict(nets=['VISO', 'GND_ISO', 'RS485_A', 'RS485_B', 'RS485_TJ'], width=0.3, clearance=0.2),
}
ISO_NETS = {'VISO', 'GND_ISO', 'RS485_A', 'RS485_B', 'RS485_TJ'}
