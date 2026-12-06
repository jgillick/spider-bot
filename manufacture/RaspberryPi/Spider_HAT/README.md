# Spider HAT v0.2: first spin, revised after two design reviews (not yet built or tested)

This is a 65 × 56.5 mm, 4-layer Raspberry Pi HAT for the **Raspberry Pi 5**. It sits on a 16 mm stack: a 13.5 mm 2×20 socket on the Pi's header, with 16 mm standoffs. It replaces the Waveshare 2-CH CAN FD HAT and the planned interface board.

What it carries:

- **12S to 5 V supply.**
  - The battery enters on J1 and passes a SMBJ51A TVS, two 1 µF 100 V ceramics, and a 33 µF 100 V electrolytic (C30). The electrolytic's ESR damps the ringing when a live battery lead is plugged in.
  - It then feeds a Pololu D42V55F5 regulator module (5 V, 6 A typical at 42 V in, 60 V maximum input).
  - Next is an LM74700 ideal diode with an AO4406A MOSFET, which blocks back-feed into the buck when the Pi is also powered over USB-C.
  - An SMAJ6.0A clamp (D5) on the 5 V rail opens the upstream 2 A battery fuse if the buck ever fails short.
- **Two CAN buses.** Each has an MCP2518FD controller (40 MHz, 10 pF crystal with 12 pF load caps) and an MCP2562FD transceiver, an ESD clamp, and a split 120 Ω termination on a solder jumper. Each uses a JST-GH 4-pin connector with the Dronecode pinout.
- **IMU connector.** JST-GH 8-pin, wired to SPI1, with 33 Ω series resistors.
- **Eye LEDs.** JST-GH 3-pin output behind a 1.1 A polyfuse; the GH connector itself is rated 1 A. By default the data line goes through a 74AHCT1G125 at 5 V logic. JP5 can switch it to direct 3.3 V drive.
- **Motor enable.** A CPC1008N OptoMOS relay (rated 100 V, 150 mA) on a JST-PH 2-pin connector, with a 10 k pull-down so it stays off while the Pi boots. Wire it in series with E-stop contact 1, across the anti-spark switch's button input.
- **E-stop sense.** JST-GH 2-pin input with a 2.2 k pull-up (1.5 mA wetting current), 4.7 k series protection and an RC filter. It reads high when the E-stop is pressed or a wire breaks.
- **Isolated BMS link.**
  - An ADM2587E RS485 transceiver with built-in isolated power, on a JST-GH 3-pin connector (A, B, isolated ground).
  - Decoupling follows the datasheet: 10 nF + 100 nF at pin 2, 100 nF + 10 µF at pin 8, 10 µF + 100 nF at pin 12, and 100 nF + 10 nF at pin 19.
  - Its 3.3 V comes from a local AZ1117C regulator with a 22 µF output capacitor.
  - Driver direction is on GPIO 17, the Pi 5 UART0 RTS pin, so the kernel's RS485 mode switches it.
- **Qwiic port** on I2C1, and a **HAT ID EEPROM** (24LC32A, 1 k write-protect pull-up) on GPIO 0/1.

## Files

| Path | What it is |
| --- | --- |
| `kicad/` | KiCad 7 project: schematic, routed PCB, project file (net classes), and `.kicad_dru` (isolation rule) |
| `gerbers/`, `spider_hat_gerbers.zip` | Gerbers for 4 layers, mask, paste, silkscreen, edge cuts, and Excellon drill files (PTH and NPTH) |
| `BOM_JLCPCB.csv`, `CPL_JLCPCB.csv` | JLCPCB assembly files for the 84 SMD parts on the top side |
| `BOM_hand_assembly.csv` | Parts you solder yourself: the Pololu module, the 13.5 mm 40-pin socket, the XH and PH connectors, and the C30 electrolytic |
| `spider_hat_schematic.pdf` | Schematic (one A2 sheet, eight wired blocks) |
| `assembly_top.pdf` | Assembly drawing with every reference designator, including the ones too crowded for the silkscreen |
| `render_*.png` | Board renders, including a 3D view (`render_3d_angle.png`) |
| `generator/` | Python scripts that produce everything here from `design.py` (parts and nets) and `place.py` (placement) |

The pipeline in `generator/` runs in this order:
1. `build_pcb.py` places the parts and creates zones and rules.
2. `fanout.py` adds the ground vias and the hand routes for the isolated side, the 5 V pour and the LM74700.
3. Freerouting routes the rest.
4. `post_route.py` adds the pours and fills them.
5. `bridge.py` closes any link the autorouter left open.
6. `fix_v02.py` applies the second-review fixes to the accepted route (`good_v02.ses`).
7. `stitch.py` ties small inner-layer ground islands to the ground plane.
8. `silk.py` places the silkscreen labels.
9. `gen_sch.py` draws the schematic.
10. `verify_sch.py` checks the schematic against the routed PCB, pad for pad.
11. `make_fab.py` writes these files.

Freerouting is not deterministic. The shipped board is the accepted route in `good_v02.ses` with `fix_v02.py` applied. `place.py` and `fanout.py` already contain the same moves, so a fresh `run_all.sh` routes them from scratch and can come out differently; check its DRC.

## Pi header pin map

| Function | GPIO | Pin |
| --- | --- | --- |
| 5 V in (back-powers the Pi) | – | 2, 4 |
| 3.3 V from the Pi | – | 1, 17 |
| CAN SPI0 MOSI / MISO / SCLK | 10 / 9 / 11 | 19 / 21 / 23 |
| can0 CS / INT | 8 / 25 | 24 / 22 |
| can1 CS / INT | 7 / 24 | 26 / 18 |
| IMU SPI1 MOSI / MISO / SCLK / CS | 20 / 19 / 21 / 18 | 38 / 35 / 40 / 12 |
| IMU INT1 | 22 | 15 |
| Eye LED data | 12 | 32 |
| Motor-enable relay (high = on) | 26 | 37 |
| E-stop sense (high = stopped) | 6 | 31 |
| BMS RS485 TX / RX / direction (UART0 RTS) | 14 / 15 / 17 | 8 / 10 / 11 |
| Qwiic SDA / SCL | 2 / 3 | 3 / 5 |
| HAT EEPROM ID_SD / ID_SC | 0 / 1 | 27 / 28 |

GPIO 16 (pin 36) is left free: the overlay's `rs485` option also enables CTS, which goes there. Don't use `spi1-2cs` or `spi1-3cs` later: their extra chip selects default to GPIO 17 and 16.

## Connector pinouts (pin 1 first)

| Connector | Pins |
| --- | --- |
| J1, battery (XH-2), silkscreen "J1 BATT" | + (36–50.4 V), GND. Feed it from the Pi branch after the 2 A fuse. |
| J2/J3, CAN A/B (GH-4) | V+ (not connected), CANH, CANL, GND (only when the CANGND jumper is bridged) |
| J4, IMU (GH-8) | 3V3, GND, SCLK, GND, MOSI, MISO, CS, INT1 |
| J5, eye LEDs (GH-3) | 5 V (1.1 A polyfuse), DATA, GND |
| J6, E-stop sense (GH-2) | SENSE, GND. Connect the E-stop's second normally closed contact. |
| J7, motor enable (PH-2) | Relay output A, relay output B |
| J8, Qwiic (SH-4) | GND, 3V3, SDA, SCL |
| J10, BMS (GH-3) | A, B, isolated GND. Connect to the Daly's RS485 port. |

## Solder jumpers

| Jumper | Default | Purpose |
| --- | --- | --- |
| JP1 / JP3 | open | CAN A / B termination. **Bridge both**: the HAT is always one end of each chain. Left open, CANH still sees 60 Ω + 4.7 nF to ground, so this board must not sit mid-bus. |
| JP2 / JP4 | open | Connects GH pin 4 to ground. Leave open unless a drive needs the reference; the power return already shares ground. |
| JP5 | 1–2 (buffered) | LED data source. 1–2 goes through the 5 V level shifter; cut it and bridge 2–3 for direct 3.3 V. |
| JP6 | open | 120 Ω termination for the BMS RS485 link |
| JP7 | open | Bridge while writing the HAT EEPROM |

## Raspberry Pi 5 configuration

```
# /boot/firmware/config.txt
dtparam=spi=on
dtparam=i2c_arm=on                 # Qwiic port
dtoverlay=mcp251xfd,spi0-0,interrupt=25
dtoverlay=mcp251xfd,spi0-1,interrupt=24
dtoverlay=spi1-1cs                 # IMU, CS on GPIO18
dtoverlay=ws2812-pio,gpio=12,num_leds=<N>
dtoverlay=uart0-pi5,rs485          # GPIO14/15 -> BMS; RS485 mode from boot, RTS (GPIO17) high only while sending
gpio=26=op,dl                      # motor relay off at boot (R26 also holds it off)
gpio=6=ip                          # E-stop sense (R18 pulls it up)
```

- **RS485 direction:** with `rs485`, the kernel driver raises RTS (GPIO 17) only while sending, from boot. Use `/dev/ttyAMA0` as a normal serial port. Plain `ctsrts` is wrong here: RTS then idles high, which leaves the transmitter on and blocks the BMS's replies. R20 (10 k) holds the driver off only until the UART claims the pin. Check GPIO 17 with a scope at the first boot and after closing the port.
- **Power budget:** set `PSU_MAX_CURRENT=3000` in the bootloader configuration (`rpi-eeprom-config --edit`). The Pololu module gives about 6 A in total (Pololu's typical figure at 42 V in; less when hot or near 50 V), shared between the Pi, the LEDs (up to 1 A) and about 0.3 A of logic on this board. At 3000 the Pi limits its USB ports to 600 mA in total and disables USB boot. If a USB device needs more, add `usb_max_current_enable=1` only after checking that Pi + USB + 1 A LEDs + 0.3 A stays under about 5 A.
- **HAT EEPROM:** build the HAT+ image (version 2 header, vendor atom, overlay-name atom) with `eepmake` and write it with `eepflash.sh -t=24c32 -a=0x50` from raspberrypi/utils, with JP7 bridged. Putting the lines above into a `spider-hat` overlay named in the EEPROM lets the Pi load them by itself.

## Mechanical

- **Stack:** 16 mm board to board on the Pi 5. The 13.5 mm socket sits on the Pi header's 2.5 mm base, with 16 mm M2.5 standoffs. This clears the Pi 5 Active Cooler and lifts the right-edge connectors (CAN A, CAN B, BMS) and their cables above the Ethernet and USB jacks.
- **Socket pins:** the 9.8 mm socket pins pass through the HAT. Trim them flush after soldering.
- **Pin tails under the HAT:** the Pololu 2×6 header (with 48 V on VIN, EN and VRP), C30, J1 and J7 poke through the bottom, right above the Active Cooler. Clip them to 1 mm or less, put Kapton over that area, and measure the real gap to the cooler before first power.
- **Standoff H4:** isolated copper stays at least 4.0 mm from its centre, clear of a 5 mm hex standoff (2.9 mm to its corners). A DRC rule enforces this.
- **Height above the HAT:**
  - The Pololu module sits on a 2×6 header (2.5 mm spacer) and stands about 10 mm tall.
  - C30 stands about 13 mm tall.
  - Nothing sits above the HAT in the stack.

## Before ordering

1. **Pololu footprint: checked against Pololu's pinout photo.** From the VOUT end the columns are VOUT, GND, GND, VIN, VRP, then PG (inner row) / EN (outer row), with mounting holes at three corners. The footprint matches that with the module component side up: a rotation, not a mirror. When the module arrives, still lay it on a 1:1 print of `assembly_top.pdf` before soldering the header, to confirm the hole spacing.
2. **Order settings at JLCPCB:**
   - 4 layers, 1.6 mm, 1 oz outer **and 1 oz inner copper**: the 5 V buck output runs on an inner layer.
   - Tented vias.
   - Let JLCPCB add edge rails with fiducials for assembly; the board has none of its own.
   - Use "Remove order number" or allow it on the bottom.
3. **Fill in the remaining LCSC part numbers.** 12 of the 42 BOM lines have one: the CAN controllers and transceivers, crystals, LM74700, AO4406A, ADM2587E, AZ1117C, CPC1008N, PTC, and the CAN and IMU GH connectors. Let JLCPCB's BOM matcher pick the passives by value and footprint (10 V or better on 5 V, 25 V or better for C3), and check stock for each extended part. The MCP2562FD (C124016) had only about 570 in stock.
4. **Check part rotations in JLCPCB's placement preview.** SOT-23, SOT-223, SOIC and the JST connectors often need a 90° or 180° correction there. Don't pre-rotate the CPL.
5. **Anti-spark switch loop.** Confirm it stays within the relay's rating (100 V, 150 mA) once Flipsky gives the loop voltage and current. The relay nets have 0.6 mm clearance.

## Known design notes

- **DRC:** no unconnected items and no clearance or hole-clearance errors under the project rules (minimum track and clearance set to 0.127 mm so anything thinner is caught). What's left:
  - 12 courtyard overlaps, all intentional, with pads at least 0.3 mm apart: the decoupling capacitors sit tight against U9 and U12 as the datasheets ask, D5 sits under the edge of the raised Pololu module, and Q1/U2, C25/Y2, C27/C28.
  - 7 silkscreen warnings: lines clipped by solder mask (nothing prints on pads) and two small overlaps.
  - Library-path warnings.
- **Isolation:**
  - `spider_hat.kicad_dru` adds a 1.0 mm minimum clearance rule between isolated (ISO net class) and logic copper. The routed board's smallest gap is 1.15 mm on any layer.
  - No logic trace or via runs under the ADM2587E or through the isolated corner.
  - Copper pours are kept out from under the package body, and pulled back 4.5 mm around the H4 standoff.
  - The barrier is functional, not safety-rated; its working voltage is about 50 V.
- **High voltage:** VIN48 and the Pololu EN/VRP pads (which carry input voltage) are in the HV48 class with 0.6 mm clearance, per IPC-2221 for 51–100 V. The relay output nets also have 0.6 mm.
- **5 V path:**
  - The Pi's 5 V runs from Q1 to header pins 2/4 through pours on both outer layers (about 75 mm² each), stitched with five 0.8 mm vias. The pours neck down around the header pins; a current simulation gives 0.78 mΩ at 5 A (20 mW).
  - Q1's source pins sit in a small 5V_BUCK pour with five 0.8 mm vias to the inner 5V_BUCK pour.
  - The non-Pi 5 V loads share a 0.8 mm inner-layer track (this is why 1 oz inner copper matters). The LED feed after F1 is 0.4 mm, about 6 °C rise at 1 A.
- **Vias:** every via keeps at least 0.15 mm from every SMD pad, so solder won't wick into vias.
- **Input protection:** C30 and D1 hang off a 16–23 mm stub from J1 rather than sitting in line. C30's damping still works, since the battery cable's inductance is far larger than the track's. The SMBJ51A clamps at about 82 V at full surge current, above the Pololu's 60 V rating, so treat it as protection against modest spikes only.
- **U9 decoupling:** the 10 nF caps sit nearest pins 2 and 19. C28 (100 nF at pin 12) is about 7 mm out, a little beyond ADI's 10 mm total-lead guideline; acceptable for a first spin.
- **Hand routes:**
  - The isolated side of U9 (A/B ties, termination, VISO decoupling) and the LM74700 connections are routed by hand before autorouting.
  - Two CAN H links the autorouter left open were closed by `bridge.py` through inner layer 2, with clearance checked against every item.
  - D5 sits 1.24 mm from the Pi header pads, so the hand-soldered socket can't bridge to it.
- **Silkscreen:**
  - Connectors and jumpers carry their function: J1 BATT, J2 CAN A, JP1 TERM, J10 BMS, and so on.
  - Text is 0.8 mm or larger with 0.15 mm strokes, lines are 0.15 mm, and nothing prints on pads.
  - 23 crowded passive and IC designators are hidden on the board; `assembly_top.pdf` has them all.
- **Schematic net names:** local labels name some nets `/NAME`. *Update PCB from Schematic* will offer to rename them; that's harmless, and the net-class patterns match both spellings.
- **CAN ESD:** NUP2105L adds about 30 pF per line, which is marginal at 5 Mbit/s CAN FD. If the data phase is unreliable, a lower-capacitance SOT-23 part (ESD2CAN24, PESD2CANFD24) can replace it; check its pinout first.
- **MCP2518FD:** CLKO and INT0/INT1 are not connected. Turn the clock output off and set the GPIO pins as outputs in the driver setup.
- **First spin:** bring it up in stages:
  1. The 5 V supply first, with no Pi attached; check that D5 stays cold.
  2. Then the Pi.
  3. Then each CAN bus, the IMU and the BMS link.
- **Not supported:** the CM5 on a Waveshare CM5-NANO-A carrier. Its mounting holes don't line up with the HAT, and the carrier passes the HAT's 5 V back into a USB host while you flash it.
