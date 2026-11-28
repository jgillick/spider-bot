# USB access (Linux)

Without a udev rule, only root can open the controller over USB and odrivetool or
`setup_motor` fail with `LIBUSB_ERROR_ACCESS`. Add the rule once per computer:

```sh
echo 'SUBSYSTEM=="usb", ATTR{idVendor}=="1209", ATTR{idProduct}=="0d[0-9][0-9]", MODE="0666", ENV{ID_MM_DEVICE_IGNORE}="1"' | sudo tee /etc/udev/rules.d/91-odrive.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Then unplug and replug the USB cable.

# Setup

The quickest way is `uv run python -m spiderbot.motor.setup_motor --calibrate`, which
calibrates, sets the node ID, torque constant and limits, and saves.

Before using an actuator, you must calibrate it in odrivetool:

```sh
odrivetool

odrv0.axis0.requested_state = AXIS_STATE_MOTOR_CALIBRATION
dump_errors(odrv0)

odrv0.axis0.requested_state = AXIS_STATE_ENCODER_OFFSET_CALIBRATION
dump_errors(odrv0)

odrv0.axis0.motor.config.pre_calibrated = 1
odrv0.axis0.encoder.config.pre_calibrated = 1
odrv0.save_configuration()
```

# Reset

If you brick your actuator, you can clear the configuration:

```sh
odrivetool

odrv0.erase_configuration()
odrv0.reboot()
```

Now re-calibrate the motor (see Setup section)
