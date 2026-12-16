#!/bin/sh
# usage: ./build.sh [path/to/SpiderBody.step]
# KiCad 7's Python is /usr/bin/python3 here; make_mech.py needs a Python with cadquery-ocp.
set -e
cd "$(dirname "$0")"
/usr/bin/python3 build_pcb.py
/usr/bin/python3 fill_drc.py
/usr/bin/python3 gen_sch.py
/usr/bin/python3 verify_sch.py
/usr/bin/python3 make_fab.py
python3 -I make_mech.py "$@" > /tmp/make_mech.log 2>&1 || { cat /tmp/make_mech.log; echo "make_mech.py failed"; exit 1; }
tail -1 /tmp/make_mech.log
/usr/bin/python3 make_wiring.py
