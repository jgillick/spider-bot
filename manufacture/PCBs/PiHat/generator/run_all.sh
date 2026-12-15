#!/bin/bash
set -e
cd /home/claude/hat
python3 build_pcb.py | tail -1
python3 fanout.py out/spider_hat.kicad_pcb out/spider_hat.kicad_pcb
python3 export_dsn.py out/spider_hat.kicad_pcb out/spider_hat.dsn | tail -1
python3 - <<'PY'
s=open('out/spider_hat.dsn').read()
i=s.index('(layer In1.Cu'); j=s.index('(type signal)', i)
open('out/spider_hat.dsn','w').write(s[:j]+'(type power)'+s[j+13:])
PY
cd out && rm -f spider_hat.ses && timeout 1200 xvfb-run -a java -jar /home/claude/tools/fr19.jar -de spider_hat.dsn -do spider_hat.ses -mp 100 -mt 1 > fr19.log 2>&1 || true
grep -E "completed" fr19.log | tail -2
cd .. && python3 post_route.py 2>&1 | grep -E "unconnected|vias|gap"
python3 bridge.py out/spider_hat_routed.kicad_pcb out/drc.rpt   # close any link the autorouter left open
python3 stitch.py out/spider_hat_routed.kicad_pcb   # tie small In2 ground islands to the In1 plane
grep -E "^\[" out/drc.rpt | sed 's/\].*/]/' | sort | uniq -c | sort -rn
python3 silk.py out/spider_hat_routed.kicad_pcb out/spider_hat_routed.kicad_pcb | tail -3
