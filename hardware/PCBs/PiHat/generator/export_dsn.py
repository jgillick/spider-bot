import pcbnew, sys
b = pcbnew.LoadBoard(sys.argv[1])
ns = b.GetDesignSettings().m_NetSettings
print('netclasses loaded:', [str(k) for k in b.GetDesignSettings().m_NetSettings.m_NetClasses.keys()] if hasattr(ns,'m_NetClasses') else '?')
for n in ('VIN48', '5V', 'CAN0_H'):
    ni = b.FindNet(n); print(n, ni.GetNetClassName() if ni else None)
for z in list(b.Zones()):   # pour-only keep-outs must not block the router (in-memory only)
    if z.GetIsRuleArea() and z.GetZoneName() == 'hole keepout':
        b.Remove(z)
ok = pcbnew.ExportSpecctraDSN(b, sys.argv[2]); print('dsn', ok)
