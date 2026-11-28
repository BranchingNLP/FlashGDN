#!/usr/bin/env python3
"""
patch_flashgdn.py — fa usare FlashGDN (forma a blocchi fusa, CUDA) a gdn_torch.py di Grace, con un interruttore:

  GDN_IMPL=flashgdn   → flashgdn.gdn_chunk (se la GPU c'è e flashgdn si importa)
  altrimenti      → chunk_gated_delta_rule_torch come prima (TPU, CPU, ecc.)

  python3 patch_flashgdn.py /mnt/storage/Grace-TPU/gdn_torch.py [altri gdn_torch.py ...]
"""
import sys

OLD = '''def chunk_gated_delta_rule_torch(q, k, v, g, beta, scale=None, chunk_size=64):
    with torch.autocast(device_type=q.device.type, enabled=False):          # tutto in float32, anche sotto bf16
'''
NEW = '''def chunk_gated_delta_rule_torch(q, k, v, g, beta, scale=None, chunk_size=64):
    if q.is_cuda and os.environ.get("GDN_IMPL", "torch") == "flashgdn":          # FlashGDN: kernel CUDA nostri
        from flashgdn import gdn_chunk
        with torch.autocast(device_type="cuda", enabled=False):
            f = lambda x: x.float()
            return gdn_chunk(f(q), f(k), f(v), f(beta), f(g), scale=scale)[0]   # float32, come la versione torch
    with torch.autocast(device_type=q.device.type, enabled=False):          # tutto in float32, anche sotto bf16
'''

for p in sys.argv[1:]:
    s = open(p).read()
    if 'GDN_IMPL' in s:
        print(f"{p}: già patchato"); continue
    if OLD not in s:
        print(f"{p}: ✗ non trovo chunk_gated_delta_rule_torch come me lo aspetto, mandami il file"); continue
    s = s.replace(OLD, NEW, 1)
    if "\nimport os" not in s:
        s = "import os\n" + s
    open(p, "w").write(s)
    print(f"{p}: ✓ patchato (GDN_IMPL=flashgdn per usare FlashGDN)")
