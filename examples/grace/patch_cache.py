#!/usr/bin/env python3
"""
patch_cache.py — serve_grace.py genera con la cache (grace_cache.CachedLM + kernel flashgdn):
il prompt si calcola una volta, poi ogni token nuovo è un solo passo invece di ricalcolare tutta la chat.

  python3 patch_cache.py serve_grace.py      (copia in .bak8; rilanciabile)
  --no-cache per tornare al vecchio modo (utile per confrontare)

Servono, nella stessa cartella di serve_grace.py: grace_cache.py e la cartella flashgdn/ (dal pacchetto flashgdn_pkg).
"""
import shutil
import sys

path = sys.argv[1]
s = open(path).read()
if "CachedLM" in s:
    sys.exit(f"= {path}: già fatto")
shutil.copy(path, path + ".bak8")

E = [
    ('ap.add_argument("--no-repeat-ngram",',
     'ap.add_argument("--no-cache", dest="cache", action="store_false", help="ricalcola tutto il contesto a ogni token")\n'
     'ap.add_argument("--no-repeat-ngram",'),
    ('import btx  # MoE e RoPE θ dal checkpoint',
     'import btx  # MoE e RoPE θ dal checkpoint\nfrom grace_cache import CachedLM, _flashgdn as _FGDN_KERNEL'),
    ('        x = torch.tensor([ids], device=dev)\n',
     '        x = torch.tensor([ids], device=dev)\n'
     '        cache = CachedLM(model) if A.cache else None\n'),
    ('                lg = model(x[:, -model.cos.shape[2]:])[0, -1].float()\n',
     '                if cache is None:\n'
     '                    lg = model(x[:, -model.cos.shape[2]:])[0, -1].float()\n'
     '                elif cache.pos == 0:\n'
     '                    lg = cache.prefill(x)[0].float()                    # tutto il prompt in una volta\n'
     '                elif cache.full():\n'
     '                    lg = cache.prefill(x[:, -(cache.maxlen // 2):])[0].float()   # finite le posizioni: riparte da metà\n'
     '                else:\n'
     '                    lg = cache.step(x[0, -1])[0].float()                # solo il token nuovo\n'),
]
for old, new in E:
    if s.count(old) != 1:
        sys.exit(f"✗ trovato {s.count(old)} volte invece di 1:\n{old}\n(il file non è stato modificato)")
    s = s.replace(old, new)

# all'avvio: dice se la cache usa il kernel CUDA o il ripiego in PyTorch
anchor = "def banned_next(out, n):"
assert s.count(anchor) == 1, "non trovo banned_next"
s = s.replace(anchor, 'print(f"✓ cache di generazione {\'ATTIVA\' if A.cache else \'spenta\'} | kernel flashgdn: '
                      '{\'sì\' if _FGDN_KERNEL else \'NO (ripiego PyTorch, lento)\'}", flush=True)\n\n\n' + anchor)
open(path, "w").write(s)
print(f"✓ {path}")
