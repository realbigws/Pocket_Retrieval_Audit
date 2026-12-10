#!/usr/bin/env python3
"""Verify that the docs mirror of supplementary_data is byte-identical to the repo copy.

The repo copy is authoritative (SI counts refer to it). The docs mirror is what people
package from, so it must not drift. Skips (rc 0) when the mirror is absent.
"""
import hashlib, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, 'supplementary_data')
MIRROR = os.environ.get('SD_MIRROR', '/ssdcache/kimi-local/wangsheng-docs/supplementary_data')

def files(root):
    out = {}
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d != '__pycache__']
        for f in fn:
            p = os.path.join(dp, f)
            out[os.path.relpath(p, root)] = (os.path.getsize(p), hashlib.md5(open(p, 'rb').read()).hexdigest())
    return out

if not os.path.isdir(MIRROR):
    print(f'[skip] no docs mirror at {MIRROR}')
    sys.exit(0)
a, b = files(REPO), files(MIRROR)
only_a = sorted(set(a) - set(b)); only_b = sorted(set(b) - set(a))
diff = sorted(k for k in set(a) & set(b) if a[k] != b[k])
bad = 0
for k in only_a: print(f'[FAIL] missing in mirror: {k}'); bad += 1
for k in only_b: print(f'[FAIL] stale file in mirror: {k}'); bad += 1
for k in diff: print(f'[FAIL] differs: {k}'); bad += 1
if bad:
    print(f'[FAIL] mirror out of sync ({bad} issue(s)); run `make sync-sd`')
    sys.exit(1)
print(f'[ok]   SD mirror in sync ({len(a)} files)')
