#!/usr/bin/env python3
"""Structural checks on the released splits and benchmark cards."""
import json, os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
fail = 0

def check(cond, msg):
    global fail
    print(('[ok]   ' if cond else '[FAIL] ') + msg)
    fail = fail or (not cond)

def labels(p):
    d = json.load(open(p))
    from collections import Counter
    return len(d), Counter(d.values())

n5, c5 = labels(os.path.join(ROOT, 'data/splits/split_v5.json'))
n6, c6 = labels(os.path.join(ROOT, 'data/splits/split_v6.json'))
check(n5 == 6000, f'split_v5 cases = {n5}')
check(n6 == 6000, f'split_v6 cases = {n6}')
check(c6.get('excluded') == 251, f'v6 excluded = {c6.get("excluded")}')
check(c6.get('test') == 862, f'v6 test cases = {c6.get("test")}')
check(c5.get('test') == 862, f'v5 test cases = {c5.get("test")}')

for name, want in (('placebo_p1.json', 251), ('placebo_p1rank.json', 207)):
    p = os.path.join(ROOT, 'data/splits', name)
    if os.path.exists(p):
        d = json.load(open(p))
        from collections import Counter
        c = Counter(d.values())
        got = max(v for k, v in c.items() if k.startswith('excluded'))
        check(got == want, f'{name} excluded = {got} (want {want})')

for card in ('BENCHMARK_CARD_v5.json', 'BENCHMARK_CARD_v6.json'):
    p = os.path.join(ROOT, 'data/cards', card)
    if os.path.exists(p):
        try:
            json.load(open(p)); print(f'[ok]   {card} parses')
        except Exception as e:
            print(f'[FAIL] {card}: {e}'); fail = 1

sys.exit(fail)
