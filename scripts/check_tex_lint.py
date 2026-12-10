#!/usr/bin/env python3
"""Lint LaTeX sources for the escaping/structure errors that pdflatex reports.

Catches the classes that `make check-tex` (grep assertions) cannot see:
  1) `\\\\%`      – row break plus comment start (silently deletes the rest of the row)
  2) `$\\\\<cmd>$` – doubled backslash inside math
  3) `\\\\<letter>` – doubled backslash before a command name
  4) a line ending in a single backslash (row break lost, swallows the next command)
  5) `%` inside a tabular row that is not escaped (eats `&` cells)
  6) unbalanced braces, unbalanced $, mismatched \\begin/\\end
Exit code 1 if anything is found.
"""
import re
import sys
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'manuscript')
FILES = [f for f in os.listdir(ROOT) if f.endswith('.tex')]
bad = 0


def report(path, line, kind, text):
    global bad
    bad += 1
    print(f'[FAIL] {path}:{line}: {kind}: {text[:90]}')


def strip_comment(line):
    out, i = [], 0
    while i < len(line):
        if line[i] == '\\' and i + 1 < len(line):
            out.append(line[i:i + 2]); i += 2; continue
        if line[i] == '%':
            break
        out.append(line[i]); i += 1
    return ''.join(out)


for fn in sorted(FILES):
    path = os.path.join(ROOT, fn)
    text = open(path).read()
    lines = text.split('\n')
    in_tabular = 0
    stack = []
    for n, line in enumerate(lines, 1):
        if re.search(r'\\\\%', line):
            report(fn, n, 'doubled backslash before %', line)
        if re.search(r'\$\\\\[A-Za-z]', line):
            report(fn, n, 'doubled backslash inside math', line)
        if re.search(r'\\\\[A-Za-z]', line):
            report(fn, n, 'doubled backslash before command', line)
        if re.search(r'(?<!\\)\\\s*$', line) and not line.rstrip().endswith('\\\\'):
            report(fn, n, 'line ends in a single backslash', line)
        for m in re.finditer(r'\$([^$]*)\$', line):
            if re.search(r'\s[A-Za-z]{2,}\s', m.group(1)):
                report(fn, n, 'math mode spans English words (unbalanced $)', line)
                break
        if '"' in strip_comment(line):
            report(fn, n, 'straight double quote (use LaTeX quotes)', line)
        if in_tabular and '&' in line:
            body = strip_comment(line)
            if '&' not in body:
                report(fn, n, '% comments out cells of a tabular row', line)
        for m in re.finditer(r'\\(begin|end)\{([A-Za-z*]+)\}', line):
            if m.group(1) == 'begin':
                stack.append((m.group(2), n))
                if m.group(2) in ('tabular', 'tabular*', 'longtable'):
                    in_tabular += 1
            else:
                if in_tabular and m.group(2) in ('tabular', 'tabular*', 'longtable'):
                    in_tabular -= 1
                if not stack or stack[-1][0] != m.group(2):
                    report(fn, n, f'\\end{{{m.group(2)}}} without matching \\begin', line)
                else:
                    stack.pop()
    if stack:
        for name, n in stack:
            report(fn, n, f'unclosed \\begin{{{name}}}', '')
    # brace balance over the whole file
    depth = 0
    i = 0
    while i < len(text):
        c = text[i]
        if c == '\\':
            i += 2; continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth < 0:
                report(fn, text[:i].count('\n') + 1, 'unmatched }', '')
                depth = 0
        i += 1
    if depth:
        report(fn, len(lines), f'{depth} unclosed brace(s)', '')
    body = re.sub(r'\\.', '', text)
    for m in re.finditer(r'\b([A-Za-z]{2,})\s+\1\b', body):
        report(fn, body[:m.start()].count('\n') + 1, f'duplicated word: {m.group(0)!r}', '')
    labels = set(re.findall(r'\\label\{((?:tab|fig):[^}]+)\}', text))
    for m in re.finditer(r'\\(?:ref|autoref|cref)\{((?:tab|fig):[^}]+)\}', text):
        if m.group(1) not in labels:
            report(fn, text[:m.start()].count('\n') + 1,
                   f'cross-document reference (label not in this file): {m.group(1)}', '')
    if text.count('$') % 2:
        report(fn, len(lines), 'odd number of $', '')

print('[ok]   tex lint passed' if bad == 0 else f'[FAIL] {bad} issue(s)')
sys.exit(1 if bad else 0)
