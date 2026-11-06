#!/usr/bin/env python3
"""
Bundle the ES-module sources into one self-contained HTML page (the Artifact host serves a single file).

    python3 build.py            -> dist/amarnama.html   (publishable page)
                                   dist/preview.html    (same, without external fonts/scripts, for offline checks)

The bundler is deliberately tiny: it orders modules by their imports, strips `import` lines and `export`
keywords, and fails if two modules declare the same top-level name (they share one scope after bundling).
Source rules that keep this safe: single-line imports, named exports only, unique top-level names.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT / 'src'
ENTRY = SRC / 'js' / 'app.js'
IMPORT = re.compile(r"^import\s+.*?from\s+'(\.[^']+)';\s*$", re.M)
DECLARATION = re.compile(r"^(?:export\s+)?(?:async\s+)?(?:function\*?|const|let|class)\s+(\w+)", re.M)


def ordered_modules(entry: Path) -> list[Path]:
    """Dependencies first (post-order DFS over relative imports)."""
    order, seen = [], set()

    def visit(path: Path):
        if path in seen:
            return
        seen.add(path)
        for target in IMPORT.findall(path.read_text(encoding='utf8')):
            visit((path.parent / target).resolve())
        order.append(path)

    visit(entry.resolve())
    return order


def strip_module_syntax(code: str) -> str:
    code = IMPORT.sub('', code)
    return re.sub(r'^export\s+(?=(?:async\s+)?(?:function|const|let|class)\b)', '', code, flags=re.M)


def bundle_js() -> str:
    parts, owners = [], {}
    for path in ordered_modules(ENTRY):
        code = path.read_text(encoding='utf8')
        for name in DECLARATION.findall(code):
            if name in owners:
                sys.exit(f'Duplicate top-level name "{name}" in {path.name} and {owners[name]}')
            owners[name] = path.name
        parts.append(f'// ---- {path.relative_to(SRC)} ----\n{strip_module_syntax(code).strip()}\n')
    return "'use strict';\n" + '\n'.join(parts)


def bundle_css() -> str:
    main = (SRC / 'styles' / 'main.css').read_text(encoding='utf8')
    return '\n'.join((SRC / 'styles' / name).read_text(encoding='utf8') for name in re.findall(r"@import '\./([^']+)';", main))


def page(offline: bool) -> str:
    html = (ROOT / 'index.html').read_text(encoding='utf8')
    html = re.sub(r'<!doctype html>|</?html[^>]*>|</?head>|</?body>|<meta charset[^>]*>|<meta name="viewport"[^>]*>', '', html, flags=re.I)
    html = html.replace('<link rel="stylesheet" href="./src/styles/main.css">', f'<style>\n{bundle_css()}\n</style>')
    # the offline preview keeps top-level names global so they can be inspected from the browser console
    script = bundle_js() if offline else f'(() => {{\n{bundle_js()}\n}})();'
    html = html.replace('<script type="module" src="./src/js/app.js"></script>', f'<script>\n{script}\n</script>')
    if offline:   # no network in the local preview: drop the CDN script and font links
        html = re.sub(r'<link[^>]*fonts[^>]*>', '', html)
        local = ROOT / 'tools' / 'vendor' / 'xlsx.full.min.js'   # optional local copy of SheetJS for upload tests
        replacement = '<script src="../tools/vendor/xlsx.full.min.js"></script>' if local.exists() else ''
        html = re.sub(r'<script src="https://[^"]*"></script>', replacement, html)
    return html.strip() + '\n'


if __name__ == '__main__':
    dist = ROOT / 'dist'
    dist.mkdir(exist_ok=True)
    (dist / 'amarnama.html').write_text(page(offline=False), encoding='utf8')
    preview = page(offline=True)
    (dist / 'preview.html').write_text(
        '<!doctype html><html lang="fa"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"></head><body>' + preview + '</body></html>',
        encoding='utf8')
    print('built', (dist / 'amarnama.html').stat().st_size // 1024, 'KB')
