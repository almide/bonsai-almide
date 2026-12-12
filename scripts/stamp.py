import hashlib, pathlib, re, sys

docs = pathlib.Path(__file__).resolve().parent.parent / 'docs'
stamp = re.compile(r'\?v=[0-9a-f]{10}')
name = re.compile(r'''(["'])((?:\./|\.\./)?[\w./-]+\.(?:js|wasm))(?:\?v=[0-9a-f]{10})?\1''')
generated = {docs / 'bonsai' / 'bonsai.js'}
pages = sorted(p for p in docs.rglob('*') if p.suffix in ('.js', '.html', '.wasm', '.css'))

def plain(p):
    data = p.read_bytes()
    return data if p.suffix == '.wasm' or p in generated else stamp.sub('', data.decode()).encode()

digest = hashlib.sha256()
for p in pages:
    digest.update(str(p.relative_to(docs)).encode() + b'\0' + plain(p) + b'\0')
v = digest.hexdigest()[:10]

stale = []
for p in pages:
    if p.suffix not in ('.js', '.html') or p in generated:
        continue
    text = p.read_text()
    new = name.sub(lambda m: f'{m[1]}{m[2]}?v={v}{m[1]}', text)
    if new != text:
        stale.append(str(p.relative_to(docs)))
        if '--check' not in sys.argv:
            p.write_text(new)
if '--check' in sys.argv and stale:
    sys.exit(f'run scripts/stamp.py: these pages do not load version {v}: {", ".join(stale)}')
print(v)
