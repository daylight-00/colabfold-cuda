#!/usr/bin/env python3
"""kernels.py <cf-a> <cf-b>: every kernel's machine code in one program against the other's (sections of the embedded cubins)."""
import collections, hashlib, os, re, struct, subprocess, sys, tempfile

EMPTY_SHA256 = hashlib.sha256(b'').hexdigest()


def parse_cubin(b):
    off, = struct.unpack_from('<Q', b, 40)
    size, num, strx = struct.unpack_from('<HHH', b, 58)
    if num == 0 and off:
        num = struct.unpack_from('<IIQQQQIIQQ', b, off)[5]
    sh = [struct.unpack_from('<IIQQQQIIQQ', b, off + i * size) for i in range(num)]
    if not sh:
        return []
    if strx == 0xffff:
        strx = sh[0][6]
    names = sh[strx][4]
    out = []
    for s in sh:
        n = b[names + s[0]:b.index(b'\0', names + s[0])].decode()
        if n.startswith(('.text.', '.nv.constant')) and s[1] != 8:
            key = re.sub(r'(_INTERNAL_|__nv_static_\d+__)[0-9a-f]{8}', r'\1', re.sub(r'_[0-9a-f]{8}_\d+(?=_|$)', '_H', n))
            out.append((key, hashlib.sha256(b[s[4]:s[4] + s[5]]).hexdigest()))
    return out


def kernels(exe):
    c = collections.Counter()
    files = 0
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(['cuobjdump', '-xelf', 'all', os.path.realpath(exe)], cwd=d, check=True, stdout=subprocess.DEVNULL)
        for f in os.listdir(d):
            with open(os.path.join(d, f), 'rb') as fh:
                b = fh.read()
            if b[:4] != b'\x7fELF':
                continue
            files += 1
            # cuobjdump names each image <program>.<index>.<sm>.cubin. The index can change on relink.
            target = re.search(r'\.(sm_[0-9]+[a-z]?)\.cubin$', f)
            if not target:
                raise SystemExit(f'cannot identify CUDA target in {f}')
            for name, digest in parse_cubin(b):
                c[name, target[1], digest] += 1
    return c, files


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) != 2:
        sys.stderr.write('usage: kernels.py <cf-a> <cf-b>\n')
        return 2
    a, fa = kernels(argv[0])
    b, fb = kernels(argv[1])
    x, y = a - b, b - a
    print(f'kernels: cubins {fa} / {fb}, sections {sum(a.values())} / {sum(b.values())}, only in the first {sum(x.values())}, only in the second {sum(y.values())}')
    for name, sm in sorted({(n, sm) for n, sm, _ in x + y})[:12]:
        print('  differs:', name[:160], sm)
    has_text_a = any(n.startswith('.text.') and h != EMPTY_SHA256 for n, _, h in a)
    has_text_b = any(n.startswith('.text.') and h != EMPTY_SHA256 for n, _, h in b)
    if fa == 0 or fb == 0 or not has_text_a or not has_text_b:
        print('  error: no nonempty .text.* kernel sections compared', file=sys.stderr)
        return 1
    return 1 if x or y else 0


if __name__ == '__main__':
    sys.exit(main())
