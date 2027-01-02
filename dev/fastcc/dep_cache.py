#!/usr/bin/env python3
"""Safe dependency-list reuse for build.sh --incremental.

Avoids re-invoking `nvcc -M` on unchanged translation units when ALL of the
following are verified unchanged since the dependency list was recorded:
  - build script, helper script, compiler binary/version/env key, cwd, src, and full argv
  - include-search environment variables (CPATH, C_INCLUDE_PATH, CPLUS_INCLUDE_PATH, ...)
  - exact entry-name listings of every quoted-include folder (parent dir of every recorded
    dependency) and every -I/-isystem/-iquote/CPATH search directory (so any newly added
    shadowing header or deleted file immediately forces a fresh `nvcc -M`)
  - every file in the recorded dependency list: regular file present, size and mtime_ns
    unchanged (or, if size/mtime moved or mtime/ctime is recent, exact SHA-256
    verified identical — handling touched-but-equal files without invoking `nvcc -M`)

Any mismatch, missing file, new directory entry, options-file flag, or error returns
non-zero so build.sh falls back to `nvcc -M` as usual.
"""
import hashlib
import json
import os
import stat
import sys
import tempfile
import time

CACHE_VERSION = 1

ENV_INCLUDE_DIRS = (
    'CPATH',
    'C_INCLUDE_PATH',
    'CPLUS_INCLUDE_PATH',
    'OBJC_INCLUDE_PATH',
    'INCLUDE',
    'INCLUDES',
    'SYSTEM_INCLUDES',
)

ENV_KEY_VARS = ENV_INCLUDE_DIRS + (
    'CUDA_PATH',
    'CUDA_HOME',
    'COMPILER_PATH',
    'GCC_EXEC_PREFIX',
)

RECENT_NS = 60_000_000_000  # a minute: a file edited around the save is hashed again, also on a busy machine


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(131072)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _has_unsafe_flags(argv, env):
    for a in argv:
        if a in ('-optf', '--options-file') or a.startswith(('-optf=', '--options-file=', '@')):
            return True
    for k in ('NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS'):
        val = env.get(k, '')
        if not val:
            continue
        if any(c in val for c in ('"', "'", '\\', '\n', '\r')):
            return True
        if '-optf' in val or '--options-file' in val or '@' in val:
            return True
    return False


def _extract_flag_dirs(tokens):
    dirs = []
    i = 0
    n = len(tokens)
    while i < n:
        t = tokens[i]
        if t in ('-I', '-isystem', '-iquote', '--include-path', '--system-include') and i + 1 < n:
            dirs.append(tokens[i + 1])
            i += 2
            continue
        if t.startswith('-I') and len(t) > 2:
            dirs.append(t[2:])
        elif t.startswith('--include-path='):
            dirs.append(t.split('=', 1)[1])
        elif t.startswith('--system-include='):
            dirs.append(t.split('=', 1)[1])
        elif t.startswith('-isystem') and len(t) > 8:
            dirs.append(t[8:])
        elif t.startswith('-iquote') and len(t) > 7:
            dirs.append(t[7:])
        i += 1
    return dirs


def _search_roots(argv, env):
    roots = []
    roots.extend(_extract_flag_dirs(argv))
    for k in ('NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS'):
        val = env.get(k, '')
        if val:
            roots.extend(_extract_flag_dirs(val.split()))
    for k in ENV_INCLUDE_DIRS:
        val = env.get(k)
        if val is None or val == '':
            continue
        for part in val.split(os.pathsep):
            roots.append(part if part else '.')
    return roots


def _collect_watch_dirs(file_paths, argv, env):
    seen = set()
    ordered = []

    def add_dir(d):
        d = d if d else '.'
        if d not in seen:
            seen.add(d)
            ordered.append(d)

    # 1. Quoted-include folders: parent dir of every recorded file (both literal and realpath).
    for p in file_paths:
        d = os.path.dirname(p) or '.'
        add_dir(d)
        try:
            rd = os.path.dirname(os.path.realpath(p)) or '.'
            add_dir(rd)
        except OSError:
            pass

    # 2. Explicit -I / -isystem / -iquote / CPATH search directories.
    roots = _search_roots(argv, env)
    for r in roots:
        add_dir(r)
        if os.path.isdir(r):
            try:
                add_dir(os.path.realpath(r))
            except OSError:
                pass

    # 3. Relative subdir shadows across search roots (e.g., first/sub/a.h shadowing second/sub/a.h).
    real_roots = []
    for r in roots:
        if os.path.isdir(r):
            try:
                real_roots.append((r, os.path.realpath(r)))
            except OSError:
                pass
    if real_roots:
        sub_dirs = set()
        for p in file_paths:
            try:
                rp = os.path.realpath(p)
            except OSError:
                continue
            for _, rr in real_roots:
                prefix = rr.rstrip(os.sep) + os.sep
                if rp.startswith(prefix):
                    rel_dir = os.path.dirname(rp[len(prefix):])
                    if rel_dir:
                        sub_dirs.add(rel_dir)
        # A quoted "sub/a.h" searches the including file's directory first,
        # even with a single -I or CPATH root. Freeze the parent list before
        # adding descendants. A missing component is covered by its parent's
        # listing, so avoid caching every nonexistent combination.
        parents = tuple(ordered)
        for sd in sorted(sub_dirs):
            parts = sd.split(os.sep)
            for parent in parents:
                cur = parent
                for part in parts:
                    cur = os.path.join(cur, part)
                    if cur not in seen:
                        if not os.path.lexists(cur):
                            break
                        add_dir(cur)

    return ordered


def _snapshot_dir(d):
    if not os.path.isdir(d):
        if os.path.exists(d) or os.path.islink(d):
            return None  # non-dir path occupying slot: signal caller to bail
        return False     # absent directory
    return sorted(os.listdir(d))


def _compute_key(meta, src, argv, env):
    h = hashlib.sha256(b'lf-dep-cache-v1\0')
    for k in ('self_id', 'helper_id', 'nvcc_bin', 'nvcc_id', 'nvcc_env_key'):
        h.update(k.encode() + b'=' + meta[k].encode('utf-8', errors='surrogateescape') + b'\0')
    h.update(b'cwd=' + os.getcwd().encode('utf-8', errors='surrogateescape') + b'\0')
    h.update(b'src=' + src.encode('utf-8', errors='surrogateescape') + b'\0')
    h.update(b'argv\0')
    for a in argv:
        h.update(a.encode('utf-8', errors='surrogateescape') + b'\0')
    h.update(b'env\0')
    for k in ENV_KEY_VARS:
        if k in env:
            h.update(f'{k}={env[k]}\0'.encode('utf-8', errors='surrogateescape'))
    return h.hexdigest()


def _parse_hashes_file(hashes_path):
    entries = []
    with open(hashes_path, 'r', encoding='utf-8', errors='surrogateescape') as f:
        for raw in f:
            line = raw.rstrip('\n')
            if not line:
                continue
            # Refuse escaped sha256sum lines (leading backslash)
            if line.startswith('\\') or len(line) < 67 or line[64:66] != '  ':
                return None
            digest = line[:64]
            path = line[66:]
            if any(c not in '0123456789abcdef' for c in digest):
                return None
            entries.append((digest, path))
    return entries if entries else None


def cmd_save(cache_path, src, hashes_path, meta, argv):
    env = os.environ
    if _has_unsafe_flags(argv, env):
        return 1
    entries = _parse_hashes_file(hashes_path)
    if not entries:
        return 1

    files = []
    found_src = False
    for digest, path in entries:
        try:
            st = os.stat(path)
        except OSError:
            return 1
        if not stat.S_ISREG(st.st_mode):
            return 1
        try:
            if os.path.samefile(src, path):
                found_src = True
        except OSError:
            return 1
        files.append([path, st.st_size, st.st_mtime_ns, digest])
    if not found_src:
        return 1

    watch_dirs = _collect_watch_dirs([e[1] for e in entries], argv, env)
    dirs = []
    for d in watch_dirs:
        try:
            snap = _snapshot_dir(d)
        except OSError:
            return 1
        if snap is None:
            return 1
        dirs.append([d, snap])

    data = {
        'v': CACHE_VERSION,
        'key': _compute_key(meta, src, argv, env),
        'saved_ns': time.time_ns(),
        'files': files,
        'dirs': dirs,
    }
    parent = os.path.dirname(os.path.abspath(cache_path))
    fd, tmp_path = tempfile.mkstemp(prefix='.depcache.', dir=parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', errors='surrogateescape') as f:
            json.dump(data, f, separators=(',', ':'))
        os.replace(tmp_path, cache_path)
    except OSError:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return 1
    return 0


def cmd_check(cache_path, src, out_path, meta, argv):
    env = os.environ
    if _has_unsafe_flags(argv, env):
        return 1
    try:
        with open(cache_path, 'r', encoding='utf-8', errors='surrogateescape') as f:
            data = json.load(f)
    except (OSError, ValueError):
        return 1

    if not isinstance(data, dict) or data.get('v') != CACHE_VERSION:
        return 1
    if data.get('key') != _compute_key(meta, src, argv, env):
        return 1

    dirs = data.get('dirs')
    files = data.get('files')
    saved_ns = data.get('saved_ns')
    if not isinstance(dirs, list) or not isinstance(files, list) or not files or not isinstance(saved_ns, int):
        return 1

    # 1. Verify every watched folder still has the exact same entry names.
    for item in dirs:
        if not isinstance(item, list) or len(item) != 2:
            return 1
        d, recorded = item
        try:
            if recorded is False:
                if os.path.exists(d) or os.path.islink(d):
                    return 1
            elif isinstance(recorded, list):
                if not os.path.isdir(d):
                    return 1
                if sorted(os.listdir(d)) != recorded:
                    return 1
            else:
                return 1
        except OSError:
            return 1

    # 2. Verify every recorded dependency file.
    now_ns = time.time_ns()
    found_src = False
    out_lines = []
    for item in files:
        if not isinstance(item, list) or len(item) != 4:
            return 1
        path, size, mtime_ns, digest = item
        try:
            st = os.stat(path)
        except OSError:
            return 1
        if not stat.S_ISREG(st.st_mode):
            return 1
        try:
            if os.path.samefile(src, path):
                found_src = True
        except OSError:
            return 1

        need_hash = (
            st.st_size != size
            or st.st_mtime_ns != mtime_ns
            # An archive can restore the old mtime on a same-size edit. On Unix
            # ctime still advances, so rehash instead of failing every pre-link check.
            or st.st_ctime_ns >= saved_ns - RECENT_NS
            or st.st_mtime_ns >= saved_ns - RECENT_NS
            or abs(now_ns - st.st_mtime_ns) < RECENT_NS
        )
        if need_hash:
            try:
                actual = _sha256_file(path)
            except OSError:
                return 1
            if actual != digest:
                return 1
        out_lines.append(f'{digest}  {path}\n')

    if not found_src:
        return 1

    try:
        with open(out_path, 'w', encoding='utf-8', errors='surrogateescape') as f:
            f.writelines(out_lines)
    except OSError:
        return 1
    return 0


def main(argv):
    if len(argv) < 2 or argv[0] not in ('check', 'save'):
        return 2
    mode = argv[0]
    cache_path = src = hashes_path = out_path = None
    meta = {
        'self_id': '',
        'helper_id': '',
        'nvcc_bin': '',
        'nvcc_id': '',
        'nvcc_env_key': '',
    }
    i = 1
    cmd = None
    while i < len(argv):
        a = argv[i]
        if a == '--':
            cmd = argv[i + 1:]
            break
        if i + 1 >= len(argv):
            return 2
        v = argv[i + 1]
        if a == '--cache':
            cache_path = v
        elif a == '--src':
            src = v
        elif a == '--hashes':
            hashes_path = v
        elif a == '--out':
            out_path = v
        elif a == '--self-id':
            meta['self_id'] = v
        elif a == '--helper-id':
            meta['helper_id'] = v
        elif a == '--nvcc-bin':
            meta['nvcc_bin'] = v
        elif a == '--nvcc-id':
            meta['nvcc_id'] = v
        elif a == '--nvcc-env-key':
            meta['nvcc_env_key'] = v
        else:
            return 2
        i += 2

    if not cache_path or not src or cmd is None:
        return 2
    if mode == 'save':
        if not hashes_path:
            return 2
        return cmd_save(cache_path, src, hashes_path, meta, cmd)
    if not out_path:
        return 2
    return cmd_check(cache_path, src, out_path, meta, cmd)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
