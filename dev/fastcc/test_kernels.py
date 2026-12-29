"""Pure-CPU unit tests for dev/fastcc/kernels.py."""
import contextlib
import importlib.util
import io
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "kernels.py"


def load_mod():
    spec = importlib.util.spec_from_file_location("fastcc_kernels_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_elf64(sections, *, extended=False):
    """Build a minimal 64-bit little-endian ELF with given [(name, sh_type, data)] sections."""
    shstr = bytearray(b"\0")
    sh_entries = [(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)]  # SHT_NULL
    payload = bytearray(64)  # ELF64 header
    for name, sh_type, data in sections:
        name_off = len(shstr)
        shstr.extend(name.encode("ascii") + b"\0")
        data_off = len(payload)
        if sh_type != 8:  # SHT_NOBITS
            payload.extend(data)
        sh_entries.append((name_off, sh_type, 0, 0, data_off, len(data), 0, 0, 1, 0))
    shstr_name_off = len(shstr)
    shstr.extend(b".shstrtab\0")
    shstr_off = len(payload)
    payload.extend(shstr)
    strx = len(sh_entries)
    sh_entries.append((shstr_name_off, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0))

    shoff = len(payload)
    num = len(sh_entries)
    if extended:
        # ELF64 extended numbering: e_shnum=0 -> sh[0].sh_size, e_shstrndx=0xffff -> sh[0].sh_link.
        sh_entries[0] = (0, 0, 0, 0, 0, num, strx, 0, 0, 0)
        hdr_num, hdr_strx = 0, 0xffff
    else:
        hdr_num, hdr_strx = num, strx

    for entry in sh_entries:
        payload.extend(struct.pack("<IIQQQQIIQQ", *entry))

    hdr = bytearray(64)
    hdr[0:4] = b"\x7fELF"
    struct.pack_into("<Q", hdr, 40, shoff)
    struct.pack_into("<HHH", hdr, 58, 64, hdr_num, hdr_strx)
    payload[0:64] = hdr
    return bytes(payload)


class FastccKernelsTests(unittest.TestCase):
    def test_section_comparison_keeps_sm_but_ignores_extraction_order(self):
        mod = load_mod()

        def counts(entries):
            def extract(cmd, cwd=None, **kw):
                for i, (sm, text, const) in enumerate(entries, 1):
                    data = make_elf64([(".text.k", 1, text), (".nv.constant3", 1, const)])
                    (Path(cwd) / f"test.sm_75.{i}.{sm}.cubin").write_bytes(data)
            with mock.patch.object(mod.subprocess, "run", side_effect=extract):
                return mod.kernels("test")[0]

        a = ("sm_86", b"A", b"1")
        b = ("sm_89", b"B", b"2")
        base = counts([a, b])
        self.assertEqual(base, counts([b, a]))
        self.assertNotEqual(base, counts([("sm_86", b"B", b"1"), ("sm_89", b"A", b"2")]))
        self.assertNotEqual(base, counts([("sm_86", b"A", b"2"), ("sm_89", b"B", b"1")]))
        self.assertNotEqual(counts([a]), counts([("sm_90a", b"A", b"1")]))
        with self.assertRaisesRegex(SystemExit, "cannot identify CUDA target"):
            counts([("unknown", b"A", b"1")])

    def test_empty_cubins_fail_closed_instead_of_exiting_zero(self):
        mod = load_mod()
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a.bin", Path(td) / "b.bin"
            a.write_bytes(b"a")
            b.write_bytes(b"b")
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(mod.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = mod.main([str(a), str(b)])
            self.assertEqual(rc, 1)
            self.assertIn("cubins 0 / 0", out.getvalue())

    def test_extended_section_numbering_and_temp_dir_cleanup(self):
        mod = load_mod()
        cubin = make_elf64([(".text.kernelA_deadbeef_12", 1, b"\x01\x02\x03\x04")], extended=True)
        seen_cwds = []

        def fake_cuobjdump(cmd, cwd=None, **kw):
            seen_cwds.append(Path(cwd))
            (Path(cwd) / "test.1.sm_89.cubin").write_bytes(cubin)
            return subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a.bin"
            a.write_bytes(b"a")
            with mock.patch.object(mod.subprocess, "run", side_effect=fake_cuobjdump):
                counts, files = mod.kernels(str(a))
            self.assertEqual(files, 1)
            self.assertEqual(sum(counts.values()), 1)
            (name, _, _), = counts.keys()
            self.assertEqual(name, ".text.kernelA_H")
            self.assertEqual(len(seen_cwds), 1)
            self.assertFalse(seen_cwds[0].exists(), "extracted cubin temp dir leaked")


    def test_constants_only_and_empty_text_cubins_fail_closed_while_constants_still_diff(self):
        mod = load_mod()
        const_only = make_elf64([(".nv.constant3", 1, b"data")])
        empty_text = make_elf64([(".text.empty", 1, b""), (".nv.constant3", 1, b"data")])
        k_same = make_elf64([(".text.kernelA", 1, b"\x01\x02\x03\x04"), (".nv.constant3", 1, b"data1")])
        k_diff_const = make_elf64([(".text.kernelA", 1, b"\x01\x02\x03\x04"), (".nv.constant3", 1, b"data2")])

        def run_pair(elf_a, elf_b):
            with tempfile.TemporaryDirectory() as td:
                a, b = Path(td) / "a.bin", Path(td) / "b.bin"
                a.write_bytes(b"a")
                b.write_bytes(b"b")
                payloads = iter([elf_a, elf_b])

                def fake_cuobjdump(cmd, cwd=None, **kw):
                    (Path(cwd) / "test.1.sm_89.cubin").write_bytes(next(payloads))
                    return subprocess.CompletedProcess(cmd, 0)

                out, err = io.StringIO(), io.StringIO()
                with mock.patch.object(mod.subprocess, "run", side_effect=fake_cuobjdump), \
                        contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    rc = mod.main([str(a), str(b)])
                return rc, out.getvalue(), err.getvalue()

        rc, _, err = run_pair(const_only, const_only)
        self.assertEqual(rc, 1)
        self.assertIn("nonempty .text.*", err)

        rc, _, err = run_pair(empty_text, empty_text)
        self.assertEqual(rc, 1)
        self.assertIn("nonempty .text.*", err)

        rc, _, _ = run_pair(k_same, k_same)
        self.assertEqual(rc, 0)

        rc, out, _ = run_pair(k_same, k_diff_const)
        self.assertEqual(rc, 1)
        self.assertIn("differs: .nv.constant3", out)


if __name__ == "__main__":
    unittest.main()
