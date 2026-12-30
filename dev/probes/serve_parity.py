"""Compare complete AF3 or RF3 serve outputs on two prepared inputs, including repeated jobs."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile
import time


def run(binary, args, root, flags):
    queue = root / "queue"
    queue.mkdir(parents=True)
    server = subprocess.Popen([binary, "-", f"--bundle={args.bundle}", f"--family={args.family}",
                               "--fast", "--no-fp8", f"--serve={queue}", *flags])
    try:
        af3 = args.family == "af3"
        common = ["--steps=100", "--recycles=10", "--update=euler", "--schedule=karras"] if af3 else [
            "--steps=50", "--recycles=9"]
        digests = []
        cases = [(args.input_a, "42", 8, common), (args.input_b, "100", 8, common),
                 (args.input_a, "42", 8, common), (args.input_b, "42", 1, common),
                 (args.input_b, "42,100", 2, common)]
        if args.graph:
            # Exercise a short eager recycle and a rejected job before returning to graph replay.
            eager = ["--recycles=2" if opt.startswith("--recycles=") else opt for opt in common]
            cases.extend([(args.input_a, "42", 1, eager), (args.input_b, None, None, None)])
        cases.append(cases[0])
        for i, (data, seeds, samples, settings) in enumerate(cases, 1):
            out = root / str(i)
            out.mkdir()
            if settings is None:
                lines = [str(data), "--invalid-serve-probe"]
            else:
                lines = [str(data), f"--out={out}/fold.cif", *settings, f"--samples={samples}", f"--seeds={seeds}"]
            tmp = queue / "pending"
            tmp.write_text("\n".join(lines) + "\n")
            tmp.rename(queue / f"{i:03}.job")
            done = queue / f"{i:03}.done"
            deadline = time.monotonic() + args.timeout
            while not done.exists():
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"{binary}, job {i} did not finish")
                time.sleep(0.005)
            if settings is None:
                if done.read_text().strip() != "1" or server.poll() is not None:
                    raise RuntimeError(f"{binary} failed to reject an invalid request cleanly")
                continue
            if done.read_text().strip() != "0":
                raise RuntimeError((queue / f"{i:03}.log").read_text()[-2000:])
            # Read as soon as .done is visible, before closing the server or starting another request.
            files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
            count = samples * len(seeds.split(","))
            if len(files) != (3 if count == 1 else 4 + 3 * count):
                raise RuntimeError(f"{binary}, job {i} has unexpected outputs {sorted(files)}")
            digests.append(files)
        (queue / "999.job").write_text("quit\n")
        if server.wait(timeout=30):
            raise RuntimeError(f"{binary} exited with {server.returncode}")
        if not digests[0] == digests[2] == digests[-1]:
            raise RuntimeError(f"{binary} changed a repeated request")
        return digests
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=["af3", "rosettafold3"])
    for flag in ["bundle", "before", "after", "input-a", "input-b"]:
        parser.add_argument("--" + flag, required=True, type=lambda path: Path(path).resolve(strict=True))
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--graph", action="store_true",
                        help="compare the timed baseline to per-step conditioning with graph capture")
    parser.add_argument("--parallel-transition", action="store_true",
                        help="overlap RF3 transitions on the graph arm")
    args = parser.parse_args()
    if args.parallel_transition and (not args.graph or args.family != "rosettafold3"):
        parser.error("--parallel-transition requires --graph and --family rosettafold3")
    flags = ["--conditioning-per-step"] if args.graph else ["--stages"]
    if args.parallel_transition:
        flags.append("--parallel-transition")
    with tempfile.TemporaryDirectory() as tmp:
        before = run(args.before, args, Path(tmp) / "before", ["--stages"])
        after = run(args.after, args, Path(tmp) / "after", flags)
        for i, (a, b) in enumerate(zip(before, after), 1):
            changed = sorted(name for name in a.keys() | b.keys() if a.get(name) != b.get(name))
            if changed:
                raise SystemExit(f"job {i} changed {changed}")
        print(f"{args.family}: {sum(map(len, before))} files matched")


if __name__ == "__main__":
    main()
