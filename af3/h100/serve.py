"""Start one H100 server for prepared inputs. Supply the seed and output path per job."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("af3", "rosettafold3"))
    parser.add_argument("weights", type=Path)
    parser.add_argument("queue", type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    model = json.loads((here / "cf-h100.json").read_text())[args.family]
    if not args.weights.is_dir():
        parser.error(f"missing weight directory {args.weights}")
    args.queue.mkdir(parents=True, exist_ok=True)
    cmd = [str(here / model["binary"]), "-", f'{model["weights_option"]}={args.weights}',
           f"--family={args.family}", *model["flags"], f"--serve={args.queue}",
           f'--steps={model["steps"]}', f'--recycles={model["recycles"]}',
           f'--samples={model["samples"]}', *model["sampler"]]
    loader = here / "lib/ld-linux-x86-64.so.2"
    if loader.is_file():
        cmd = [str(loader), "--library-path", str(loader.parent), *cmd]
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
