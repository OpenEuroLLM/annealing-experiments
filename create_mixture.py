#!/usr/bin/env python3

import argparse
import os
import sys

BASE = "/scratch/project_465002530/training/collection/"


def render(path, base, out, test = False):
    with open(path) as stream:
        for i, line in enumerate(stream):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split(" ")
            if len(fields) != 2:
                print("create-mix.py: invalid line #{}: {}".format(i, line),
                      file = sys.stderr)
                sys.exit(1)
            file = os.path.join(base, fields[1])
            if test:
              if not os.path.isfile(file + ".idx") or not os.path.isfile(file + ".bin"):
                print("create-mix.py: invalid file #{}: {}".format(i, file),
                      file = sys.stderr)
            out.append("{} {}".format(fields[0], file))


def main():
    parser = argparse.ArgumentParser(
        description="Render <ratio> <relpath> datamix lines as a one-line LUMI datamix")
    parser.add_argument("--test", action = "store_true", default = False,
                        help="check that .idx and .bin files exist on local filesystem")
    parser.add_argument("--inputs", nargs="+",
                        help="source file(s) in '<ratio> <relpath>' format, in order")
    parser.add_argument("--dominant", type=str, default=None,
                        help="optional baseline dominant file prepended before the inputs")
    parser.add_argument("--base", type=str, default=BASE,
                        help="absolute collection prefix (default: %(default)s)")
    arguments = parser.parse_args()
    out = []
    if arguments.dominant:
        render(arguments.dominant, arguments.base, out, arguments.test)

    for file in arguments.inputs:
        render(file, arguments.base, out, arguments.test)
    sys.stdout.write(" ".join(out) + "\n")


if __name__ == "__main__":
    main()
