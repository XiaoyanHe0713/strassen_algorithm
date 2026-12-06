"""Build the streamed C kernel with Zig on Windows or a conventional Unix cc."""
import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zig", help="path to a Zig executable")
    parser.add_argument("--avx2", action="store_true", help="require AVX2 on the host")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    target = here / "_build"
    target.mkdir(exist_ok=True)
    flags = ["-std=c11", "-O3"]
    if args.avx2:
        flags.append("-mavx2")
    source = str(here / "stream.c")
    if os.name == "nt":
        zig = args.zig or shutil.which("zig")
        if not zig and (spec := importlib.util.find_spec("ziglang")):
            zig = str(Path(spec.origin).with_name("zig.exe"))
        if not zig:
            parser.error("install ziglang==0.13.0 or provide --zig PATH")
        zig = str(Path(zig).resolve())
        env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(target / "cache"),
                   ZIG_LOCAL_CACHE_DIR=str(target / "cache"))
        obj = str(target / "stream.obj")
        lib = str(target / "stream.dll")
        subprocess.run([zig, "cc", "-target", "x86_64-windows-gnu", *flags,
                        "-ffreestanding", "-fno-stack-protector", "-c", source,
                        "-o", obj], env=env, check=True)
        subprocess.run([zig, "lld-link", "/dll", "/nodefaultlib", "/entry:DllMainCRTStartup",
                        "/out:"+lib, obj], env=env, check=True)
    else:
        lib = str(target / ("libstream.dylib" if sys.platform == "darwin" else "libstream.so"))
        subprocess.run([os.environ.get("CC", "cc"), *flags, "-fPIC", "-shared", source,
                        "-o", lib], check=True)
    print(lib)


if __name__ == "__main__":
    main()
