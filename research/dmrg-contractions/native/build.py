"""Build both AVX2/FMA panel kernels. The library stays in native/_build/."""
import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zig", type=Path)
    args = parser.parse_args()
    src = Path(__file__).with_name("packed.c").resolve()
    target = src.parent / "_build"
    target.mkdir(exist_ok=True)
    flags = ["-std=c11", "-O3", "-mavx2", "-mfma"]
    if os.name == "nt":
        zig = args.zig or shutil.which("zig")
        if not zig and (spec := find_spec("ziglang")):
            zig = Path(spec.origin).with_name("zig.exe")
        if not zig:
            parser.error("provide --zig PATH or install ziglang 0.13.0")
        zig = Path(zig).resolve()
        env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(target/"cache"),
                   ZIG_LOCAL_CACHE_DIR=str(target/"cache"))
        obj = target / "packed.obj"
        subprocess.run([zig, "cc", "-target", "x86_64-windows-gnu", *flags,
                        "-ffreestanding", "-fno-stack-protector", "-c", src, "-o", obj],
                       env=env, check=True)
        lib = target/"packed.dll"
        subprocess.run([zig, "lld-link", "/dll", "/nodefaultlib", "/entry:DllMainCRTStartup",
                        "/out:"+str(lib), obj], env=env, check=True)
    else:
        lib = target/("libpacked.dylib" if sys.platform == "darwin" else "libpacked.so")
        subprocess.run([os.environ.get("CC", "cc"), *flags, "-shared", "-fPIC",
                        src, "-o", lib], check=True)
    print(lib)


if __name__ == "__main__":
    main()
