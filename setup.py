from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pybind11
from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


def _compiler_supports_openmp(compiler_bin: str) -> tuple[list[str], list[str]]:
    """Probe whether the active C++ compiler can compile and link OpenMP cleanly."""
    if os.environ.get("CUPELLA_DISABLE_OPENMP", "").strip().lower() in ("1", "true", "yes"):
        return [], []
    code = "#include <omp.h>\nint main() { return omp_get_max_threads() > 0 ? 0 : 1; }\n"
    candidates = [
        (["-fopenmp"], ["-fopenmp"]),
        (["-Xpreprocessor", "-fopenmp"], ["-lomp"]),
    ]
    if sys.platform == "darwin":
        candidates = [
            (["-Xpreprocessor", "-fopenmp"], ["-lomp"]),
            (["-fopenmp"], ["-fopenmp"]),
        ]
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "probe_omp.cpp"
        exe = Path(td) / "probe_omp"
        src.write_text(code, encoding="utf-8")
        for cflags, lflags in candidates:
            cmd = [compiler_bin, "-std=c++20", *cflags, str(src), "-o", str(exe), *lflags]
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=15)
                if proc.returncode == 0:
                    return cflags, lflags
            except (OSError, subprocess.SubprocessError):
                continue
    return [], []


class CupellaBuildExt(build_ext):
    def build_extensions(self) -> None:
        cc = os.environ.get("CXX") or (self.compiler.compiler_cxx[0] if self.compiler.compiler_cxx else "c++")
        omp_c, omp_l = _compiler_supports_openmp(cc)
        for ext in self.extensions:
            if sys.platform == "win32":
                ext.extra_compile_args = ["/std:c++20", "/O2"]
            else:
                ext.extra_compile_args = ["-std=c++20", "-O3", "-ffp-contract=off", "-fvisibility=hidden", *omp_c]
                ext.extra_link_args = [*omp_l]
                if sys.platform == "darwin":
                    ext.extra_compile_args.append("-mmacosx-version-min=11.0")
        super().build_extensions()


ext_modules = [
    Extension(
        "cupella._cupella_ext",
        sources=["src/cupella/_core/bindings.cpp"],
        include_dirs=[pybind11.get_include(), "src/cupella/_core"],
        libraries=["z"],
        language="c++",
    )
]

setup(
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    ext_modules=ext_modules,
    cmdclass={"build_ext": CupellaBuildExt},
    include_package_data=True,
)
