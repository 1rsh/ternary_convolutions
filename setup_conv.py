"""
Build the ternary_conv_cpp PyTorch C++ extension.

    python setup_conv.py build_ext --inplace

The built module exposes:
    ternary_conv_cpp.forward_bitnet(x, pos_w, neg_w, scale_inv, bias,
                                    IC, OC, KH, KW, stride, padding)
    ternary_conv_cpp.pack_ternary_conv(w, OC, IC, KH, KW)
"""

import os
import platform
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

_HERE = os.path.dirname(os.path.abspath(__file__))

SOURCES = [
    os.path.join(_HERE, "ternary_conv_cpp.cpp"),
    # ggml-bitnet-conv.cpp is #included by ternary_conv_ext.cpp — one TU,
    # no cross-object symbol visibility issues.
]

# Compiler flags: enable SIMD where available
CFLAGS = ["-O3", "-std=c++17"]
LDFLAGS = []

system = platform.machine().lower()
if "arm" in system or "aarch64" in system:
    CFLAGS += ["-march=armv8-a+simd"]   # NEON
else:
    CFLAGS += ["-mavx2", "-mfma"]        # x86 AVX2 + FMA

# OpenMP: enables at::parallel_for to actually use threads.
# macOS ships Clang without bundled OpenMP; use libomp from Homebrew.
_OMP_PREFIX = "/opt/homebrew/opt/libomp"
if os.path.isdir(_OMP_PREFIX):
    CFLAGS  += [f"-I{_OMP_PREFIX}/include", "-Xclang", "-fopenmp"]
    LDFLAGS += [f"-L{_OMP_PREFIX}/lib", "-lomp"]
else:
    # Linux / x86 Clang/GCC with system OpenMP
    CFLAGS  += ["-fopenmp"]
    LDFLAGS += ["-fopenmp"]

# Apple Accelerate: public BLAS/LAPACK framework that routes through AMX on
# Apple Silicon.  cblas_sgemm in Accelerate is the fastest fp32 GEMM available
# on macOS without using undocumented AMX intrinsics directly.
if platform.system() == "Darwin":
    LDFLAGS += ["-framework", "Accelerate"]


def load(verbose: bool = False):
    """JIT-compile and return the ternary_conv_cpp module.

    Faster than a full setuptools install during development:
        import setup_conv
        ternary_conv_cpp = setup_conv.load()
    """
    from torch.utils.cpp_extension import load as _load
    return _load(
        name="ternary_conv_cpp",
        sources=SOURCES,
        extra_cflags=CFLAGS,
        extra_ldflags=LDFLAGS,
        verbose=verbose,
    )


if __name__ == "__main__":
    setup(
        name="ternary_conv_cpp",
        ext_modules=[
            CppExtension(
                name="ternary_conv_cpp",
                sources=SOURCES,
                extra_compile_args=CFLAGS,
            )
        ],
        cmdclass={"build_ext": BuildExtension},
    )
