"""Stand-in for numba's decorators. Halo's training image ships only numba's CUDA part (no njit).

The simulator compiles two small functions with @numba.njit. Run as plain Python they give bit-identical
results (checked: same day cost to the last digit with NUMBA_DISABLE_JIT=1), about 3x slower. Anything else
from numba raises, so a silent difference is impossible.
"""
__version__ = "0-stub"


def njit(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda f: f


jit = njit


def __getattr__(name):
    raise ImportError(f"numba.{name} is not available: only njit/jit are provided by this stand-in")
