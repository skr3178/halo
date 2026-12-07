"""Stand-in for matplotlib.dates: importing works, any call raises."""
from matplotlib._unavailable import module_getattr

__getattr__ = module_getattr("matplotlib.dates")
