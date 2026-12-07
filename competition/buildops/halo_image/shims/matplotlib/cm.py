"""Stand-in for matplotlib.cm: importing works, any call raises."""
from matplotlib._unavailable import module_getattr

__getattr__ = module_getattr("matplotlib.cm")
