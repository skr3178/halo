"""Stand-in for matplotlib.pyplot: importing works, any call raises."""
from matplotlib._unavailable import module_getattr

__getattr__ = module_getattr("matplotlib.pyplot")
