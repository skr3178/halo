"""Stand-in for matplotlib.patches: importing works, any call raises."""
from matplotlib._unavailable import module_getattr

__getattr__ = module_getattr("matplotlib.patches")
