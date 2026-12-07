"""Stand-in for plotly.graph_objects: importing works, any call raises."""
from matplotlib._unavailable import module_getattr

__getattr__ = module_getattr("plotly.graph_objects")
