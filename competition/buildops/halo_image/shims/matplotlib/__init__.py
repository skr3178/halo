"""Stand-in for matplotlib. Halo's images do not ship it. The simulator imports it (pyplot, dates, colors,
patches, ticker, cm) only for plotting helpers that a simulation never calls: every use is inside a plotting
function. Importing works; calling anything raises, so a silent difference is impossible."""
__version__ = "0-stub"


def __getattr__(name):
    # AttributeError (not ImportError) so `from matplotlib import cm` falls through to the submodule file.
    raise AttributeError(f"matplotlib stand-in has no attribute {name!r}")
