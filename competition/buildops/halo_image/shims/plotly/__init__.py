"""Stand-in for plotly. The simulator imports plotly.graph_objects and plotly.io only in writer_lib's HTML
plot writer, which a simulation never calls. Importing works; calling anything raises."""
__version__ = "0-stub"


def __getattr__(name):
    raise AttributeError(f"plotly stand-in has no attribute {name!r}")
