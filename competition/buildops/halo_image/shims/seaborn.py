"""Stand-in for seaborn: the simulator imports it for plotting only. Importing works, any use raises."""


def __getattr__(name):
    raise ImportError(f"seaborn is not available in this image (attribute {name!r} was requested)")
