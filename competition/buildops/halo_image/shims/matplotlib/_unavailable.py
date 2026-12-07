def module_getattr(modname):
    def __getattr__(name):
        if name.startswith("__"):
            raise AttributeError(name)

        def unavailable(*args, **kwargs):
            raise RuntimeError(f"{modname}.{name} was called, but plotting is not available in this image")
        unavailable.__name__ = name
        return unavailable
    return __getattr__
