"""Console progress output for the standalone simulator runtime."""


def clean_print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    print(*args, **kwargs)
