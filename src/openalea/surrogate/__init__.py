"""**surrogate**

Surrogate methods for FSPM
"""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("openalea.surrogate")
except PackageNotFoundError:
    # package is not installed
    pass
