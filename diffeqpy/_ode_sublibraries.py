from functools import cache
import json
from pathlib import Path
from threading import RLock

from filelock import FileLock
from juliacall import Main, ModuleValue


with Path(__file__).with_suffix(".json").open(encoding="utf-8") as catalog:
    _packages = json.load(catalog)

_owners = {
    name: package
    for package, info in _packages.items()
    for name in (package, *info["exports"])
}
_lock = RLock()


@cache
def _loader():
    return Main.include(str(Path(__file__).with_suffix(".jl")))


@cache
def _load_sublibrary(package):
    info = _packages[package]
    project = Path(Main.Base.active_project())
    # JuliaPkg uses the same lock when resolving this project.
    with FileLock(project.with_name("lock.pid")):
        return _loader().load_sublibrary(package, info["uuid"], info["version"])


class _SolverModule(ModuleValue):
    __slots__ = ()

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name not in _owners:
                raise
        with _lock:
            package = _load_sublibrary(_owners[name])
            _loader().import_into(self, package)
            return super().__getattr__(name)

    def __dir__(self):
        return sorted(set(super().__dir__()).union(_owners))


def solver_module(module):
    # Keep JuliaCall's native module conversion for callbacks and seval.
    module.__class__ = _SolverModule
    return module
