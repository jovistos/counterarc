"""Plugin registry with lazy built-in packages and external entry points."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from importlib import import_module
from importlib.metadata import entry_points
from typing import Any

from .package import EnvironmentPackage

_BUILTIN_ENVS: tuple[str, ...] = (
    "avalon",
    "decrypto",
    "leduc",
    "welfare_diplomacy",
)


def _load_builtin_package(name: str) -> EnvironmentPackage:
    module = import_module(f"counterarc.plugins.{name}.package")
    try:
        package = module.PACKAGE
    except AttributeError:
        package = None
    if not isinstance(package, EnvironmentPackage):
        raise TypeError(f"plugin {name!r} did not expose an EnvironmentPackage")
    return package


def _factory_for(name: str) -> Callable[[], EnvironmentPackage]:
    def build() -> EnvironmentPackage:
        return _load_builtin_package(name)

    return build


class PluginRegistry:
    """Lazy plugin and opponent name registry."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], EnvironmentPackage]] = {}
        self._packages: dict[str, EnvironmentPackage] = {}
        self._builtins_registered = False
        self._external_loaded = False

    def _register_builtins(self) -> None:
        if self._builtins_registered:
            return
        self._builtins_registered = True
        for name in _BUILTIN_ENVS:
            self._factories.setdefault(name, _factory_for(name))

    def register(
        self, name: str, factory: Callable[[], EnvironmentPackage]
    ) -> None:
        clean = str(name).strip()
        if not clean:
            raise ValueError("plugin name must be non-empty")
        self._register_builtins()
        self._factories[clean] = factory
        self._packages.pop(clean, None)

    def _load_external(self) -> None:
        if self._external_loaded:
            return
        self._external_loaded = True
        try:
            discovered: Any = entry_points()
            selected = (
                discovered.select(group="counterarc.plugins")
                if hasattr(discovered, "select")
                else discovered.get("counterarc.plugins", [])
            )
        except Exception:  # noqa: BLE001 - optional entry-point failure must not break CLI
            return
        for entry in selected:
            name = str(entry.name).strip()
            if not name or name in self._packages:
                continue
            try:
                loaded = entry.load()
                package = loaded() if callable(loaded) else loaded
            except Exception:  # noqa: BLE001 - a broken external plugin is isolated
                continue
            if isinstance(package, EnvironmentPackage):
                self._packages[name] = package

    def get(self, name: str) -> EnvironmentPackage:
        self._register_builtins()
        clean = str(name).strip()
        if clean in self._packages:
            return self._packages[clean]
        factory = self._factories.get(clean)
        if factory is not None:
            package = factory()
            if not isinstance(package, EnvironmentPackage):
                raise TypeError(f"plugin {clean!r} factory did not return EnvironmentPackage")
            self._packages[clean] = package
            return package
        self._load_external()
        if clean in self._packages:
            return self._packages[clean]
        raise KeyError(
            f"unknown environment plugin {name!r}; available: {self.list_names()}"
        )

    def list_names(self) -> tuple[str, ...]:
        self._register_builtins()
        return tuple(sorted({*self._factories, *self._packages}))

    def all_opponent_names(self) -> Mapping[str, tuple[str, ...]]:
        result: dict[str, tuple[str, ...]] = {}
        for name in self.list_names():
            try:
                package = self.get(name)
            except Exception:  # noqa: BLE001 - skip a broken optional plugin
                continue
            result[name] = tuple(package.opponents)
        return result

    def opponent_names(self, name: str) -> tuple[str, ...]:
        package = self.get(name)
        return tuple(package.opponents)


default_registry = PluginRegistry()


__all__ = ["PluginRegistry", "default_registry"]
