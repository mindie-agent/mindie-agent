# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public extension declarations and one-shot discovery.

[Role]
  Let an installed wheel or a local workspace directory declare providers that
  reuse the existing operator, native-call, graph, model, service, profile and
  comparison modules.  A request receives one immutable context; no process
  global active registry is created.

[Invariants]
  * A workspace source is one ``mindie_ext.py`` file (or that file's path).
  * An installed source is a ``mindie_agent.sim.extensions`` entry point selected by
    distribution name, or an explicitly supplied entry point.
  * Extension ID, provider key, default-provider and profile-ID collisions are
    errors.  Resolution never depends on load order: one provider is
    unambiguous, an explicit default wins, and several unnamed providers are
    an ambiguity error that requires a name (or ``provider="core"``).
  * The fingerprint covers declaration versions, source code digests and user
    profile content so a cache key can separate incompatible environments.
  * A workspace's sibling modules are scoped to that import: top-level sibling
    imports remain valid for the loaded provider functions, while a second
    workspace cannot inherit the first workspace's ``sys.modules`` entries.
  * Loading executes ordinary trusted local code.  It does not sandbox, sign,
    hash-admit or silently fall back to a different provider.

[Timeouts & Locks]
  Bounded local module/metadata reads under 50 MiB.  No network, device context,
  subprocess, sleep or lock is used.

[Side-Effect Policy]
  Imports the explicit sources and may create Python bytecode caches beside a
  workspace module, as ordinary imports do.  No persistent registry is written.
"""
from __future__ import annotations

import os
import sys
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from hashlib import sha256
from importlib import metadata
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, SourceFileLoader
from importlib.util import module_from_spec
from os import PathLike
from pathlib import Path
from threading import RLock
from types import CodeType, MappingProxyType, ModuleType, TracebackType
from typing import (
    TYPE_CHECKING,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
    runtime_checkable,
)

from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.schema.json_wire import PlainJsonValue

from .errors import ExtensionError
from .values import (
    DeclarationValue,
    FrozenMapping,
    digest,
    digest_bytes,
    frozen_mapping,
    json_value,
    text,
)
from .values import (
    name as value_name,
)

if TYPE_CHECKING:
    from typing_extensions import TypeIs

INTERFACE_VERSION = "mindie-sim-extension/1"
ENTRY_POINT_GROUP = 'mindie_agent.sim.extensions'
WORKSPACE_MODULE = "mindie_ext.py"
CORE_PROVIDER = "core"
CAPABILITIES = frozenset({
    "operator", "native", "graph", "model", "step", "service",
    "profile", "compare", "hardware", "profile_loader",
})
RESERVED_PROVIDER_NAMES = frozenset({CORE_PROVIDER})
_MAX_SOURCE_BYTES = 50 * 1024 ** 2
_WORKSPACE_IMPORT_LOCK = RLock()


class ExtensionNotLoaded(ExtensionError):
    """An extension ID was requested outside its loaded context."""

    error_code = "extension_id_not_loaded"

    def __init__(self, extension_id: str):
        self.extension_id = extension_id
        super().__init__(f"{self.error_code}:{extension_id}")

    def to_dict(self) -> dict[str, str]:
        return {"error_code": self.error_code, "extension_id": self.extension_id, "error": str(self)}


def _entry_point(value: metadata.EntryPoint | str) -> metadata.EntryPoint:
    if isinstance(value, metadata.EntryPoint):
        return value
    rendered = str(value)
    if not rendered or ":" not in rendered:
        raise ExtensionError("extension_entry_point_requires_module_colon_factory")
    module, factory = rendered.split(":", 1)
    if not module or not factory:
        raise ExtensionError("extension_entry_point_requires_module_colon_factory")
    return metadata.EntryPoint(
        name=factory.rsplit(".", 1)[-1], value=rendered, group=ENTRY_POINT_GROUP)


_Source = TypeVar("_Source", bound=str | PathLike[str] | metadata.EntryPoint)


@runtime_checkable
class _DescribedSource(Protocol):
    @property
    def describe(self) -> Hashable: ...


def _is_single_source(value: _Source | Iterable[_Source]) -> TypeIs[_Source]:
    return isinstance(value, (str, Path, Mapping, metadata.EntryPoint, _DescribedSource))


def _sources(value: _Source | Iterable[_Source] | None) -> tuple[_Source, ...]:
    if value is None:
        return ()
    if _is_single_source(value):
        return (value,)
    return tuple(value)


def _source_digest(path: str | Path | None) -> str:
    if not path:
        raise ExtensionError("extension_installed_code_path_missing")
    candidate = Path(path)
    try:
        if not candidate.is_file():
            raise ExtensionError(f"extension_installed_code_not_regular_file:{candidate}")
        with candidate.open("rb") as source:
            payload = source.read(_MAX_SOURCE_BYTES + 1)
    except TimeoutError:
        raise
    except OSError as exc:
        raise ExtensionError(f"extension_installed_code_read_failed:{candidate}") from exc
    if not payload or len(payload) > _MAX_SOURCE_BYTES:
        raise ExtensionError(f"extension_installed_code_size_invalid:{candidate}")
    return digest_bytes(payload)


class ProviderFactory(Protocol):
    """A callable whose arguments and result are determined by its capability."""

    @property
    def __call__(self) -> Hashable: ...


def _is_factory(value: ProviderFactory | DeclarationValue) -> TypeGuard[ProviderFactory]:
    return callable(value)


class _ProviderDeclaration(TypedDict, total=False):
    capability: str
    name: str
    factory: ProviderFactory
    purpose: str
    version: str
    default: bool
    description: str
    metadata: DeclarationValue


_EMPTY_DETAILS: FrozenMapping = MappingProxyType({})


def _empty_details() -> FrozenMapping:
    return _EMPTY_DETAILS


@dataclass(frozen=True)
class _ProviderFields:
    capability: str
    name: str
    factory: ProviderFactory
    purpose: str = "report"
    version: str = ""
    default: bool = False
    description: str = ""
    metadata: FrozenMapping = field(default_factory=_empty_details)


@dataclass(frozen=True, init=False)
class Provider(_ProviderFields):
    """One named implementation of an existing public capability."""

    def __init__(
        self, capability: DeclarationValue, name: DeclarationValue, factory: ProviderFactory | DeclarationValue,
        purpose: str = "report", version: str = "", default: bool = False,
        description: str = "", metadata: DeclarationValue = _EMPTY_DETAILS,
    ) -> None:
        capability = text(capability, "extension_provider_capability_invalid")
        if capability not in CAPABILITIES:
            raise ExtensionError("extension_provider_capability_unknown:" + capability)
        name = value_name(name, "extension_provider_name_invalid")
        if name in RESERVED_PROVIDER_NAMES:
            raise ExtensionError("extension_provider_name_reserved:" + name)
        if not _is_factory(factory):
            raise ExtensionError("extension_provider_factory_not_callable:" + capability + ":" + name)
        if purpose not in {"report", "builder"}:
            raise ExtensionError("extension_provider_purpose_invalid:" + capability + ":" + name)
        if not isinstance(default, bool):
            raise ExtensionError("extension_provider_default_requires_bool")
        if not isinstance(version, str) or not isinstance(description, str):
            raise ExtensionError("extension_provider_metadata_requires_string")
        _ProviderFields.__init__(
            self, capability, name, factory, purpose, version, default, description,
            frozen_mapping(metadata, "extension_provider_metadata_invalid"),
        )

    def _binds_cann_api(self, api: str) -> bool:
        match self.metadata:
            case {symbols.CANN_API_KEY: declared_api}:
                return declared_api == api
        return False

    def to_dict(self) -> dict[str, PlainJsonValue]:
        return {
            "capability": self.capability, "name": self.name,
            "purpose": self.purpose,
            "version": self.version, "default": self.default,
            "description": self.description,
            "metadata": json_value(self.metadata, "extension_provider_metadata_invalid"),
        }

    @classmethod
    def from_value(cls, value: Provider | _ProviderDeclaration, reason: str) -> Provider:
        if isinstance(value, Provider):
            return value
        if not isinstance(value, Mapping):
            raise ExtensionError(reason)
        allowed = {"capability", "name", "factory", "purpose", "version",
                   "default", "description", "metadata"}
        unknown = set(value) - allowed
        if unknown:
            raise ExtensionError(reason + ":unknown_fields:" + ",".join(sorted(unknown)))
        return cls(
            capability=value.get("capability"),
            name=value.get("name"),
            factory=value.get("factory"),
            purpose=value.get("purpose", "report"),
            version=value.get("version", ""),
            default=value.get("default", False),
            description=value.get("description", ""),
            metadata=value.get("metadata", {}),
        )


class _ExtensionDeclaration(TypedDict, total=False):
    id: str
    version: str
    interface: str
    interface_version: str
    requires: Sequence[str]
    providers: Sequence[Provider | _ProviderDeclaration]
    metadata: DeclarationValue


@dataclass(frozen=True)
class _ExtensionFields:
    id: str
    version: str
    providers: tuple[Provider, ...] = ()
    requires: tuple[str, ...] = ()
    interface: str = INTERFACE_VERSION
    metadata: FrozenMapping = field(default_factory=_empty_details)
    source_kind: str = ""
    source: str = ""
    code_sha256: str = ""


def _provider_key(provider: Provider) -> tuple[str, str]:
    return provider.capability, provider.name


@dataclass(frozen=True, init=False)
class Extension(_ExtensionFields):
    """One extension declaration, optionally filled with discovery provenance."""

    def __init__(
        self, id: DeclarationValue, version: DeclarationValue,
        providers: Iterable[Provider | _ProviderDeclaration] = (), requires: Iterable[str] = (),
        interface: str = INTERFACE_VERSION, metadata: DeclarationValue = _EMPTY_DETAILS,
        source_kind: str = "", source: str = "", code_sha256: str = "",
    ) -> None:
        id = value_name(id, "extension_id_invalid")
        version = text(version, "extension_version_invalid")
        if interface != INTERFACE_VERSION:
            raise ExtensionError(
                "extension_interface_incompatible:" + id + ":" + str(interface))
        provider_values = tuple(Provider.from_value(
            item, "extension_provider_invalid:" + id) for item in providers)
        keys = [_provider_key(item) for item in provider_values]
        duplicate = sorted({key for key in keys if keys.count(key) > 1})
        if duplicate:
            raise ExtensionError("extension_provider_duplicate:"
                                 + id + ":" + repr(duplicate[0]))
        dependencies = tuple(text(item, "extension_require_invalid:" + id)
                             for item in requires)
        if len(set(dependencies)) != len(dependencies):
            raise ExtensionError("extension_require_duplicate:" + id)
        if id in dependencies:
            raise ExtensionError("extension_self_dependency:" + id)
        if source_kind not in {"", "workspace", "entry_point"}:
            raise ExtensionError("extension_source_kind_invalid:" + source_kind)
        if not isinstance(source, str):
            raise ExtensionError("extension_source_requires_string")
        checksum = code_sha256 or ""
        if checksum and (len(checksum) != 64
                         or any(ch not in "0123456789abcdef" for ch in checksum)):
            raise ExtensionError("extension_code_digest_invalid:" + id)
        _ExtensionFields.__init__(
            self, id, version, tuple(sorted(provider_values, key=_provider_key)), dependencies,
            interface, frozen_mapping(metadata, "extension_metadata_invalid:" + id),
            source_kind, source, code_sha256,
        )

    def to_dict(self) -> dict[str, PlainJsonValue]:
        return {
            "id": self.id, "version": self.version, "interface": self.interface,
            "requires": list(self.requires),
            "providers": [item.to_dict() for item in self.providers],
            "metadata": json_value(self.metadata, "extension_metadata_invalid:" + self.id),
            "source_kind": self.source_kind, "source": self.source,
            "code_sha256": self.code_sha256,
        }

    @classmethod
    def from_mapping(cls, value: _ExtensionDeclaration) -> Extension:
        allowed = {"id", "version", "interface", "interface_version", "requires",
                   "providers", "metadata"}
        unknown = set(value) - allowed
        if unknown:
            raise ExtensionError("extension_declaration_unknown_fields:"
                                 + ",".join(sorted(unknown)))
        interface = value.get("interface", value.get("interface_version",
                                                      INTERFACE_VERSION))
        if "interface" in value and "interface_version" in value \
                and value["interface"] != value["interface_version"]:
            raise ExtensionError("extension_interface_declarations_conflict")
        providers = value.get("providers", ())
        if not isinstance(providers, (list, tuple)):
            raise ExtensionError("extension_providers_require_sequence")
        return cls(
            id=value.get("id"), version=value.get("version"),
            providers=tuple(providers), requires=tuple(value.get("requires", ())),
            interface=interface, metadata=value.get("metadata", {}),
        )


@runtime_checkable
class _ConstantDeclaration(Protocol):
    @property
    def EXTENSION(self) -> _Declaration: ...


@runtime_checkable
class _ExtensionMember(Protocol):
    @property
    def extension(self) -> _Declaration: ...


@runtime_checkable
class _FileSource(Protocol):
    @property
    def __file__(self) -> str | Path | None: ...


@runtime_checkable
class _ModuleMember(Protocol):
    __module__: str


_Declaration: TypeAlias = (
    Extension | _ExtensionDeclaration | ModuleType | _ConstantDeclaration | _ExtensionMember
    | Callable[[], "_Declaration"]
)


def _is_declaration_mapping(value: _Declaration | Iterable[_Declaration]) -> TypeGuard[_ExtensionDeclaration]:
    return isinstance(value, Mapping)


def _is_declaration_factory(value: _Declaration) -> TypeGuard[Callable[[], _Declaration]]:
    return callable(value)


def _has_constant(value: _Declaration) -> TypeGuard[_ConstantDeclaration]:
    return isinstance(value, _ConstantDeclaration)


def _has_extension_member(value: _Declaration) -> TypeGuard[_ExtensionMember]:
    return isinstance(value, _ExtensionMember)


def _call_declaration(factory: _Declaration, source: str) -> Extension:
    try:
        extension = factory() if _is_declaration_factory(factory) else factory
    except TypeError as exc:
        raise ExtensionError(
            "extension_factory_failed:" + source + ":" + str(exc)) from exc
    return _declaration(extension, source)


def _module_has_constant(module: ModuleType | None) -> bool:
    match module:
        case ModuleType(EXTENSION=_):
            return True
    return False


def _declaration(value: _Declaration, source: str) -> Extension:
    if isinstance(value, Extension):
        return value
    if _is_declaration_mapping(value):
        return Extension.from_mapping(value)
    if isinstance(value, ModuleType):
        if _module_has_constant(value):
            declaration: _Declaration = value.EXTENSION
            return _declaration(declaration, source)
        match value:
            case ModuleType(extension=_):
                factory: _Declaration = value.extension
                return _call_declaration(factory, source)
    if _has_constant(value):
        return _declaration(value.EXTENSION, source)
    if _has_extension_member(value):
        return _call_declaration(value.extension, source)
    if _is_declaration_factory(value):
        return _call_declaration(value, source)
    raise ExtensionError("extension_declaration_invalid:" + source)


def _has_source_file(value: _Declaration | None) -> TypeGuard[_FileSource]:
    return isinstance(value, _FileSource)


def _has_module_name(value: _Declaration) -> TypeGuard[_ModuleMember]:
    return isinstance(value, _ModuleMember)


def _workspace_module_file(module: _Declaration | None, root: Path) -> bool:
    filename: str | Path | None
    match module:
        case ModuleType(__file__=filename):
            pass
        case ModuleType():
            return False
        case _:
            if not _has_source_file(module):
                return False
            filename = module.__file__
    if not filename:
        return False
    try:
        return Path(filename).resolve().is_relative_to(root)
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise ExtensionError(f"extension_workspace_module_path_invalid:{filename}") from exc


def _workspace_snapshot(root: Path) -> dict[str, bytes]:
    """Read one bounded source snapshot used for both identity and execution."""
    snapshot: dict[str, bytes] = {}
    total = 0
    files = sorted(
        path for path in root.rglob("*.py")
        if "__pycache__" not in path.parts and path.is_file())
    for path in files:
        data = path.read_bytes()
        total += len(data)
        if total > _MAX_SOURCE_BYTES:
            raise ExtensionError(
                "extension_workspace_source_tree_exceeds_50_mib:" + str(root))
        snapshot[path.relative_to(root).as_posix()] = data
    return snapshot


def _snapshot_digest(snapshot: Mapping[str, bytes]) -> str:
    digest_value = sha256()
    for relative in sorted(snapshot):
        data = snapshot[relative]
        encoded = relative.encode("utf-8")
        digest_value.update(len(encoded).to_bytes(4, "big"))
        digest_value.update(encoded)
        digest_value.update(len(data).to_bytes(8, "big"))
        digest_value.update(data)
    return digest_value.hexdigest()


class _SnapshotLoader(SourceFileLoader):
    """Execute the captured source with the standard source loader."""

    def __init__(self, fullname: str, origin: Path, data: bytes, *, is_package: bool):
        super().__init__(fullname, str(origin))
        self.fullname = fullname
        self.origin = origin
        self.data = data
        self.package = is_package

    def get_code(self, fullname: str) -> CodeType:
        return compile(self.data, str(self.origin), "exec")

    def exec_module(self, module: ModuleType) -> None:
        module.__file__ = str(self.origin)
        module.__loader__ = self
        if self.package:
            module.__package__ = self.name
            module.__path__ = [str(self.origin.parent)]
        else:
            module.__package__ = self.name.rpartition(".")[0]
        super().exec_module(module)

class _SnapshotFinder(MetaPathFinder):
    def __init__(self, root: Path, snapshot: Mapping[str, bytes]):
        self.root = root
        self.snapshot = snapshot

    def find_spec(
        self, fullname: str, path: Sequence[str] | None = None, target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        relative = fullname.replace(".", "/")
        for candidate, is_package in ((relative + ".py", False),
                                      (relative + "/__init__.py", True)):
            data = self.snapshot.get(candidate)
            if data is None:
                continue
            origin = self.root / candidate
            spec = ModuleSpec(
                fullname, _SnapshotLoader(fullname, origin, data, is_package=is_package),
                origin=str(origin), is_package=is_package,
            )
            if is_package:
                spec.submodule_search_locations = [str(origin.parent)]
            return spec
        return None


def _snapshot_names(snapshot: Mapping[str, bytes]) -> tuple[str, ...]:
    names = set()
    for relative in snapshot:
        parts = relative.split("/")
        module_parts = list(parts)
        if module_parts[-1] == "__init__.py":
            module_parts = module_parts[:-1]
        else:
            module_parts[-1] = module_parts[-1][:-3]
        for end in range(1, len(module_parts) + 1):
            candidate = module_parts[:end]
            if all(part.isidentifier() for part in candidate):
                names.add(".".join(candidate))
    return tuple(sorted(names))


def _import_workspace_module(path: Path) -> tuple[ModuleType, str]:
    with _WORKSPACE_IMPORT_LOCK:
        root = path.parent.resolve()
        snapshot = _workspace_snapshot(root)
        module_name = "_mindie_ext_" + digest(
            str(path.resolve()), "extension_module_identity")[:16]
        entry = path.resolve().relative_to(root).as_posix()
        if entry not in snapshot:
            raise ExtensionError(
                "extension_workspace_entry_missing_from_snapshot:" + str(path))
        loader = _SnapshotLoader(module_name, path, snapshot[entry], is_package=False)
        spec = ModuleSpec(module_name, loader, is_package=False)
        module = module_from_spec(spec)
        parent = str(root)
        original_path = list(sys.path)
        original_meta = list(sys.meta_path)
        workspace_modules = {
            name for name, current in list(sys.modules.items())
            if name != module_name and _workspace_module_file(current, root)
        }
        displaced = {
            name: sys.modules[name] for name in _snapshot_names(snapshot)
            if sys.modules.get(name) is not None and name not in workspace_modules
        }
        for name in workspace_modules.union(displaced):
            sys.modules.pop(name, None)
        sys.modules[module_name] = module
        sys.path.insert(0, parent)
        sys.meta_path.insert(0, _SnapshotFinder(root, snapshot))
        try:
            loader.exec_module(module)
        except TimeoutError:
            sys.modules.pop(module_name, None)
            raise
        except ExtensionError:
            sys.modules.pop(module_name, None)
            raise
        except Exception as exc:
            sys.modules.pop(module_name, None)
            raise ExtensionError(
                "extension_workspace_import_failed:" + str(path) + ":"
                + str(exc)) from exc
        finally:
            sys.path[:] = original_path
            sys.meta_path[:] = original_meta
            try:
                for name, current in list(sys.modules.items()):
                    if name != module_name and _workspace_module_file(current, root):
                        sys.modules.pop(name, None)
            finally:
                for name, current in displaced.items():
                    sys.modules.setdefault(name, current)
        return module, _snapshot_digest(snapshot)


def _workspace(path: str | PathLike[str]) -> Extension:
    candidate = Path(path).expanduser()
    if candidate.is_dir():
        candidate = candidate / WORKSPACE_MODULE
    if not candidate.is_file() or candidate.suffix != ".py":
        raise ExtensionError("extension_workspace_requires_mindie_ext_py:" + str(path))
    module, code_sha256 = _import_workspace_module(candidate)
    declaration = _declaration(module, str(candidate))
    return replace(declaration, source_kind="workspace",
                   source=str(candidate.resolve()), code_sha256=code_sha256)


def _loaded_digest(value: _Declaration, entry_point: metadata.EntryPoint) -> str:
    if _has_source_file(value):
        return _source_digest(value.__file__)
    module = sys.modules.get(value.__module__ if _has_module_name(value) else "")
    if module is None:
        module = sys.modules.get(entry_point.module)
    return _source_digest(module.__file__ if _has_source_file(module) else None)

def _installed(value: metadata.EntryPoint | str, *, package: str = "") -> Extension:
    entry_point = _entry_point(value)
    try:
        loaded: _Declaration = entry_point.load()
    except TimeoutError:
        raise
    except ExtensionError:
        raise
    except Exception as exc:
        raise ExtensionError(
            "extension_entry_point_load_failed:" + entry_point.value + ":" + str(exc)
        ) from exc
    code_sha256 = _loaded_digest(loaded, entry_point)
    declaration = _declaration(loaded, entry_point.value)
    distribution = entry_point.dist
    provenance = entry_point.group + ":" + entry_point.name + "=" + entry_point.value
    if distribution is not None:
        provenance += "@" + str(distribution.name) + "==" + str(distribution.version)
    elif package:
        provenance += "@" + package
    return replace(declaration, source_kind="entry_point", source=provenance,
                   code_sha256=code_sha256)


def _entry_point_key(entry_point: metadata.EntryPoint) -> tuple[str, str]:
    return entry_point.name, entry_point.value


def _provider_name(provider: Provider) -> str:
    return provider.name


def _path_key(path: str | PathLike[str]) -> str:
    return os.fspath(path)


def _package(name: str) -> tuple[Extension, ...]:
    try:
        distribution = metadata.distribution(name)
    except metadata.PackageNotFoundError as exc:
        raise ExtensionError("extension_package_not_installed:" + name) from exc
    entry_points = sorted(
        (item for item in distribution.entry_points
         if item.group == ENTRY_POINT_GROUP),
        key=_entry_point_key,
    )
    if not entry_points:
        raise ExtensionError("extension_package_has_no_entry_points:" + name)
    return tuple(_installed(item, package=name) for item in entry_points)


def _default_conflicts(extensions: Sequence[Extension]) -> None:
    defaults: dict[str, list[str]] = {}
    for extension in extensions:
        for provider in extension.providers:
            if provider.default:
                defaults.setdefault(provider.capability, []).append(
                    extension.id + ":" + provider.name)
    conflicts = {capability: sorted(values) for capability, values
                 in defaults.items() if len(values) > 1}
    if conflicts:
        capability = sorted(conflicts)[0]
        raise ExtensionError("extension_default_provider_ambiguous:"
                             + capability + ":" + ",".join(conflicts[capability]))


def _extension_id(extension: Extension) -> str:
    return extension.id


def _fingerprint(extensions: Sequence[Extension]) -> str:
    payload: dict[str, PlainJsonValue] = {
        "interface": INTERFACE_VERSION,
        "extensions": [item.to_dict() for item in sorted(extensions, key=_extension_id)],
    }
    return "sha256:" + digest(payload, "extension_fingerprint")


_EMPTY_PROVIDERS: Mapping[tuple[str, str], Provider] = MappingProxyType({})


def _empty_providers() -> Mapping[tuple[str, str], Provider]:
    return _EMPTY_PROVIDERS


@dataclass(frozen=True, slots=True)
class _ExtensionContextFields:
    extensions: tuple[Extension, ...] = ()
    providers: Mapping[tuple[str, str], Provider] = field(default_factory=_empty_providers)
    fingerprint: str = ""


@dataclass(frozen=True, slots=True, init=False)
class ExtensionContext(_ExtensionContextFields):
    """An immutable, request-scoped set of extensions, providers and profiles."""

    def __init__(
        self, extensions: tuple[Extension, ...] = (),
        providers: Mapping[tuple[str, str], Provider] = _EMPTY_PROVIDERS,
        fingerprint: str = "",
    ) -> None:
        extensions = tuple(sorted(extensions, key=_extension_id))
        for extension in extensions:
            if not isinstance(extension, Extension):
                raise ExtensionError("extension_context_requires_extension_records")
        provider_snapshot = dict(providers)
        for key, provider in provider_snapshot.items():
            if (not isinstance(key, tuple) or len(key) != 2
                    or not isinstance(provider, Provider)
                    or key != (provider.capability, provider.name)):
                raise ExtensionError("extension_context_provider_key_invalid")
        fingerprint = fingerprint or _fingerprint(extensions)
        if not isinstance(fingerprint, str) or not fingerprint.startswith("sha256:"):
            raise ExtensionError("extension_context_fingerprint_invalid")
        _default_conflicts(extensions)
        _ExtensionContextFields.__init__(self, extensions, MappingProxyType(provider_snapshot), fingerprint)

    def __enter__(self) -> ExtensionContext:
        return self

    def __exit__(self, *_: type[BaseException] | BaseException | TracebackType | None) -> None:
        return None

    def extension(self, extension_id: str) -> Extension:
        for extension in self.extensions:
            if extension.id == extension_id:
                return extension
        raise ExtensionNotLoaded(extension_id)

    def provider(self, capability: str, name: str | None = None) -> Provider:
        if capability not in CAPABILITIES:
            raise ExtensionError("extension_provider_capability_unknown:"
                                 + str(capability))
        if name is not None:
            name = value_name(name, "extension_provider_name_invalid")
            selected = self.providers.get((capability, name))
            if selected is None:
                raise ExtensionError("extension_provider_missing:"
                                     + capability + ":" + name)
            return selected
        candidates = self.providers_for(capability)
        if not candidates:
            raise ExtensionError("extension_provider_missing:" + capability)
        if len(candidates) > 1:
            raise ExtensionError("extension_provider_ambiguous:" + capability + ":"
                                 + ",".join(item.name for item in candidates))
        return candidates[0]

    def providers_for(self, capability: str) -> tuple[Provider, ...]:
        if capability not in CAPABILITIES:
            raise ExtensionError("extension_provider_capability_unknown:"
                                 + str(capability))
        return tuple(sorted(
            (item for item in self.providers.values()
             if item.capability == capability), key=_provider_name))

    def default_provider(self, capability: str) -> Provider | None:
        candidates = tuple(item for item in self.providers_for(capability)
                           if item.default)
        if len(candidates) > 1:
            raise ExtensionError("extension_default_provider_ambiguous:"
                                 + capability + ":"
                                 + ",".join(item.name for item in candidates))
        return candidates[0] if candidates else None

    def select(self, capability: str) -> Provider | None:
        """Resolve the unambiguous provider for an unqualified request.

        One provider is unambiguous even without ``default=True``.  An explicit
        default wins when several providers exist.  Several providers without a
        default require the caller to name one; load order never decides.
        """
        return self._select_provider(capability, self.providers_for(capability))

    def select_native_call(self, api: str, name: str | None = None) -> Provider | None:
        """Admit native providers and operator builders bound to this CANN API."""
        native = self.providers_for("native")
        names = {provider.name for provider in native}
        candidates = (*native, *(
            provider for provider in self.providers_for("operator")
            if provider.purpose == "builder" and provider._binds_cann_api(api)
            and provider.name not in names
        ))
        if name is None:
            return self._select_provider("native", candidates)
        for provider in candidates:
            if provider.name == name:
                return provider
        raise ExtensionError("extension_provider_missing:native:" + name)

    @staticmethod
    def _select_provider(capability: str, providers: tuple[Provider, ...]) -> Provider | None:
        if not providers:
            return None
        defaults = tuple(item for item in providers if item.default)
        if len(defaults) > 1:
            raise ExtensionError("extension_default_provider_ambiguous:"
                                 + capability + ":"
                                 + ",".join(item.name for item in defaults))
        if defaults:
            return defaults[0]
        if len(providers) == 1:
            return providers[0]
        raise ExtensionError("extension_provider_ambiguous:" + capability + ":"
                             + ",".join(item.name for item in providers))


    def scoped_fingerprint(self, *, capabilities: Sequence[str] = ()) -> str:
        """Fingerprint only the capabilities/profiles that affect a request.

        This keeps an unrelated loaded extension from invalidating a cache
        comparison while covering the selected code, its declared ``requires``
        dependency closure (including data-only extensions) and parameters.
        """
        capabilities = tuple(sorted(set(capabilities)))
        if not capabilities:
            return self.fingerprint
        for capability in capabilities:
            if capability not in CAPABILITIES:
                raise ExtensionError("extension_provider_capability_unknown:"
                                     + str(capability))
        by_id = {extension.id: extension for extension in self.extensions}
        selected_ids: set[str] = set()

        def include(extension: Extension) -> None:
            if extension.id in selected_ids:
                return
            selected_ids.add(extension.id)
            for dependency in extension.requires:
                dependency_extension = by_id.get(dependency)
                if dependency_extension is not None:
                    include(dependency_extension)

        for extension in self.extensions:
            if any(provider.capability in capabilities
                   for provider in extension.providers):
                include(extension)
        selected: list[PlainJsonValue] = []
        for extension in sorted(
                (by_id[identifier] for identifier in selected_ids),
                key=_extension_id):
            record = extension.to_dict()
            # The selected capability's providers are the implementation under
            # test; a data dependency contributes its metadata/version even
            # when it declares no providers.
            if any(provider.capability in capabilities
                   for provider in extension.providers):
                record["providers"] = [
                    provider.to_dict() for provider in extension.providers
                    if provider.capability in capabilities]
            selected.append(record)
        payload: dict[str, PlainJsonValue] = {
            "interface": INTERFACE_VERSION, "extensions": selected,
        }
        return "sha256:" + digest(payload, "extension_scoped_fingerprint")

    def cache_key(self, *parts: DeclarationValue, capabilities: Sequence[str] = ()) -> str:
        scope = self.scoped_fingerprint(
            capabilities=capabilities)
        payload: dict[str, PlainJsonValue] = {"scope": scope,
                   "parts": json_value(parts, "extension_cache_key_invalid")}
        return "mindie-ext:" + digest(payload, "extension_cache_key")

    def describe(self, extension_id: str | None = None) -> dict[str, PlainJsonValue]:
        selected = self.extensions if extension_id is None else (self.extension(extension_id),)
        return {
            "schema": "mindie-sim.extensions/1",
            "interface_version": INTERFACE_VERSION,
            "fingerprint": self.fingerprint,
            "extensions": [item.to_dict() for item in selected],
        }

    def __len__(self) -> int:
        return len(self.extensions)


def _is_inline_declaration(
    value: Extension | _ExtensionDeclaration | Iterable[_Declaration],
) -> TypeIs[Extension | _ExtensionDeclaration]:
    return isinstance(value, (Extension, Mapping))


def _inline_declarations(
    value: Extension | _ExtensionDeclaration | Iterable[_Declaration],
) -> tuple[_Declaration, ...]:
    return (value,) if _is_inline_declaration(value) else tuple(value)


def load_extensions(
    *,
    paths: str | PathLike[str] | Iterable[str | PathLike[str]] | None = (),
    packages: str | Iterable[str] | None = (),
    entry_points: str | metadata.EntryPoint | Iterable[str | metadata.EntryPoint] | None = (),
    extensions: Extension | _ExtensionDeclaration | Iterable[_Declaration] | None = (),
    discover_installed: bool = False,
) -> ExtensionContext:
    """Discover, validate and freeze one request's extension environment.

    ``paths`` accepts workspace directories (or an explicit ``mindie_ext.py``).
    ``packages`` accepts installed distribution names with entry points in
    ``mindie_agent.sim.extensions``.  ``entry_points`` accepts explicit entry-point
    objects or ``module:factory`` strings.  ``extensions`` accepts explicit
    in-memory ``Extension`` declarations (such as Layer-2 bindings returned by
    ``bind_kernel_implementation``).  All sources are loaded once; callers
    hold the returned immutable context for the whole request.
    """
    if not isinstance(discover_installed, bool):
        raise ExtensionError("extension_discover_installed_requires_bool")
    loaded: list[Extension] = []
    for path in sorted(_sources(paths), key=_path_key):
        loaded.append(_workspace(path))
    for package in sorted(_sources(packages), key=str):
        loaded.extend(_package(str(package)))
    explicit: tuple[str | metadata.EntryPoint, ...] = _sources(entry_points)
    if explicit:
        loaded.extend(_installed(item) for item in explicit)
    if extensions:
        raw_exts = _inline_declarations(extensions)
        loaded.extend(_declaration(item, "inline") for item in raw_exts)
    if discover_installed:
        discovered = sorted(metadata.entry_points(group=ENTRY_POINT_GROUP),
                            key=_entry_point_key)
        loaded.extend(_installed(item) for item in discovered)

    by_id: dict[str, Extension] = {}
    for extension in loaded:
        existing = by_id.get(extension.id)
        if existing is not None:
            raise ExtensionError("extension_id_duplicate:" + extension.id + ":"
                                 + existing.source + ":" + extension.source)
        by_id[extension.id] = extension
    for extension in by_id.values():
        missing = [item for item in extension.requires if item not in by_id]
        if missing:
            raise ExtensionError("extension_dependency_missing:" + extension.id
                                 + ":" + ",".join(missing))

    providers: dict[tuple[str, str], Provider] = {}
    provider_owner: dict[tuple[str, str], str] = {}
    for extension in sorted(by_id.values(), key=_extension_id):
        for provider in extension.providers:
            key = provider.capability, provider.name
            if key in providers:
                raise ExtensionError(
                    "extension_provider_duplicate:" + key[0] + ":" + key[1] + ":"
                    + provider_owner[key] + ":" + extension.id)
            providers[key] = provider
            provider_owner[key] = extension.id
    _default_conflicts(tuple(by_id.values()))

    declarations = tuple(sorted(by_id.values(), key=_extension_id))
    return ExtensionContext(
        extensions=declarations, providers=providers,
        fingerprint=_fingerprint(declarations),
    )
