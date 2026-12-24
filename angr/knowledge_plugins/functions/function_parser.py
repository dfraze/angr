# pylint:disable=no-member,raise-missing-from,protected-access
from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import TYPE_CHECKING, cast

import angr
from angr.calling_conventions import CC_NAMES, SimCC, SimCCUsercall
from angr.enums import Flavors
from angr.protos import function_pb2
from angr.rustylib.function_core import FunctionCore, SpillTable, encode_functions
from angr.rustylib.function_graph import FunctionGraph  # pylint:disable=import-error,no-name-in-module
from angr.sim_type import SimType, SimTypeFunction
from angr.utils.types import make_type_reference, type_collections_for_lib

if TYPE_CHECKING:
    from .function import PrototypeSource

l = logging.getLogger(name=__name__)

# Function.info is tiny and highly repetitive (e.g. {"bp_as_gpr": true}); memoize its decoding across loads.
# Only flat dicts of immutable values are cached, so a shallow copy fully isolates each Function's info.
_INFO_SCALARS = (str, int, float, bool, type(None))
_INFO_CACHE_MAX = 256
_info_cache: dict[bytes, dict] = {}


@lru_cache(maxsize=_INFO_CACHE_MAX)
def _boolean_info(key: str, value: bool) -> bytes:
    """Most CFGFast records carry a single flag, e.g. uses_x87_stack."""
    return json.dumps({key: value}).encode()


@lru_cache(maxsize=4)
def _x86_info(bp: bool, x87: bool) -> bytes:
    return json.dumps({"bp_as_gpr": bp, "uses_x87_stack": x87}).encode()


def _encode_info(info) -> bytes:
    if not info:
        return b""
    if len(info) == 1:
        ((key, value),) = info.items()
        if isinstance(value, bool) and isinstance(key, str):
            return _boolean_info(key, value)
    elif len(info) == 2 and tuple(info) == ("bp_as_gpr", "uses_x87_stack"):
        bp, x87 = info.values()
        if isinstance(bp, bool) and isinstance(x87, bool):
            return _x86_info(bp, x87)
    return json.dumps(info).encode()


def _decode_info(raw: bytes) -> dict:
    cached = _info_cache.get(raw)
    if cached is not None:
        return cached.copy()
    data = json.loads(raw.decode("utf-8"))
    if (
        isinstance(data, dict)
        and len(_info_cache) < _INFO_CACHE_MAX
        and all(isinstance(v, _INFO_SCALARS) for v in data.values())
    ):
        _info_cache[raw] = data.copy()
    return data


_prototype_sources: dict[int, PrototypeSource] = {}


def _prototype_source(value: int) -> PrototypeSource:
    source = _prototype_sources.get(value)
    if source is None:
        source = angr.knowledge_plugins.functions.PrototypeSource(value)
        _prototype_sources[value] = source
    return source


class CallingConventionSerializer:
    """
    Serialize/deserialize SimCC classes.
    """

    @staticmethod
    def to_json(cc: SimCC) -> dict:
        if isinstance(cc, SimCCUsercall):
            return {
                "t": "SimCCUsercall",
                # TODO: Deserialize the rest of the fields
            }
        if cc.x87_args:
            return {"t": cc.__class__.__name__, "x87_args": cc.x87_args}
        return {"t": cc.__class__.__name__}

    @staticmethod
    def from_json(data: dict, arch) -> SimCC | None:
        cc_type = data.get("t")
        if cc_type == "SimCCUsercall":
            return SimCCUsercall(arch, [], None)  # TODO: Deserialize the rest of the fields
        if cc_type not in CC_NAMES:
            l.warning("Unknown calling convention type %s", cc_type)
            return None
        cc = CC_NAMES[cc_type](arch)
        cc.x87_args = data.get("x87_args", 0)
        return cc


class FunctionParser:
    """
    The implementation of the serialization methods for the <Function> class.
    """

    @staticmethod
    def serialize_batch(functions, batch=None, *, _spill: SpillTable | None = None) -> list[bytes]:
        """Encode plain CFGFast results together. Keep custom metadata and subclasses on the normal path."""
        cls = angr.knowledge_plugins.Function
        # Most recovered x86 functions still share one of the immutable
        # mappings. Their byte representation is constant for this batch.
        shared = {id(info): _encode_info(info) for info in cls._X86_INFO.values()}
        common = batch.default_info if batch is not None else None
        default = b"" if common is None else shared.get(id(common))
        overrides = batch.info if batch is not None else {}

        def metadata(f) -> bytes | None:
            if batch is not None and type(f) in (int, FunctionCore):
                info = overrides.get(batch.address(f), common)
                if info is common and default is not None:
                    return default
                return shared.get(id(info)) or _encode_info(info)
            if (
                type(f) is cls
                and not f._block_ids
                and f._calling_convention is None
                and f._prototypes is None
                and f._prototype_sources is None
                and not f._tags
                and not f.sp_delta
            ):
                return shared.get(id(f._info)) or _encode_info(f._info_data())
            return None

        if _spill is not None and batch is not None and default is not None and type(overrides) is dict:
            encoded = _spill._encode_initial(functions, default, overrides, metadata, batch.rows)
        else:
            encoded = encode_functions(
                functions,
                [metadata(f) for f in functions],
                spill=_spill,
                rows=batch.rows if batch is not None else None,
            )
        # Only records requiring the general serializer need another pass.
        if None not in encoded:
            return cast(list[bytes], encoded)
        return [
            data
            if data is not None
            else (batch[batch.address(func)] if batch is not None and type(func) in (int, FunctionCore) else func)
            .serialize_to_cmessage()
            .SerializeToString()
            for func, data in zip(functions, encoded)
        ]

    @staticmethod
    def serialize(function):
        """
        :return :
        """
        obj = angr.knowledge_plugins.Function._get_cmsg()
        obj.ea = function.addr
        obj.is_entrypoint = False  # TODO: Set this up accordingly
        obj.name = function.name
        obj.is_default_name = function.is_default_name
        obj.is_plt = function.is_plt
        obj.is_syscall = function.is_syscall
        obj.is_simprocedure = function.is_simprocedure
        if function.returning is not None:
            obj.returning = function.returning
        obj.alignment = function.is_alignment
        obj.tags.extend(function.tags)
        obj.sp_delta = function.sp_delta
        obj.binary_name = function.binary_name or ""
        obj.normalized = function.normalized
        if function.calling_convention is not None:
            obj.calling_convention = json.dumps(
                CallingConventionSerializer.to_json(function.calling_convention)
            ).encode()
        if function.prototype_libname:
            obj.prototype_libname = function.prototype_libname.encode()
        # A fresh Function's unset prototype maps are exactly the proto3 defaults.
        if (
            type(function) is not angr.knowledge_plugins.Function
            or function._prototypes is not None
            or function._prototype_sources is not None
        ):
            obj.prototype = FunctionParser._serialize_prototype(function.prototype, function.prototype_libname)
            obj.prototype_source = function.prototype_source.value
            # the default-flavor prototype lives in the fields above; every other flavor is stored separately
            for flavor, proto in function.prototypes.items():
                if flavor == Flavors.DEFAULT_FLAVOR:
                    continue
                flavored = obj.flavored_prototypes.add()
                flavored.flavor = flavor
                flavored.prototype = FunctionParser._serialize_prototype(proto, function.prototype_libname)
                flavored.prototype_source = function.prototype_sources[flavor].value
        obj.info = _encode_info(function._info_data())
        obj.ran_cca = function.ran_cca
        obj.previous_names.extend(function.previous_names)

        # signature matched?
        if not function.from_signature:
            obj.matched_from = function_pb2.Function.UNMATCHED
        else:
            if function.from_signature == "flirt":
                obj.matched_from = function_pb2.Function.FLIRT
            else:
                raise ValueError(
                    f"Cannot convert from_signature {function.from_signature} into a SignatureSource enum."
                )

        if function._block_ids:
            # the protobuf record cannot hold the interned block IDs
            raise NotImplementedError(f"Cannot serialize {function!r}: its nodes carry VM block IDs")
        graph = function._graph
        assert graph is not None
        obj.graph_blob = graph.to_bytes()

        return obj

    @staticmethod
    def local_block_addrs_from_cmsg(cmsg) -> set[int]:
        """
        Get the addresses of the local blocks of a serialized function without building the Function object.
        """
        if cmsg.graph_blob:
            return set(FunctionGraph.local_block_addrs_from_bytes(cmsg.graph_blob))
        from angr.angrdb.v1 import AngrDbV1  # pylint:disable=import-outside-toplevel

        return AngrDbV1.local_block_addrs(cmsg)

    @staticmethod
    def local_block_specs_from_serialized(
        data: bytes, function_manager, project
    ) -> list[tuple[int, int, bytes | None]]:
        """
        Function.local_block_specs() of a serialized function. Only the graph fields are parsed unless it is a legacy
        angrDb v1 record, which is parsed in full (without being added to any function cache).
        """
        fields = function_pb2.FunctionGraphFields()
        fields.ParseFromString(data)
        if fields.graph_blob:
            graph = FunctionGraph.from_bytes(fields.graph_blob)
            if graph.func_addr != fields.ea:
                raise ValueError(f"Function graph of {graph.func_addr:#x} stored under {fields.ea:#x}")
            # a freshly parsed Function has no CodeNode objects, hence no user-supplied bytes in Function.blocks
            return [(addr, graph.node_size(idx), None) for addr, idx in graph.local_items()]
        cmsg = function_pb2.Function()
        cmsg.ParseFromString(data)
        func = FunctionParser.parse_from_cmsg(cmsg, function_manager=function_manager, project=project)
        return func.local_block_specs()

    @staticmethod
    def local_block_source_from_serialized(
        data: bytes, function_manager, project
    ) -> tuple[bytes, int] | tuple[list[tuple[int, int, bytes | None]], None]:
        """
        (graph blob, function address) of a serialized function, or (local_block_specs(), None) for a legacy angrDb
        v1 record. The blob's blocks have no user-supplied bytes (see local_block_specs_from_serialized).
        """
        fields = function_pb2.FunctionGraphFields()
        fields.ParseFromString(data)
        if fields.graph_blob:
            return fields.graph_blob, fields.ea
        return FunctionParser.local_block_specs_from_serialized(data, function_manager, project), None

    @staticmethod
    def size_info_from_serialized(data: bytes) -> tuple[int, int] | None:
        """
        Get the size and the cyclomatic complexity of a serialized function.

        :return: None for a legacy angrDb v1 record.
        """
        fields = function_pb2.FunctionGraphFields()
        fields.ParseFromString(data)
        if fields.graph_blob:
            return FunctionGraph.size_info_from_bytes(fields.graph_blob)
        return None

    @staticmethod
    def _serialize_prototype(proto: SimTypeFunction | None, libname: str | None) -> bytes:
        if proto is None:
            return b""
        # convert library-defined structs in the prototype to typerefs; Function dereferences them lazily
        prototype_ref = make_type_reference(proto, type_collections=type_collections_for_lib(libname))
        return json.dumps(prototype_ref.to_json()).encode("utf-8")

    @staticmethod
    def _parse_prototype(raw: bytes, project) -> SimTypeFunction | None:
        if not raw:
            return None
        proto = SimType.from_json(json.loads(raw.decode("utf-8")))
        if not isinstance(proto, SimTypeFunction):
            l.warning("Unexpected type of function prototype deserialized: %s", type(proto))
            return None
        if project is None:
            return None  # we cannot assign an arch-less prototype to a function
        return proto.with_arch(project.arch)

    @staticmethod
    def parse_from_cmsg(cmsg, function_manager=None, project=None, meta_only: bool = False):
        """
        :param cmsg: The data to instantiate the <Function> from.
        :param meta_only: Only load the metadata of the function. The graph of the function is not decoded.

        :return Function:
        """
        proto = FunctionParser._parse_prototype(cmsg.prototype, project)

        cc = (
            CallingConventionSerializer.from_json(json.loads(cmsg.calling_convention.decode("utf-8")), project.arch)
            if cmsg.calling_convention and project is not None
            else None
        )

        returning = None
        if cmsg.HasField("returning"):
            returning = cmsg.returning

        if cmsg.graph_blob and not meta_only:
            graph = FunctionGraph.from_bytes(cmsg.graph_blob)
            if graph.func_addr != cmsg.ea:
                raise ValueError(f"Function graph of {graph.func_addr:#x} stored under {cmsg.ea:#x}")
        else:
            graph = FunctionGraph(cmsg.ea)

        # every stored field is known, so skip Function.__init__ (which would derive them from the project again)
        function_cls = angr.knowledge_plugins.functions.Function
        obj = function_cls.__new__(function_cls)
        obj._init_slots(
            function_manager,
            cmsg.ea,
            graph,
            cc,
            proto,
            cmsg.prototype_libname or None,
            _prototype_source(cmsg.prototype_source),
            cmsg.alignment,
        )
        obj._is_syscall = cmsg.is_syscall
        obj._is_simprocedure = cmsg.is_simprocedure
        obj._is_plt = cmsg.is_plt
        obj._name = cmsg.name
        obj._tags = tuple(cmsg.tags)
        obj._sp_delta = cmsg.sp_delta
        obj._binary_name = cmsg.binary_name or obj._get_initial_binary_name()
        if returning is not None:
            obj.returning = returning
        for flavored in cmsg.flavored_prototypes:
            obj.set_prototype(
                flavored.flavor,
                FunctionParser._parse_prototype(flavored.prototype, project),
                source=_prototype_source(flavored.prototype_source),
            )
        if cmsg.is_syscall or cmsg.is_simprocedure:
            # a SimProcedure (or syscall) overrides the stored prototype and calling convention
            obj._init_prototype_and_calling_convention()
        obj._project = project
        obj._normalized = cmsg.normalized
        if cmsg.info:
            info = _decode_info(cmsg.info)
            obj._info = info
            if function_manager is not None:
                for key, value in info.items():
                    if key.startswith("is_") and value is True:
                        function_manager.add_key_func_addr(key[3:], cmsg.ea)
        obj._is_default_name = cmsg.is_default_name
        obj._ran_cca = cmsg.ran_cca
        obj.previous_names = list(cmsg.previous_names)

        # signature matched?
        # set the backing slot directly so that loading a function from LMDB does not mark it dirty or
        # trigger the FunctionManager cache hook
        if cmsg.matched_from == function_pb2.Function.UNMATCHED:
            obj._from_signature = None
        elif cmsg.matched_from == function_pb2.Function.FLIRT:
            obj._from_signature = "flirt"
        else:
            raise ValueError(f"Cannot convert SignatureSource enum {cmsg.matched_from} to Function.from_signature.")

        if meta_only:
            # a meta-only function does not have a graph
            obj.meta_only = True
            obj.read_only = True
            obj._dirty = False
            return obj

        if cmsg.graph_blob:
            obj._block_addrs_cache = None
            obj.update_func_block_count()
            obj._dirty = False
            return obj

        # Fall back to angrDb V1 legacy function record.
        from angr.angrdb.v1 import AngrDbV1  # pylint:disable=import-outside-toplevel

        return AngrDbV1.parse_function(cmsg, obj, project)
