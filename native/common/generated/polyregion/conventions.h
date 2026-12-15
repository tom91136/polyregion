// AUTO-GENERATED from PolyAST.Conventions via polyregion.ast.CodeGen. DO NOT EDIT.
#pragma once

#define POLYREFLECT_TRACK_ANNOTATION "polyreflect-track"
#define POLYREFLECT_RT_PROTECT_ANNOTATION "polyreflect-rt-protect"
#define POLYREFLECT_RT_ODR_ANNOTATION "polyreflect-rt-odr"
#define POLYREGION_LOCAL_ANNOTATION "__polyregion_local"
#define POLYREGION_ELEMENT_ANNOTATION "__polyregion_element"

#define POLYREGION_RUNTIME_ABI(X)                                                                                                          \
  X(SmaAlloc, polyrt_sma_alloc)                                                                                                            \
  X(SmaEnsure, polyrt_sma_ensure)                                                                                                          \
  X(SmaEnsureMin, polyrt_sma_ensure_min)                                                                                                   \
  X(SmaEnsureDeep, polyrt_sma_ensure_deep)                                                                                                 \
  X(SmaEnsureRO, polyrt_sma_ensure_ro)                                                                                                     \
  X(SmaEnsureMinRO, polyrt_sma_ensure_min_ro)                                                                                              \
  X(SmaEnsureDeepRO, polyrt_sma_ensure_deep_ro)                                                                                            \
  X(SmaPointeeSize, polyrt_sma_pointee_size)                                                                                               \
  X(SmaPatch, polyrt_sma_patch)                                                                                                            \
  X(SmaReadAlloc, polyrt_sma_read_alloc)                                                                                                   \
  X(SmaReadDeep, polyrt_sma_read_deep)                                                                                                     \
  X(SmaReadSlot, polyrt_sma_read_slot)                                                                                                     \
  X(SmaVisitClear, polyrt_sma_visit_clear)                                                                                                 \
  X(SmaMirrorGraph, polyrt_sma_mirror_graph)                                                                                               \
  X(SmaReadGraph, polyrt_sma_read_graph)                                                                                                   \
  X(SmaPoolReset, polyrt_sma_pool_reset)                                                                                                   \
  X(SmaPoolPtr, polyrt_sma_pool_ptr)

#define POLYREGION_HOST_ABI(X)                                                                                                             \
  X(BuiltinAssert, __polyregion_builtin_assert)                                                                                            \
  X(RemoteLaunchMarshalled, polyrt_remote_launch_marshalled)                                                                               \
  X(RemoteMalloc, polyrt_remote_malloc)                                                                                                    \
  X(RemoteTempMalloc, polyrt_remote_temp_malloc)                                                                                           \
  X(RemoteFree, polyrt_remote_free)                                                                                                        \
  X(RemoteMemcpy, polyrt_remote_memcpy)                                                                                                    \
  X(RemoteSync, polyrt_remote_sync)                                                                                                        \
  X(RemoteExtent, polyrt_remote_extent)                                                                                                    \
  X(RemoteFailed, polyrt_remote_failed)                                                                                                    \
  X(ErrorMessage, polyrt_error_message)                                                                                                    \
  X(DeviceComputeUnits, polyrt_device_compute_units)                                                                                       \
  X(DeviceCudaMajor, polyrt_device_cuda_architecture_major)                                                                                \
  X(DeviceCudaMinor, polyrt_device_cuda_architecture_minor)                                                                                \
  X(DeviceGlobalMemory, polyrt_device_global_memory_bytes)                                                                                 \
  X(DeviceKind, polyrt_device_kind)                                                                                                        \
  X(DeviceLocalMemory, polyrt_device_local_memory_bytes)                                                                                   \
  X(DeviceMaxThreads, polyrt_device_max_threads_per_block_u64)                                                                             \
  X(DeviceMemset, polyrt_device_memset)                                                                                                    \
  X(DeviceSubgroupSize, polyrt_device_subgroup_size)                                                                                       \
  X(DeviceUsmAcquire, polyrt_device_usm_host_acquire)                                                                                      \
  X(DeviceUsmRelease, polyrt_device_usm_host_release)                                                                                      \
  X(HostFree, polyrt_host_free)                                                                                                            \
  X(HostNew, polyrt_host_new)

namespace polyregion::conventions {

inline constexpr auto EntryName = "_main";
inline constexpr auto ThisReceiver = "#this";
inline constexpr auto CaptureArg = "#capture";
inline constexpr auto EnvCapture = "#env";
inline constexpr auto TermCaptureStruct = "#term_capture";
inline constexpr auto ArenaRoot = "#aroot";
inline constexpr auto ArenaViewPrefix = "#av";
inline constexpr auto ArenaScratchMeta = "#arena_scratch_";
inline constexpr auto ArenaViewStartMarker = "polyregion.arena-view-start=";
inline constexpr auto ErrorArg = "#error";
inline constexpr auto AssertedFlag = "#asserted";
inline constexpr auto ExceptionValue = "#exception";
inline constexpr auto ExceptionWhat = "#exception_what";
inline constexpr auto ExceptionCode = "#exception_code";
inline constexpr auto ExceptionWhatSuffix = "#what";
inline constexpr auto ExceptionCodeSuffix = "#code";
inline constexpr auto ElementBoundary = "#element";
inline constexpr auto BaseFieldPrefix = "#base";
inline constexpr auto CellSlotField = "#cell";
inline constexpr auto DispatchTag = "#tag";
inline constexpr auto DispatchTagMeta = "#dispatch_tag:";
inline constexpr auto EmptyStructStorageField = "#empty_struct_storage";
inline constexpr auto KernelBundleType = "KernelBundle";
inline constexpr auto LinkImplementationMeta = "#link_implementation:";
inline constexpr auto LinkUnfitMeta = "#link_unfit:";
inline constexpr auto LinkCallableMeta = "#link_callable:";
inline constexpr auto HostAbiMeta = "#host_abi:";
inline constexpr auto HostAbiNoteMeta = "#host_abi_note:";
inline constexpr auto HostGroupState = "__polyregion_host_group_state";
inline constexpr auto SemanticsMeta = "#semantics";
inline constexpr auto SemanticsJvm = "jvm";
inline constexpr auto ExportAnnotation = "polyregion_export:";
inline constexpr auto ExportTemplateAnnotation = "polyregion_export_template:";
inline constexpr auto ImplementsAnnotation = "polyregion_implements:";
inline constexpr auto RequiresAnnotation = "polyregion_requires:";
inline constexpr auto TypeVariableAnnotation = "polyregion_type_variable:";
inline constexpr auto CallableVariableAnnotation = "polyregion_callable_variable:";
inline constexpr auto InterfaceAnnotation = "polyregion_interface:";
inline constexpr auto InterfaceFallbackAnnotation = "polyregion_interface_fallback";
inline constexpr auto InterfaceContextAnnotation = "polyregion_interface_context";
inline constexpr auto AssertMessageLimit = 1024;
inline constexpr auto ArenaViewCount = 7;
inline constexpr auto CorePackage = "polyregion.core";
inline constexpr auto CoreForEach = "polyregion.core.for_each";
inline constexpr auto CoreTransformReduce = "polyregion.core.transform_reduce";
inline constexpr auto CoreTransformReduceUnordered = "polyregion.core.transform_reduce_unordered";

namespace reflect {
inline constexpr auto MirrorBitcodeGlobal = "polyregion_mirror_bc";
inline constexpr auto MirrorPrelude = "__polyregion_mirror_prelude";
inline constexpr auto MirrorPostlude = "__polyregion_mirror_postlude";
inline constexpr auto FlagVerbose = "polyreflect-verbose";
inline constexpr auto FlagEarly = "polyreflect-early";
inline constexpr auto FlagLate = "polyreflect-late";
inline constexpr auto PassRecordAlloc = "polyreflect-record-alloc";
inline constexpr auto PassStack = "polyreflect-stack";
inline constexpr auto PassMem = "polyreflect-mem";
inline constexpr auto PassLinkMirror = "polyreflect-link-mirror";
inline constexpr auto PassProtectRt = "polyreflect-protect-rt";
inline constexpr auto PassInterpose = "polyreflect-interpose";
} // namespace reflect

} // namespace polyregion::conventions
