package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.cuda.NedoCudaAddCopy
import com.isycat.nedo.gpu.cuda.NedoCudaAddKernel
import com.isycat.nedo.gpu.cuda.NedoCudaAddNode
import com.isycat.nedo.gpu.cuda.NedoCudaAllocate
import com.isycat.nedo.gpu.cuda.NedoCudaAllocateHost
import com.isycat.nedo.gpu.cuda.NedoCudaAttribute
import com.isycat.nedo.gpu.cuda.NedoCudaCopy
import com.isycat.nedo.gpu.cuda.NedoCudaDevice
import com.isycat.nedo.gpu.cuda.NedoCudaFill
import com.isycat.nedo.gpu.cuda.NedoCudaFree
import com.isycat.nedo.gpu.cuda.NedoCudaFunction
import com.isycat.nedo.gpu.cuda.NedoCudaFunctionAttribute
import com.isycat.nedo.gpu.cuda.NedoCudaGlobal
import com.isycat.nedo.gpu.cuda.NedoCudaInit
import com.isycat.nedo.gpu.cuda.NedoCudaInstantiate
import com.isycat.nedo.gpu.cuda.NedoCudaLaunch
import com.isycat.nedo.gpu.cuda.NedoCudaLoad
import com.isycat.nedo.gpu.cuda.NedoCudaMakeEvent
import com.isycat.nedo.gpu.cuda.NedoCudaMakeGraph
import com.isycat.nedo.gpu.cuda.NedoCudaMakeHandle
import com.isycat.nedo.gpu.cuda.NedoCudaMakeStream
import com.isycat.nedo.gpu.cuda.NedoCudaName
import com.isycat.nedo.gpu.cuda.NedoCudaOfOne
import com.isycat.nedo.gpu.cuda.NedoCudaRead
import com.isycat.nedo.gpu.cuda.NedoCudaReadNow
import com.isycat.nedo.gpu.cuda.NedoCudaRecord
import com.isycat.nedo.gpu.cuda.NedoCudaRelease
import com.isycat.nedo.gpu.cuda.NedoCudaReplay
import com.isycat.nedo.gpu.cuda.NedoCudaRetain
import com.isycat.nedo.gpu.cuda.NedoCudaTotal
import com.isycat.nedo.gpu.cuda.NedoCudaWrite
import com.isycat.nedo.gpu.cuda.NedoCudaWriteNow
import kotlinx.cinterop.CFunction
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.reinterpret

/** The library NVIDIA's driver brings along for CUDA, by the name this system finds it by. */
internal expect val cudaDriver: String

/** What finds the functions of the library called [name] by theirs, or null where there is no such library. */
internal expect fun functionsOf(name: String): ((String) -> COpaquePointer?)?

/** CUDA has refused something, with the error [code]. */
internal class CudaFailure(what: String, val code: Int) : IllegalStateException("CUDA could not $what: error $code")

internal fun Int.cudaOrFail(what: String) {
    if (this != 0) throw CudaFailure(what, this)
}

/** The functions of NVIDIA's driver. */
internal class CudaCalls(private val find: (String) -> COpaquePointer?) {
    val init: NedoCudaInit = call("Init")
    val device: NedoCudaDevice = call("DeviceGet")
    val name: NedoCudaName = call("DeviceGetName")
    val attribute: NedoCudaAttribute = call("DeviceGetAttribute")
    val total: NedoCudaTotal = call("DeviceTotalMem_v2")
    val retain: NedoCudaRetain = call("DevicePrimaryCtxRetain")
    val release: NedoCudaRelease = call("DevicePrimaryCtxRelease_v2")
    val setCurrent: NedoCudaOfOne = call("CtxSetCurrent")
    val makeStream: NedoCudaMakeStream = call("StreamCreate")
    val waitFor: NedoCudaOfOne = call("StreamSynchronize")
    val destroyStream: NedoCudaOfOne = call("StreamDestroy_v2")
    val load: NedoCudaLoad = call("ModuleLoadData")
    val unload: NedoCudaOfOne = call("ModuleUnload")
    val function: NedoCudaFunction = call("ModuleGetFunction")
    val functionAttribute: NedoCudaFunctionAttribute = call("FuncGetAttribute")
    val global: NedoCudaGlobal = call("ModuleGetGlobal_v2")
    val launch: NedoCudaLaunch = call("LaunchKernel")
    val allocate: NedoCudaAllocate = call("MemAlloc_v2")
    val free: NedoCudaFree = call("MemFree_v2")
    val fill: NedoCudaFill = call("MemsetD8Async")
    val write: NedoCudaWrite = call("MemcpyHtoDAsync_v2")
    val writeNow: NedoCudaWriteNow = call("MemcpyHtoD_v2")
    val copy: NedoCudaCopy = call("MemcpyDtoDAsync_v2")
    val read: NedoCudaRead = call("MemcpyDtoHAsync_v2")
    val readNow: NedoCudaReadNow = call("MemcpyDtoH_v2")
    val allocateHost: NedoCudaAllocateHost = call("MemAllocHost_v2")
    val freeHost: NedoCudaOfOne = call("MemFreeHost")
    val makeEvent: NedoCudaMakeEvent = call("EventCreate")
    val destroyEvent: NedoCudaOfOne = call("EventDestroy_v2")
    val record: NedoCudaRecord = call("EventRecord")
    val query: NedoCudaOfOne = call("EventQuery")
    val makeGraph: NedoCudaMakeGraph = call("GraphCreate")
    val destroyGraph: NedoCudaOfOne = call("GraphDestroy")
    val addKernel: NedoCudaAddKernel = call("GraphAddKernelNode_v2")
    val addCopy: NedoCudaAddCopy = call("GraphAddMemcpyNode")
    val makeHandle: NedoCudaMakeHandle = call("GraphConditionalHandleCreate")
    val addNode: NedoCudaAddNode = call("GraphAddNode_v2")
    val instantiate: NedoCudaInstantiate = call("GraphInstantiateWithFlags")
    val destroyReplayed: NedoCudaOfOne = call("GraphExecDestroy")
    val replay: NedoCudaReplay = call("GraphLaunch")

    /** An older driver has not all of them. */
    fun <T : CFunction<*>> call(name: String): CPointer<T> = checkNotNull(find("cu$name")) { "the driver has no cu$name" }.reinterpret()
}
