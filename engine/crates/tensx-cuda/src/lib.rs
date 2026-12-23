//! Runtime CUDA Driver API + NVRTC + cuBLAS em Rust puro (zero overhead de FFI).

use anyhow::{bail, Result};
use libloading::Library;
use sha2::{Digest, Sha256};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex};
use tensx_format::Wxe1Parts;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuDevicePtr = u64;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;
pub type NvrtcProgram = *mut c_void;
pub type CublasHandle = *mut c_void;

const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;

// cuBLAS constants
const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;
const CUDA_R_16BF: c_int = 14;
const CUBLAS_COMPUTE_32F: c_int = 68;
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

pub mod deepseek;
pub mod kimi;
pub mod mistral5;

const KERNEL_SRC: &str = concat!(
    include_str!("../cuda/tensx_kernels.cu"),
    "\n",
    include_str!("../cuda/kimi_kernels.cu"),
    "\n",
    include_str!("../cuda/deepseek_kernels.cu"),
    "\n",
    include_str!("../cuda/mistral5_kernels.cu"),
);

fn check_cu(res: CuResult, op: &str) -> Result<()> {
    if res == 0 {
        Ok(())
    } else {
        bail!("CUDA Driver API falhou em {} com código {}", op, res)
    }
}

fn find_nvidia_lib(filenames: &[&str], env_var: &str, subdir: &str) -> Vec<PathBuf> {
    let mut cands = Vec::new();
    if let Ok(p) = std::env::var(env_var) {
        cands.push(PathBuf::from(p));
    }
    // Pasta do próprio executável e subpasta `lib/` (bundle portátil Linux e Windows)
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            for name in filenames {
                cands.push(exe_dir.join(name));
                cands.push(exe_dir.join("lib").join(name));
                if let Some(parent) = exe_dir.parent() {
                    cands.push(parent.join("lib").join(name));
                }
            }
        }
    }
    // CUDA_PATH (padrão no Windows e Linux com CUDA Toolkit)
    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        let base = PathBuf::from(cuda_path);
        for name in filenames {
            #[cfg(windows)]
            cands.push(base.join("bin").join(name));
            #[cfg(not(windows))]
            cands.push(base.join("lib64").join(name));
        }
    }
    for name in filenames {
        cands.push(PathBuf::from(name));
    }
    // Procura automaticamente no .venv-cuda do repositório (Linux)
    #[cfg(not(windows))]
    for base in [Path::new("."), Path::new(".."), Path::new("../.."), Path::new("../../..")] {
        let venv_lib = base.join(".venv-cuda/lib");
        if let Ok(entries) = std::fs::read_dir(&venv_lib) {
            for ent in entries.flatten() {
                for name in filenames {
                    let p = ent
                        .path()
                        .join("site-packages/nvidia")
                        .join(subdir)
                        .join("lib")
                        .join(name);
                    if p.exists() {
                        cands.push(p);
                    }
                }
            }
        }
    }
    #[cfg(windows)]
    let _ = subdir;
    cands
}

fn load_library_from(cands: &[PathBuf], label: &str) -> Result<Library> {
    let mut last_err = None;
    for p in cands {
        match unsafe { Library::new(p) } {
            Ok(lib) => return Ok(lib),
            Err(e) => last_err = Some((p.clone(), e)),
        }
    }
    bail!(
        "Não foi possível carregar {} (última tentativa {:?})",
        label,
        last_err
    )
}

pub struct DriverApi {
    pub cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
    pub cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    pub cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    pub cu_device_get_attr: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    pub cu_ctx_create: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult,
    pub cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    pub cu_ctx_destroy: unsafe extern "C" fn(CuContext) -> CuResult,
    pub cu_ctx_synchronize: unsafe extern "C" fn() -> CuResult,
    pub cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    pub cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    pub cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    pub cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CuResult,
    pub cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    pub cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    pub cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    pub cu_memcpy_htod_async: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    pub cu_memcpy_dtoh_async: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    pub cu_memcpy_dtod_async: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult,
    pub cu_memset_d8: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult,
    pub cu_stream_create: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    pub cu_stream_destroy: unsafe extern "C" fn(CuStream) -> CuResult,
    pub cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    pub cu_stream_wait_event: unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult,
    pub cu_event_create: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    pub cu_event_destroy: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub cu_event_record: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    pub cu_event_synchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub cu_stream_begin_capture: unsafe extern "C" fn(CuStream, c_int) -> CuResult,
    pub cu_stream_end_capture: unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult,
    pub cu_graph_instantiate: unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult,
    pub cu_graph_launch: unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult,
    pub cu_graph_exec_destroy: unsafe extern "C" fn(CuGraphExec) -> CuResult,
    pub cu_graph_destroy: unsafe extern "C" fn(CuGraph) -> CuResult,
    pub cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    pub cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    pub cu_module_get_function: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    pub cu_launch_kernel: unsafe extern "C" fn(
        CuFunction,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
}

impl DriverApi {
    fn load() -> Result<Self> {
        #[cfg(windows)]
        let cands = [PathBuf::from("nvcuda.dll")];
        #[cfg(not(windows))]
        let cands = [PathBuf::from("libcuda.so.1"), PathBuf::from("libcuda.so")];
        let lib = load_library_from(&cands, "CUDA Driver (libcuda/nvcuda)")?;
        let api = unsafe {
            Self {
                cu_init: *lib.get(b"cuInit\0")?,
                cu_device_get: *lib.get(b"cuDeviceGet\0")?,
                cu_device_get_name: *lib.get(b"cuDeviceGetName\0")?,
                cu_device_get_attr: *lib.get(b"cuDeviceGetAttribute\0")?,
                cu_ctx_create: *lib.get(b"cuCtxCreate_v2\0")?,
                cu_ctx_set_current: *lib.get(b"cuCtxSetCurrent\0")?,
                cu_ctx_destroy: *lib.get(b"cuCtxDestroy_v2\0")?,
                cu_ctx_synchronize: *lib.get(b"cuCtxSynchronize\0")?,
                cu_mem_alloc: *lib.get(b"cuMemAlloc_v2\0")?,
                cu_mem_free: *lib.get(b"cuMemFree_v2\0")?,
                cu_mem_host_alloc: *lib.get(b"cuMemHostAlloc\0")?,
                cu_mem_free_host: *lib.get(b"cuMemFreeHost\0")?,
                cu_mem_get_info: *lib.get(b"cuMemGetInfo_v2\0")?,
                cu_memcpy_htod: *lib.get(b"cuMemcpyHtoD_v2\0")?,
                cu_memcpy_dtoh: *lib.get(b"cuMemcpyDtoH_v2\0")?,
                cu_memcpy_htod_async: *lib.get(b"cuMemcpyHtoDAsync_v2\0")?,
                cu_memcpy_dtoh_async: *lib.get(b"cuMemcpyDtoHAsync_v2\0")?,
                cu_memcpy_dtod_async: *lib.get(b"cuMemcpyDtoDAsync_v2\0")?,
                cu_memset_d8: *lib.get(b"cuMemsetD8_v2\0")?,
                cu_stream_create: *lib.get(b"cuStreamCreate\0")?,
                cu_stream_destroy: *lib.get(b"cuStreamDestroy_v2\0")?,
                cu_stream_synchronize: *lib.get(b"cuStreamSynchronize\0")?,
                cu_stream_wait_event: *lib.get(b"cuStreamWaitEvent\0")?,
                cu_event_create: *lib.get(b"cuEventCreate\0")?,
                cu_event_destroy: *lib.get(b"cuEventDestroy_v2\0")?,
                cu_event_record: *lib.get(b"cuEventRecord\0")?,
                cu_event_synchronize: *lib.get(b"cuEventSynchronize\0")?,
                cu_stream_begin_capture: *lib.get(b"cuStreamBeginCapture_v2\0")?,
                cu_stream_end_capture: *lib.get(b"cuStreamEndCapture\0")?,
                cu_graph_instantiate: *lib.get(b"cuGraphInstantiateWithFlags\0")?,
                cu_graph_launch: *lib.get(b"cuGraphLaunch\0")?,
                cu_graph_exec_destroy: *lib.get(b"cuGraphExecDestroy\0")?,
                cu_graph_destroy: *lib.get(b"cuGraphDestroy\0")?,
                cu_module_load_data: *lib.get(b"cuModuleLoadData\0")?,
                cu_module_unload: *lib.get(b"cuModuleUnload\0")?,
                cu_module_get_function: *lib.get(b"cuModuleGetFunction\0")?,
                cu_launch_kernel: *lib.get(b"cuLaunchKernel\0")?,
            }
        };
        // Evita dlclose(libcuda) concorrer com handlers de saída do driver NVIDIA.
        std::mem::forget(lib);
        Ok(api)
    }
}

struct CublasApi {
    create: unsafe extern "C" fn(*mut CublasHandle) -> c_int,
    destroy: unsafe extern "C" fn(CublasHandle) -> c_int,
    set_stream: unsafe extern "C" fn(CublasHandle, CuStream) -> c_int,
    gemm_ex: unsafe extern "C" fn(
        CublasHandle,
        c_int, c_int,
        c_int, c_int, c_int,
        *const c_void,
        *const c_void, c_int, c_int,
        *const c_void, c_int, c_int,
        *const c_void,
        *mut c_void, c_int, c_int,
        c_int, c_int,
    ) -> c_int,
}

impl CublasApi {
    fn load() -> Result<Self> {
        #[cfg(windows)]
        let names = ["cublas64_12.dll", "cublas64_11.dll"];
        #[cfg(not(windows))]
        let names = ["libcublas.so.12", "libcublas.so"];
        let cands = find_nvidia_lib(&names, "TENSX_CUBLAS_PATH", "cublas");
        let lib = load_library_from(&cands, "cuBLAS (libcublas/cublas64_12)")?;
        let api = unsafe {
            Self {
                create: *lib.get(b"cublasCreate_v2\0")?,
                destroy: *lib.get(b"cublasDestroy_v2\0")?,
                set_stream: *lib.get(b"cublasSetStream_v2\0")?,
                gemm_ex: *lib.get(b"cublasGemmEx\0")?,
            }
        };
        std::mem::forget(lib);
        Ok(api)
    }
}

fn compile_cu_to_ptx(src: &str, cc_major: i32, cc_minor: i32) -> Result<Vec<u8>> {
    let arch = format!("compute_{}{}", cc_major, cc_minor);
    let mut hasher = Sha256::new();
    hasher.update(src.as_bytes());
    hasher.update(arch.as_bytes());
    let key = hex::encode(hasher.finalize());
    let cache_dir = std::env::temp_dir().join("tensx-ptx-cache");
    let cache_file = cache_dir.join(format!("{}_{}.ptx", arch, &key[..16]));
    if let Ok(mut cached) = std::fs::read(&cache_file) {
        if cached.last() != Some(&0) {
            cached.push(0);
        }
        return Ok(cached);
    }

    #[cfg(windows)]
    let nvrtc_names = ["nvrtc64_120_0.dll", "nvrtc64_120.dll", "nvrtc64_12.dll"];
    #[cfg(not(windows))]
    let nvrtc_names = ["libnvrtc.so.12", "libnvrtc.so"];
    let cands = find_nvidia_lib(&nvrtc_names, "TENSX_NVRTC_PATH", "cuda_nvrtc");
    let lib = load_library_from(&cands, "NVRTC (libnvrtc/nvrtc64_120_0)")?;
    unsafe {
        let create: libloading::Symbol<
            unsafe extern "C" fn(
                *mut NvrtcProgram, *const c_char, *const c_char, c_int,
                *const *const c_char, *const *const c_char,
            ) -> c_int,
        > = lib.get(b"nvrtcCreateProgram\0")?;
        let compile: libloading::Symbol<
            unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> c_int,
        > = lib.get(b"nvrtcCompileProgram\0")?;
        let get_log_size: libloading::Symbol<unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int> =
            lib.get(b"nvrtcGetProgramLogSize\0")?;
        let get_log: libloading::Symbol<unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int> =
            lib.get(b"nvrtcGetProgramLog\0")?;
        let get_ptx_size: libloading::Symbol<unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int> =
            lib.get(b"nvrtcGetPTXSize\0")?;
        let get_ptx: libloading::Symbol<unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int> =
            lib.get(b"nvrtcGetPTX\0")?;
        let destroy: libloading::Symbol<unsafe extern "C" fn(*mut NvrtcProgram) -> c_int> =
            lib.get(b"nvrtcDestroyProgram\0")?;

        let c_src = CString::new(src)?;
        let c_name = CString::new("tensx_kernels.cu")?;
        let mut prog: NvrtcProgram = ptr::null_mut();
        let r = create(&mut prog, c_src.as_ptr(), c_name.as_ptr(), 0, ptr::null(), ptr::null());
        if r != 0 {
            bail!("nvrtcCreateProgram falhou: {}", r);
        }

        let opt_arch = CString::new(format!("--gpu-architecture={}", arch))?;
        let opt_std = CString::new("-std=c++14")?;
        let opts = [opt_arch.as_ptr(), opt_std.as_ptr()];
        let cr = compile(prog, opts.len() as c_int, opts.as_ptr());
        if cr != 0 {
            let mut log_sz = 0usize;
            get_log_size(prog, &mut log_sz);
            let mut log = vec![0u8; log_sz.max(1)];
            get_log(prog, log.as_mut_ptr() as *mut c_char);
            let msg = String::from_utf8_lossy(&log).to_string();
            destroy(&mut prog);
            bail!("NVRTC falhou (código {}):\n{}", cr, msg);
        }

        let mut ptx_sz = 0usize;
        get_ptx_size(prog, &mut ptx_sz);
        let mut ptx = vec![0u8; ptx_sz];
        get_ptx(prog, ptx.as_mut_ptr() as *mut c_char);
        destroy(&mut prog);
        if ptx.last() != Some(&0) {
            ptx.push(0);
        }
        let _ = std::fs::create_dir_all(&cache_dir);
        let _ = std::fs::write(&cache_file, &ptx);
        Ok(ptx)
    }
}

struct UploadSlot {
    buffer: PinnedBuf,
    done: CuEvent,
}

// O slot só é reutilizado sob o mutex e após a conclusão do evento CUDA.
unsafe impl Send for UploadSlot {}

#[derive(Default)]
struct UploadStaging {
    slots: Vec<UploadSlot>,
    cursor: usize,
}

pub struct CudaEngine {
    pub api: Arc<DriverApi>,
    upload_staging: Mutex<UploadStaging>,
    cublas: CublasApi,
    cublas_handle: CublasHandle,
    ctx: CuContext,
    module: CuModule,
    pub device_name: String,
    pub cc: (i32, i32),
    pub stream: CuStream,
    pub dma_stream: CuStream,
    ev_comp_done: CuEvent,
    ev_dma_slots: Vec<CuEvent>,
    // Kernels compilados
    pub k_unpack_vector: CuFunction,
    pub k_fused_w16: CuFunction,
    pub k_fused_w16_b2: CuFunction,
    pub k_fused_w16_b3: CuFunction,
    pub k_fused_w16_b4: CuFunction,
    pub k_fused_w32: CuFunction,
    pub k_fused_w32_batch: CuFunction,
    pub k_fused_mma16: CuFunction,
    pub k_embed_gather: CuFunction,
    pub k_rmsnorm: CuFunction,
    pub k_qk_norm_rope_kv: CuFunction,
    pub k_gqa_flash_decode: CuFunction,
    pub k_gqa_flash_decode_split: CuFunction,
    pub k_gqa_flash_decode_reduce: CuFunction,
    pub k_gqa_flash_prefill: CuFunction,
    pub k_swiglu: CuFunction,
    pub k_residual_add: CuFunction,
    pub k_argmax_advance: CuFunction,
    // Kernels Qwen4-35B-A3B
    pub k_rmsnorm_qwen4: CuFunction,
    pub k_rmsnorm_gated: CuFunction,
    pub k_causal_conv1d_step: CuFunction,
    pub k_gated_delta_step: CuFunction,
    pub k_silu_div: CuFunction,
    pub k_hc_mix: CuFunction,
    pub k_hc_inject: CuFunction,
    pub k_ple_gate: CuFunction,
    pub k_qsa_qk_norm_rope_kv: CuFunction,
    pub k_qsa_qk_norm_mrope_kv: CuFunction,
    pub k_qsa_attn_gated: CuFunction,
    pub k_moe_router_topk: CuFunction,
    pub k_moe_set_selection: CuFunction,
    pub k_moe_select_resident: CuFunction,
    pub k_moe_group_w16: CuFunction,
    pub k_moe_group_swiglu: CuFunction,
    pub k_moe_group_reduce: CuFunction,
    pub k_moe_gate_up_swiglu: CuFunction,
    pub k_weighted_add: CuFunction,
    pub k_qsa_attn_sparse_gated: CuFunction,
    pub k_mtp_fuse_streams: CuFunction,
    pub k_qsa_indexer_update: CuFunction,
    pub k_qsa_indexer_score: CuFunction,
    // Kernels Vision Encoder Qwen4-VL
    pub k_vit_layernorm: CuFunction,
    pub k_vit_add_bias: CuFunction,
    pub k_vit_gelu: CuFunction,
    pub k_vit_qkv_split_rope: CuFunction,
    pub k_vit_qk_rope: CuFunction,
    pub k_vit_mha_bidir: CuFunction,
}

impl CudaEngine {
    pub fn new(device_index: i32) -> Result<Arc<Self>> {
        let api = Arc::new(DriverApi::load()?);
        let cublas = CublasApi::load()?;
        unsafe {
            check_cu((api.cu_init)(0), "cuInit")?;
            let mut dev: CuDevice = 0;
            check_cu((api.cu_device_get)(&mut dev, device_index), "cuDeviceGet")?;
            let mut name_buf = [0i8; 256];
            check_cu(
                (api.cu_device_get_name)(name_buf.as_mut_ptr(), 256, dev),
                "cuDeviceGetName",
            )?;
            let device_name = CStr::from_ptr(name_buf.as_ptr()).to_string_lossy().into_owned();
            let mut maj = 0;
            let mut min = 0;
            check_cu(
                (api.cu_device_get_attr)(&mut maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev),
                "cuDeviceGetAttribute(major)",
            )?;
            check_cu(
                (api.cu_device_get_attr)(&mut min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev),
                "cuDeviceGetAttribute(minor)",
            )?;

            let mut ctx: CuContext = ptr::null_mut();
            check_cu((api.cu_ctx_create)(&mut ctx, 0, dev), "cuCtxCreate")?;

            let mut stream: CuStream = ptr::null_mut();
            check_cu((api.cu_stream_create)(&mut stream, 0), "cuStreamCreate")?;

            let mut dma_stream: CuStream = ptr::null_mut();
            check_cu((api.cu_stream_create)(&mut dma_stream, 0), "cuStreamCreate(dma)")?;

            let mut ev_comp_done: CuEvent = ptr::null_mut();
            check_cu((api.cu_event_create)(&mut ev_comp_done, 2), "cuEventCreate(comp)")?;
            let mut ev_dma_slots = Vec::with_capacity(256);
            for _ in 0..256 {
                let mut ev: CuEvent = ptr::null_mut();
                check_cu((api.cu_event_create)(&mut ev, 2), "cuEventCreate(dma)")?;
                ev_dma_slots.push(ev);
            }

            let mut cublas_handle: CublasHandle = ptr::null_mut();
            let cbr = (cublas.create)(&mut cublas_handle);
            if cbr != 0 {
                bail!("cublasCreate falhou: {}", cbr);
            }
            let cbs = (cublas.set_stream)(cublas_handle, stream);
            if cbs != 0 {
                bail!("cublasSetStream falhou: {}", cbs);
            }

            let ptx = compile_cu_to_ptx(KERNEL_SRC, maj, min)?;
            let mut module: CuModule = ptr::null_mut();
            check_cu(
                (api.cu_module_load_data)(&mut module, ptx.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;

            let get_fn = |name: &str| -> Result<CuFunction> {
                let cname = CString::new(name)?;
                let mut f: CuFunction = ptr::null_mut();
                check_cu(
                    (api.cu_module_get_function)(&mut f, module, cname.as_ptr()),
                    &format!("cuModuleGetFunction({})", name),
                )?;
                Ok(f)
            };

            Ok(Arc::new(Self {
                k_unpack_vector: get_fn("unpack_vector")?,
                k_fused_w16: get_fn("fused_opt_w16")?,
                k_fused_w16_b2: get_fn("fused_opt_w16_b2")?,
                k_fused_w16_b3: get_fn("fused_opt_w16_b3")?,
                k_fused_w16_b4: get_fn("fused_opt_w16_b4")?,
                k_fused_w32: get_fn("fused_opt_w32")?,
                k_fused_w32_batch: get_fn("fused_opt_w32_batch")?,
                k_fused_mma16: get_fn("fused_opt_mma16")?,
                k_embed_gather: get_fn("embed_gather_wxe1")?,
                k_rmsnorm: get_fn("rmsnorm_bf16")?,
                k_qk_norm_rope_kv: get_fn("qk_norm_rope_kv_bf16")?,
                k_gqa_flash_decode: get_fn("gqa_flash_decode_bf16")?,
                k_gqa_flash_decode_split: get_fn("gqa_flash_decode_split_bf16")?,
                k_gqa_flash_decode_reduce: get_fn("gqa_flash_decode_reduce_bf16")?,
                k_gqa_flash_prefill: get_fn("gqa_flash_prefill_bf16")?,
                k_swiglu: get_fn("swiglu_bf16")?,
                k_residual_add: get_fn("residual_add_bf16")?,
                k_argmax_advance: get_fn("argmax_advance_bf16")?,
                k_rmsnorm_qwen4: get_fn("rmsnorm_qwen4_bf16")?,
                k_rmsnorm_gated: get_fn("rmsnorm_gated_bf16")?,
                k_causal_conv1d_step: get_fn("causal_conv1d_step_bf16")?,
                k_gated_delta_step: get_fn("gated_delta_rule_step_f32")?,
                k_silu_div: get_fn("silu_div_bf16")?,
                k_hc_mix: get_fn("hc_mix_bf16")?,
                k_hc_inject: get_fn("hc_inject_bf16")?,
                k_ple_gate: get_fn("ple_gate_bf16")?,
                k_qsa_qk_norm_rope_kv: get_fn("qsa_qk_norm_partial_rope_kv_bf16")?,
                k_qsa_qk_norm_mrope_kv: get_fn("qsa_qk_norm_mrope_kv_bf16")?,
                k_qsa_attn_gated: get_fn("qsa_attn_gated_bf16")?,
                k_moe_router_topk: get_fn("moe_router_topk_bf16")?,
                k_moe_set_selection: get_fn("moe_set_selection")?,
                k_moe_select_resident: get_fn("moe_select_resident")?,
                k_moe_group_w16: get_fn("moe_group_w16")?,
                k_moe_group_swiglu: get_fn("moe_group_swiglu")?,
                k_moe_group_reduce: get_fn("moe_group_reduce")?,
                k_moe_gate_up_swiglu: get_fn("moe_gate_up_swiglu_bf16")?,
                k_weighted_add: get_fn("weighted_add_bf16")?,
                k_qsa_attn_sparse_gated: get_fn("qsa_attn_sparse_gated_bf16")?,
                k_mtp_fuse_streams: get_fn("mtp_fuse_streams_bf16")?,
                k_qsa_indexer_update: get_fn("qsa_indexer_update_gpu_bf16")?,
                k_qsa_indexer_score: get_fn("qsa_indexer_score_bf16")?,
                k_vit_layernorm: get_fn("vit_layernorm_bf16")?,
                k_vit_add_bias: get_fn("vit_add_bias_bf16")?,
                k_vit_gelu: get_fn("vit_gelu_bf16")?,
                k_vit_qkv_split_rope: get_fn("vit_qkv_split_rope_bf16")?,
                k_vit_qk_rope: get_fn("vit_qk_rope_bf16")?,
                k_vit_mha_bidir: get_fn("vit_mha_bidir_bf16")?,
                api,
                cublas,
                cublas_handle,
                ctx,
                module,
                device_name,
                cc: (maj, min),
                stream,
                dma_stream,
                ev_comp_done,
                ev_dma_slots,
                upload_staging: Mutex::new(UploadStaging::default()),
            }))
        }
    }

    pub fn get_function(&self, name: &str) -> Result<CuFunction> {
        let cname = CString::new(name)?;
        let mut f: CuFunction = ptr::null_mut();
        unsafe {
            check_cu(
                (self.api.cu_module_get_function)(&mut f, self.module, cname.as_ptr()),
                &format!("cuModuleGetFunction({})", name),
            )?;
        }
        Ok(f)
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let mut free = 0usize;
        let mut total = 0usize;
        unsafe { check_cu((self.api.cu_mem_get_info)(&mut free, &mut total), "cuMemGetInfo")? };
        Ok((free, total))
    }

    /// Vincula o contexto CUDA à thread atual do SO (necessário em worker threads Tokio).
    pub fn bind_current_thread(&self) -> Result<()> {
        unsafe { check_cu((self.api.cu_ctx_set_current)(self.ctx), "cuCtxSetCurrent") }
    }

    pub fn sync(&self) -> Result<()> {
        unsafe { check_cu((self.api.cu_stream_synchronize)(self.stream), "cuStreamSynchronize") }
    }

    pub fn alloc(&self, bytes: usize) -> Result<DeviceBuf> {
        let alloc_bytes = bytes.max(16);
        let mut ptr: CuDevicePtr = 0;
        unsafe { check_cu((self.api.cu_mem_alloc)(&mut ptr, alloc_bytes), "cuMemAlloc")? };
        Ok(DeviceBuf {
            api: Arc::clone(&self.api),
            ptr,
            bytes: alloc_bytes,
        })
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> Result<DeviceBuf> {
        let buf = self.alloc(bytes)?;
        unsafe { check_cu((self.api.cu_memset_d8)(buf.ptr, 0, buf.bytes), "cuMemsetD8")? };
        Ok(buf)
    }

    pub fn upload_bytes(&self, data: &[u8]) -> Result<DeviceBuf> {
        let buf = self.alloc(data.len())?;
        if !data.is_empty() {
            unsafe {
                check_cu(
                    (self.api.cu_memcpy_htod)(buf.ptr, data.as_ptr() as *const c_void, data.len()),
                    "cuMemcpyHtoD",
                )?;
            }
        }
        Ok(buf)
    }

    pub fn upload_u32(&self, data: &[u32]) -> Result<DeviceBuf> {
        let byte_slice = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        self.upload_bytes(byte_slice)
    }

    // A origem de cuMemcpyHtoDAsync precisa permanecer válida até o fim da cópia.
    // O chamador pode liberar seu slice imediatamente após este método retornar.
    fn upload_staged(&self, dst: &DeviceBuf, data: &[u8]) -> Result<()> {
        if data.is_empty() { return Ok(()); }
        if data.len() > dst.bytes { bail!("Upload excede o buffer de destino"); }
        const MAX_SLOTS: usize = 64;
        let mut staging = self.upload_staging.lock().unwrap();
        let idx = staging.cursor % MAX_SLOTS;
        if idx == staging.slots.len() {
            let buffer = self.alloc_pinned(data.len())?;
            let mut done = ptr::null_mut();
            unsafe { check_cu((self.api.cu_event_create)(&mut done, 2), "cuEventCreate(upload)")?; }
            staging.slots.push(UploadSlot { buffer, done });
        } else {
            let slot = &mut staging.slots[idx];
            unsafe { check_cu((self.api.cu_event_synchronize)(slot.done), "cuEventSynchronize(upload)")?; }
            if slot.buffer.bytes < data.len() {
                slot.buffer = self.alloc_pinned(data.len())?;
            }
        }
        let slot = &mut staging.slots[idx];
        slot.buffer.as_mut_slice()[..data.len()].copy_from_slice(data);
        unsafe {
            check_cu((self.api.cu_memcpy_htod_async)(dst.ptr, slot.buffer.ptr as *const c_void,
                data.len(), self.stream), "cuMemcpyHtoDAsync(staged)")?;
            let recorded = (self.api.cu_event_record)(slot.done, self.stream);
            if recorded != 0 {
                // Não permita reutilizar o slot enquanto uma cópia estiver pendente.
                let _ = (self.api.cu_stream_synchronize)(self.stream);
                check_cu(recorded, "cuEventRecord(upload)")?;
            }
        }
        staging.cursor = (idx + 1) % MAX_SLOTS;
        Ok(())
    }

    pub fn upload_i32_async(&self, dst: &DeviceBuf, data: &[i32]) -> Result<()> {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        self.upload_staged(dst, bytes)
    }

    pub fn download_i32(&self, src: &DeviceBuf, count: usize) -> Result<Vec<i32>> {
        let mut out = vec![0i32; count];
        unsafe {
            check_cu(
                (self.api.cu_memcpy_dtoh)(
                    out.as_mut_ptr() as *mut c_void,
                    src.ptr,
                    count * 4,
                ),
                "cuMemcpyDtoH",
            )?;
        }
        Ok(out)
    }

    pub fn zero_buf(&self, buf: &DeviceBuf) -> Result<()> {
        unsafe { check_cu((self.api.cu_memset_d8)(buf.ptr, 0, buf.bytes), "cuMemsetD8") }
    }

    pub fn alloc_pinned(&self, bytes: usize) -> Result<PinnedBuf> {
        let alloc_bytes = bytes.max(64);
        let mut ptr: *mut c_void = ptr::null_mut();
        // flag 0 = portable/default page-locked host memory para DMA PCIe máximo
        unsafe { check_cu((self.api.cu_mem_host_alloc)(&mut ptr, alloc_bytes, 0), "cuMemHostAlloc")? };
        Ok(PinnedBuf {
            api: Arc::clone(&self.api),
            ptr: ptr as *mut u8,
            bytes: alloc_bytes,
        })
    }

    pub fn copy_dtod_async(&self, dst: CuDevicePtr, src: CuDevicePtr, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            check_cu(
                (self.api.cu_memcpy_dtod_async)(dst, src, bytes, self.stream),
                "cuMemcpyDtoDAsync",
            )
        }
    }

    pub fn copy_htod_async(&self, dst: CuDevicePtr, src: *const u8, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            check_cu(
                (self.api.cu_memcpy_htod_async)(dst, src as *const c_void, bytes, self.stream),
                "cuMemcpyHtoDAsync",
            )
        }
    }

    /// Faz o `dma_stream` aguardar o ponto atual do `stream` de compute (sem bloquear CPU!).
    pub fn dma_wait_compute(&self) -> Result<()> {
        unsafe {
            check_cu((self.api.cu_event_record)(self.ev_comp_done, self.stream), "cuEventRecord(comp)")?;
            check_cu((self.api.cu_stream_wait_event)(self.dma_stream, self.ev_comp_done, 0), "cuStreamWaitEvent(dma)")
        }
    }

    /// Enfileira DMA HtoD no `dma_stream` dedicado e registra o evento `slot_ev_idx` (0..31).
    pub fn copy_htod_on_dma(&self, dst: CuDevicePtr, src: *const u8, bytes: usize, slot_ev_idx: usize) -> Result<()> {
        if bytes > 0 {
            unsafe {
                check_cu(
                    (self.api.cu_memcpy_htod_async)(dst, src as *const c_void, bytes, self.dma_stream),
                    "cuMemcpyHtoDAsync(dma)",
                )?;
            }
        }
        let ev = self.ev_dma_slots[slot_ev_idx % self.ev_dma_slots.len()];
        unsafe { check_cu((self.api.cu_event_record)(ev, self.dma_stream), "cuEventRecord(dma)") }
    }

    /// Faz o `stream` de compute aguardar apenas o DMA `slot_ev_idx` (enquanto os demais seguem transferindo!).
    pub fn compute_wait_dma(&self, slot_ev_idx: usize) -> Result<()> {
        let ev = self.ev_dma_slots[slot_ev_idx % self.ev_dma_slots.len()];
        unsafe { check_cu((self.api.cu_stream_wait_event)(self.stream, ev, 0), "cuStreamWaitEvent(comp)") }
    }

    /// Aguarda na CPU a conclusão do evento DMA `slot_ev_idx` antes de reutilizar um slot do ring buffer `staging`.
    pub fn wait_dma_event_host(&self, slot_ev_idx: usize) -> Result<()> {
        let ev = self.ev_dma_slots[slot_ev_idx % self.ev_dma_slots.len()];
        unsafe { check_cu((self.api.cu_event_synchronize)(ev), "cuEventSynchronize(dma)") }
    }

    /// Enfileira cópia DtoH assíncrona no `stream` de compute para memória pinned do host (zero alocação!).
    pub fn download_dtoh_async(&self, dst: *mut u8, src: CuDevicePtr, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            check_cu(
                (self.api.cu_memcpy_dtoh_async)(dst as *mut c_void, src, bytes, self.stream),
                "cuMemcpyDtoHAsync",
            )
        }
    }

    pub fn upload_u16_async(&self, dst: &DeviceBuf, data: &[u16]) -> Result<()> {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
        self.upload_staged(dst, bytes)
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<DeviceBuf> {
        let byte_slice = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        self.upload_bytes(byte_slice)
    }

    pub fn upload_u16(&self, data: &[u16]) -> Result<DeviceBuf> {
        let byte_slice = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2)
        };
        self.upload_bytes(byte_slice)
    }

    pub fn download_f32(&self, src: &DeviceBuf, count: usize) -> Result<Vec<f32>> {
        let mut out = vec![0f32; count];
        unsafe {
            check_cu(
                (self.api.cu_memcpy_dtoh)(
                    out.as_mut_ptr() as *mut c_void,
                    src.ptr,
                    count * 4,
                ),
                "cuMemcpyDtoH(f32)",
            )?;
        }
        Ok(out)
    }

    pub fn download_u16(&self, src: &DeviceBuf, count: usize) -> Result<Vec<u16>> {
        let mut out = vec![0u16; count];
        unsafe {
            check_cu(
                (self.api.cu_memcpy_dtoh)(
                    out.as_mut_ptr() as *mut c_void,
                    src.ptr,
                    count * 2,
                ),
                "cuMemcpyDtoH",
            )?;
        }
        Ok(out)
    }

    pub fn download_bytes_range(&self, src_ptr: CuDevicePtr, bytes: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; bytes];
        if bytes > 0 {
            unsafe {
                check_cu(
                    (self.api.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, src_ptr, bytes),
                    "cuMemcpyDtoH(bytes)",
                )?;
            }
        }
        Ok(out)
    }

    pub fn upload_bytes_range(&self, dst_ptr: CuDevicePtr, data: &[u8]) -> Result<()> {
        if !data.is_empty() {
            unsafe {
                check_cu(
                    (self.api.cu_memcpy_htod_async)(
                        dst_ptr,
                        data.as_ptr() as *const c_void,
                        data.len(),
                        self.stream,
                    ),
                    "cuMemcpyHtoDAsync(bytes)",
                )?;
            }
        }
        Ok(())
    }

    pub fn upload_wxe1(&self, parts: &Wxe1Parts) -> Result<Wxe1GpuTensor> {
        let rows = parts.shape[0];
        let cols = parts.shape[1];
        Ok(Wxe1GpuTensor {
            rows,
            cols,
            common: self.upload_bytes(&parts.common)?,
            codes: self.upload_bytes(&parts.codes)?,
            escapes: self.upload_bytes(&parts.escapes)?,
            table: self.upload_bytes(&parts.table)?,
            offsets: self.upload_u32(&parts.offsets)?,
        })
    }

    pub unsafe fn launch(
        &self,
        func: CuFunction,
        grid_x: u32,
        block_x: u32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        check_cu(
            (self.api.cu_launch_kernel)(
                func,
                grid_x, 1, 1,
                block_x, 1, 1,
                0,
                self.stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            "cuLaunchKernel",
        )
    }

    /// Y[T, rows] = X[T, cols] @ W[rows, cols]^T via cuBLAS BF16 Tensor Cores (para prefill T > 1).
    pub fn bf16_gemm_nt(
        &self,
        x_ptr: CuDevicePtr,
        w_ptr: CuDevicePtr,
        y_ptr: CuDevicePtr,
        t: i32,
        rows: i32,
        cols: i32,
    ) -> Result<()> {
        // Row-major Y[T, rows] = X[T, cols] * W[rows, cols]^T
        // Em column-major: Y^T[rows, T] = W^T_cm[rows, cols] * X^T_cm[cols, T]
        // onde W em row-major [rows, cols] é col-major [cols, rows] (transpõe -> OP_T, lda=cols)
        // e X em row-major [T, cols] é col-major [cols, T] (OP_N, ldb=cols)
        // e Y em row-major [T, rows] é col-major [rows, T] (ldc=rows).
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let res = unsafe {
            (self.cublas.gemm_ex)(
                self.cublas_handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                rows,
                t,
                cols,
                &alpha as *const f32 as *const c_void,
                w_ptr as *const c_void,
                CUDA_R_16BF,
                cols,
                x_ptr as *const c_void,
                CUDA_R_16BF,
                cols,
                &beta as *const f32 as *const c_void,
                y_ptr as *mut c_void,
                CUDA_R_16BF,
                rows,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        if res != 0 {
            bail!("cublasGemmEx falhou com código {}", res);
        }
        Ok(())
    }

    pub fn begin_graph_capture(&self) -> Result<()> {
        unsafe {
            check_cu(
                (self.api.cu_stream_begin_capture)(self.stream, CU_STREAM_CAPTURE_MODE_GLOBAL),
                "cuStreamBeginCapture",
            )
        }
    }

    pub fn end_graph_capture(&self) -> Result<CudaGraphExec> {
        unsafe {
            let mut graph: CuGraph = ptr::null_mut();
            check_cu(
                (self.api.cu_stream_end_capture)(self.stream, &mut graph),
                "cuStreamEndCapture",
            )?;
            let mut exec: CuGraphExec = ptr::null_mut();
            let r = (self.api.cu_graph_instantiate)(&mut exec, graph, 0);
            let _ = (self.api.cu_graph_destroy)(graph);
            check_cu(r, "cuGraphInstantiateWithFlags")?;
            Ok(CudaGraphExec {
                api: Arc::clone(&self.api),
                exec,
            })
        }
    }

    pub fn launch_graph(&self, graph: &CudaGraphExec) -> Result<()> {
        unsafe {
            check_cu(
                (self.api.cu_graph_launch)(graph.exec, self.stream),
                "cuGraphLaunch",
            )
        }
    }
}

impl Drop for CudaEngine {
    fn drop(&mut self) {
        unsafe {
            // Libera as origens pinned antes de destruir o contexto.
            let _ = (self.api.cu_stream_synchronize)(self.stream);
            let staging = self.upload_staging.get_mut().unwrap();
            for slot in staging.slots.drain(..) {
                let _ = (self.api.cu_event_destroy)(slot.done);
                drop(slot.buffer);
            }
            let _ = (self.cublas.destroy)(self.cublas_handle);
            let _ = (self.api.cu_module_unload)(self.module);
            let _ = (self.api.cu_event_destroy)(self.ev_comp_done);
            for &ev in &self.ev_dma_slots {
                let _ = (self.api.cu_event_destroy)(ev);
            }
            let _ = (self.api.cu_stream_destroy)(self.dma_stream);
            let _ = (self.api.cu_stream_destroy)(self.stream);
            let _ = (self.api.cu_ctx_destroy)(self.ctx);
        }
    }
}

// SAFETY: CudaEngine e CudaGraphExec são acessados de forma serializada (ou sob Mutex)
// e sempre vinculam o contexto via `bind_current_thread()` antes de operar em outra thread.
unsafe impl Send for CudaEngine {}
unsafe impl Sync for CudaEngine {}
unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

pub struct DeviceBuf {
    api: Arc<DriverApi>,
    pub ptr: CuDevicePtr,
    pub bytes: usize,
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.api.cu_mem_free)(self.ptr);
            }
        }
    }
}

/// Buffer de memória RAM page-locked (`cuMemHostAlloc`) para DMA PCIe 4.0 em largura de banda máxima.
pub struct PinnedBuf {
    api: Arc<DriverApi>,
    pub ptr: *mut u8,
    pub bytes: usize,
}

unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.cu_mem_free_host)(self.ptr as *mut c_void);
            }
        }
    }
}

/// Referência zero-alloc (`Copy`) a um tensor WXE1 dentro de um slab pré-alocado na VRAM.
#[derive(Debug, Clone, Copy)]
pub struct Wxe1GpuView {
    pub rows: usize,
    pub cols: usize,
    pub common: CuDevicePtr,
    pub codes: CuDevicePtr,
    pub escapes: CuDevicePtr,
    pub table: CuDevicePtr,
    pub offsets: CuDevicePtr,
}

/// Descritores WXE1 usados pelo despacho agrupado MoE. Layout compartilhado com CUDA.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeExpertViews {
    pub gate_up: [CuDevicePtr; 5],
    pub down: [CuDevicePtr; 5],
    pub rank: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeSelection {
    pub entries: [MoeExpertViews; 8],
}

impl MoeExpertViews {
    pub fn new(gu: Wxe1GpuView, dn: Wxe1GpuView, rank: usize) -> Self {
        fn ptrs(v: Wxe1GpuView) -> [CuDevicePtr; 5] {
            [v.common, v.codes, v.escapes, v.table, v.offsets]
        }
        Self { gate_up: ptrs(gu), down: ptrs(dn), rank: rank as u64 }
    }
}

impl CudaEngine {
    pub fn set_moe_selection(&self, dst: &DeviceBuf, selection: &MoeSelection, count: usize) -> Result<()> {
        let mut d = dst.ptr;
        let mut v = *selection;
        let mut n = count as i32;
        let mut params = [
            &mut d as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        unsafe { self.launch(self.k_moe_set_selection, 1, 32, &mut params) }
    }

    pub fn select_resident_moe(&self, table: CuDevicePtr, indices: CuDevicePtr, dst: &DeviceBuf, count: usize, experts: usize) -> Result<()> {
        let (mut t, mut i, mut d) = (table, indices, dst.ptr);
        let (mut n, mut e) = (count as i32, experts as i32);
        let mut params = [
            &mut t as *mut _ as *mut c_void, &mut i as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void, &mut n as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe { self.launch(self.k_moe_select_resident, 1, 32, &mut params) }
    }

    pub fn moe_group_projection(&self, selection: CuDevicePtr, input: CuDevicePtr, output: CuDevicePtr,
        rows: usize, cols: usize, count: usize, down: bool) -> Result<()> {
        let (mut s, mut x, mut y) = (selection, input, output);
        let blocks = (rows + 7) / 8;
        let (mut r, mut c, mut b, mut n, mut d) = (rows as i32, cols as i32, blocks as i32, count as i32, down as i32);
        let mut params = [
            &mut s as *mut _ as *mut c_void, &mut x as *mut _ as *mut c_void,
            &mut y as *mut _ as *mut c_void, &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void, &mut b as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void, &mut d as *mut _ as *mut c_void,
        ];
        unsafe { self.launch(self.k_moe_group_w16, (blocks * count) as u32, 128, &mut params) }
    }

    pub fn moe_group_swiglu(&self, gu: CuDevicePtr, mid: CuDevicePtr, inter: usize, count: usize) -> Result<()> {
        let (mut g, mut m) = (gu, mid);
        let (mut i, mut n) = (inter as i32, count as i32);
        let mut params = [
            &mut g as *mut _ as *mut c_void, &mut m as *mut _ as *mut c_void,
            &mut i as *mut _ as *mut c_void, &mut n as *mut _ as *mut c_void,
        ];
        unsafe { self.launch(self.k_moe_group_swiglu, ((inter * count + 255) / 256) as u32, 256, &mut params) }
    }

    pub fn moe_group_reduce(&self, shared: CuDevicePtr, gate: CuDevicePtr, outputs: CuDevicePtr,
        weights: CuDevicePtr, selection: CuDevicePtr, output: CuDevicePtr, gate_lut: CuDevicePtr,
        hidden: usize, count: usize) -> Result<()> {
        let (mut s, mut g, mut o, mut w, mut v, mut y, mut lut) = (shared, gate, outputs, weights, selection, output, gate_lut);
        let (mut h, mut n) = (hidden as i32, count as i32);
        let mut params = [
            &mut s as *mut _ as *mut c_void, &mut g as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void, &mut w as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void, &mut y as *mut _ as *mut c_void,
            &mut lut as *mut _ as *mut c_void, &mut h as *mut _ as *mut c_void, &mut n as *mut _ as *mut c_void,
        ];
        unsafe { self.launch(self.k_moe_group_reduce, ((hidden + 255) / 256) as u32, 256, &mut params) }
    }
}

impl Wxe1GpuView {
    pub fn matvec(&self, eng: &CudaEngine, x_ptr: CuDevicePtr, out_ptr: CuDevicePtr) -> Result<()> {
        let (func, gx, bx) = if self.rows < 8 || (self.rows % 2 != 0) {
            let g = if self.rows > 2048 { (self.rows + 7) / 8 } else { (self.rows + 3) / 4 };
            (eng.k_fused_w32, g as u32, 128u32)
        } else {
            (eng.k_fused_w16, ((self.rows + 7) / 8) as u32, 128u32)
        };
        let mut p0 = self.common;
        let mut p1 = self.codes;
        let mut p2 = self.escapes;
        let mut p3 = self.table;
        let mut p4 = self.offsets;
        let mut xp = x_ptr;
        let mut op = out_ptr;
        let mut rows_i = self.rows as i32;
        let mut cols_i = self.cols as i32;
        let mut params: [*mut c_void; 9] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut cols_i as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(func, gx, bx, &mut params) }
    }

    /// Projeção fundida multi-token (`t >= 1`) direto sobre o slab WXE1 (fatia automaticamente em blocos <= 8).
    pub fn matmul_small_batch(&self, eng: &CudaEngine, x_ptr: CuDevicePtr, out_ptr: CuDevicePtr, t: usize) -> Result<()> {
        if t == 1 {
            return self.matvec(eng, x_ptr, out_ptr);
        }
        if t > 8 {
            let mut off = 0usize;
            while off < t {
                let ch = (t - off).min(8);
                self.matmul_small_batch(
                    eng,
                    x_ptr + (off * self.cols * 2) as u64,
                    out_ptr + (off * self.rows * 2) as u64,
                    ch,
                )?;
                off += ch;
            }
            return Ok(());
        }
        if self.rows >= 8 && (self.rows % 2 == 0) && (2..=4).contains(&t) {
            let func = match t {
                2 => eng.k_fused_w16_b2,
                3 => eng.k_fused_w16_b3,
                _ => eng.k_fused_w16_b4,
            };
            let mut p0 = self.common;
            let mut p1 = self.codes;
            let mut p2 = self.escapes;
            let mut p3 = self.table;
            let mut p4 = self.offsets;
            let mut xp = x_ptr;
            let mut op = out_ptr;
            let mut rows_i = self.rows as i32;
            let mut cols_i = self.cols as i32;
            let mut params: [*mut c_void; 9] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut rows_i as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
            ];
            return unsafe { eng.launch(func, ((self.rows + 7) / 8) as u32, 128, &mut params) };
        }
        let g = if self.rows > 2048 { (self.rows + 7) / 8 } else { (self.rows + 3) / 4 };
        let mut p0 = self.common;
        let mut p1 = self.codes;
        let mut p2 = self.escapes;
        let mut p3 = self.table;
        let mut p4 = self.offsets;
        let mut xp = x_ptr;
        let mut op = out_ptr;
        let mut rows_i = self.rows as i32;
        let mut cols_i = self.cols as i32;
        let mut batch_i = t as i32;
        let mut params: [*mut c_void; 10] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut cols_i as *mut _ as *mut c_void,
            &mut batch_i as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(eng.k_fused_w32_batch, g as u32, 128, &mut params) }
    }

    pub fn matmul_prefill(
        &self,
        eng: &CudaEngine,
        x_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        scratch: &DeviceBuf,
        t: usize,
    ) -> Result<()> {
        if t == 1 {
            return self.matvec(eng, x_ptr, out_ptr);
        }
        if t <= 8 {
            return self.matmul_small_batch(eng, x_ptr, out_ptr, t);
        }
        let tiles = (self.rows * self.cols / 256) as i32;
        let gx = ((tiles + 3) / 4) as u32;
        let mut p0 = self.common;
        let mut p1 = self.codes;
        let mut p2 = self.escapes;
        let mut p3 = self.table;
        let mut p4 = self.offsets;
        let mut sp = scratch.ptr;
        let mut t_i = tiles;
        let mut params: [*mut c_void; 7] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(eng.k_unpack_vector, gx, 128, &mut params)? };
        eng.bf16_gemm_nt(x_ptr, scratch.ptr, out_ptr, t as i32, self.rows as i32, self.cols as i32)
    }
}

pub struct CudaGraphExec {
    api: Arc<DriverApi>,
    exec: CuGraphExec,
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = (self.api.cu_graph_exec_destroy)(self.exec);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExactStrategy {
    W16,
    W32,
    Mma16,
}

pub struct Wxe1GpuTensor {
    pub rows: usize,
    pub cols: usize,
    pub common: DeviceBuf,
    pub codes: DeviceBuf,
    pub escapes: DeviceBuf,
    pub table: DeviceBuf,
    pub offsets: DeviceBuf,
}

impl Wxe1GpuTensor {
    pub fn as_view(&self) -> Wxe1GpuView {
        Wxe1GpuView {
            rows: self.rows,
            cols: self.cols,
            common: self.common.ptr,
            codes: self.codes.ptr,
            escapes: self.escapes.ptr,
            table: self.table.ptr,
            offsets: self.offsets.ptr,
        }
    }

    pub fn nbytes(&self) -> usize {
        self.common.bytes
            + self.codes.bytes
            + self.escapes.bytes
            + self.table.bytes
            + self.offsets.bytes
    }

    pub fn strategy_for_rtx4070(&self) -> ExactStrategy {
        // Mesma regra validada na sonda automática para RTX 4070 / Qwen3:
        // W32 para (2560, 9728) e (1024, 1024); MMA16 para (2048, 1024) e (151936, 1024); W16 nos demais.
        if (self.rows == 2048 && self.cols == 1024) || (self.rows == 151936 && self.cols == 1024) {
            ExactStrategy::Mma16
        } else if self.cols == 9728 || (self.rows == 1024 && self.cols == 1024) || self.rows < 8 || (self.rows % 2 != 0) {
            ExactStrategy::W32
        } else {
            ExactStrategy::W16
        }
    }

    /// Executa projeção unitária fundida (1 token -> BF16) diretamente sobre pesos WXE1.
    pub fn matvec(&self, eng: &CudaEngine, x_ptr: CuDevicePtr, out_ptr: CuDevicePtr) -> Result<()> {
        let strat = self.strategy_for_rtx4070();
        let (func, gx, bx) = match strat {
            ExactStrategy::W16 => (eng.k_fused_w16, ((self.rows + 7) / 8) as u32, 128u32),
            ExactStrategy::W32 => {
                let g = if self.rows > 2048 {
                    (self.rows + 7) / 8
                } else {
                    (self.rows + 3) / 4
                };
                (eng.k_fused_w32, g as u32, 128u32)
            }
            ExactStrategy::Mma16 => (eng.k_fused_mma16, ((self.rows + 15) / 16) as u32, 512u32),
        };
        let mut p0 = self.common.ptr;
        let mut p1 = self.codes.ptr;
        let mut p2 = self.escapes.ptr;
        let mut p3 = self.table.ptr;
        let mut p4 = self.offsets.ptr;
        let mut xp = x_ptr;
        let mut op = out_ptr;
        let mut rows_i = self.rows as i32;
        let mut cols_i = self.cols as i32;
        let mut params: [*mut c_void; 9] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut cols_i as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(func, gx, bx, &mut params) }
    }

    /// Executa projeção fundida direta sobre WXE1 para lotes (`t >= 2`),
    /// fatiando automaticamente em blocos de até 8 tokens (leitura mínima da VRAM).
    pub fn matmul_small_batch(
        &self,
        eng: &CudaEngine,
        x_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        t: usize,
    ) -> Result<()> {
        if t == 1 {
            return self.matvec(eng, x_ptr, out_ptr);
        }
        if t > 8 {
            let mut off = 0usize;
            while off < t {
                let ch = (t - off).min(8);
                self.matmul_small_batch(
                    eng,
                    x_ptr + (off * self.cols * 2) as u64,
                    out_ptr + (off * self.rows * 2) as u64,
                    ch,
                )?;
                off += ch;
            }
            return Ok(());
        }
        if self.rows >= 8 && (self.rows % 2 == 0) && (2..=4).contains(&t) {
            let func = match t {
                2 => eng.k_fused_w16_b2,
                3 => eng.k_fused_w16_b3,
                _ => eng.k_fused_w16_b4,
            };
            let mut p0 = self.common.ptr;
            let mut p1 = self.codes.ptr;
            let mut p2 = self.escapes.ptr;
            let mut p3 = self.table.ptr;
            let mut p4 = self.offsets.ptr;
            let mut xp = x_ptr;
            let mut op = out_ptr;
            let mut rows_i = self.rows as i32;
            let mut cols_i = self.cols as i32;
            let mut params: [*mut c_void; 9] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut rows_i as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
            ];
            return unsafe { eng.launch(func, ((self.rows + 7) / 8) as u32, 128, &mut params) };
        }
        let g = if self.rows > 2048 {
            (self.rows + 7) / 8
        } else {
            (self.rows + 3) / 4
        };
        let mut p0 = self.common.ptr;
        let mut p1 = self.codes.ptr;
        let mut p2 = self.escapes.ptr;
        let mut p3 = self.table.ptr;
        let mut p4 = self.offsets.ptr;
        let mut xp = x_ptr;
        let mut op = out_ptr;
        let mut rows_i = self.rows as i32;
        let mut cols_i = self.cols as i32;
        let mut batch_i = t as i32;
        let mut params: [*mut c_void; 10] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut cols_i as *mut _ as *mut c_void,
            &mut batch_i as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(eng.k_fused_w32_batch, g as u32, 128, &mut params) }
    }

    /// Executa projeção multi-token (prefill T > 1):
    /// - T = 1: matvec fundido WXE1;
    /// - 2 <= T <= 8: matmul fundido WXE1 direto (1 leitura da VRAM, zero unpack/cuBLAS);
    /// - T > 8: descompacta para buffer reutilizável + cuBLAS Tensor Core.
    pub fn matmul_prefill(
        &self,
        eng: &CudaEngine,
        x_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        scratch: &DeviceBuf,
        t: usize,
    ) -> Result<()> {
        if t == 1 {
            return self.matvec(eng, x_ptr, out_ptr);
        }
        if t <= 8 {
            return self.matmul_small_batch(eng, x_ptr, out_ptr, t);
        }
        let tiles = (self.rows * self.cols / 256) as i32;
        let gx = ((tiles + 3) / 4) as u32;
        let mut p0 = self.common.ptr;
        let mut p1 = self.codes.ptr;
        let mut p2 = self.escapes.ptr;
        let mut p3 = self.table.ptr;
        let mut p4 = self.offsets.ptr;
        let mut sp = scratch.ptr;
        let mut t_i = tiles;
        let mut params: [*mut c_void; 7] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(eng.k_unpack_vector, gx, 128, &mut params)? };
        eng.bf16_gemm_nt(x_ptr, scratch.ptr, out_ptr, t as i32, self.rows as i32, self.cols as i32)
    }

    /// Embedding gather direto sobre WXE1 para `num_tokens` IDs (int32 em GPU).
    pub fn embed_gather(
        &self,
        eng: &CudaEngine,
        ids_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        num_tokens: usize,
    ) -> Result<()> {
        let tiles_per_row = self.cols / 256;
        let total_work = num_tokens * tiles_per_row;
        let gx = ((total_work + 3) / 4) as u32;
        let mut p0 = self.common.ptr;
        let mut p1 = self.codes.ptr;
        let mut p2 = self.escapes.ptr;
        let mut p3 = self.table.ptr;
        let mut p4 = self.offsets.ptr;
        let mut ip = ids_ptr;
        let mut op = out_ptr;
        let mut nt = num_tokens as i32;
        let mut cols_i = self.cols as i32;
        let mut params: [*mut c_void; 9] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut cols_i as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(eng.k_embed_gather, gx, 128, &mut params) }
    }
}
