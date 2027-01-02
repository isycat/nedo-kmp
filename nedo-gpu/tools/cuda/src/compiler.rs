//! NVIDIA's compiler, which makes the translated programs for a card. It is found when this runs, so building it does
//! not need it.

use libloading::{Library, Symbol};
use std::ffi::{c_char, c_int, c_void, CString};
use std::ptr::{null, null_mut};

type Handle = *mut c_void;

/// Calls the C function [name] of [library] with arguments of the types given; the result is 0 if it went well.
macro_rules! call {
    ($library:expr, $name:literal, $($value:expr => $ty:ty),*) => {{
        let function: Symbol<unsafe extern "C" fn($($ty),*) -> c_int> =
            unsafe { $library.get(concat!($name, "\0").as_bytes()) }.map_err(|e| e.to_string())?;
        match unsafe { function($($value),*) } {
            0 => Ok::<(), String>(()),
            code => Err(format!("{} failed with {code}", $name)),
        }
    }};
}

fn library(chosen: &str, names: &[&str]) -> Result<Library, String> {
    let given = std::env::var(chosen).ok();
    let mut error = String::new();
    for name in given.as_deref().into_iter().chain(names.iter().copied()) {
        match unsafe { Library::new(name) } {
            Ok(library) => return Ok(library),
            Err(e) => error = e.to_string(),
        }
    }
    Err(format!("{error} ({chosen} can name the file)"))
}

/// The oldest cards the library uses through CUDA: NVIDIA's Ampere, of 2020. Those of before have no matrix cores for fused.h's programs.
const OLDEST: &str = "compute_80";

/// NVIDIA's compiler.
pub struct Compiler {
    nvrtc: Library,
}

/// Division and roots as Vulkan and WebGPU have them, which ask for less than the last bit.
const OPTIONS: [&str; 5] = ["--std=c++17", "--ftz=true", "--prec-div=false", "--prec-sqrt=false", "--fmad=true"];

impl Compiler {
    pub fn open() -> Result<Self, String> {
        let nvrtc = library("NEDO_NVRTC", &["libnvrtc.so.12", "libnvrtc.so", "nvrtc64_120_0.dll"])?;
        Ok(Self { nvrtc })
    }

    /// What the result depends on besides the code.
    pub fn how(&self) -> String {
        format!("{OLDEST} {OPTIONS:?}")
    }

    pub fn compile(&self, code: &str) -> Result<Vec<u8>, String> {
        let code = CString::new(code).map_err(|e| e.to_string())?;
        let architecture = format!("--gpu-architecture={OLDEST}");
        let options: Vec<_> =
            OPTIONS.into_iter().chain([architecture.as_str()]).map(|o| CString::new(o).unwrap_or_default()).collect();
        let options: Vec<*const c_char> = options.iter().map(|o| o.as_ptr()).collect();
        let mut program: Handle = null_mut();
        call!(self.nvrtc, "nvrtcCreateProgram",
            &mut program => *mut Handle, code.as_ptr() => *const c_char, c"silk.cu".as_ptr() => *const c_char, 0 => c_int,
            null() => *const *const c_char, null() => *const *const c_char)?;
        let compiled = call!(self.nvrtc, "nvrtcCompileProgram",
            program => Handle, options.len() as c_int => c_int, options.as_ptr() => *const *const c_char);
        let result = compiled.and_then(|()| self.assembly(program)).map_err(|e| format!("{e}\n{}", self.log(program).unwrap_or_default()));
        call!(self.nvrtc, "nvrtcDestroyProgram", &mut program => *mut Handle)?;
        result
    }

    /// The program in NVIDIA's assembly, PTX, as a C string. Every driver from that version of the compiler on makes it
    /// into what its own card runs.
    fn assembly(&self, program: Handle) -> Result<Vec<u8>, String> {
        let mut size = 0usize;
        call!(self.nvrtc, "nvrtcGetPTXSize", program => Handle, &mut size => *mut usize)?;
        let mut text = vec![0u8; size];
        call!(self.nvrtc, "nvrtcGetPTX", program => Handle, text.as_mut_ptr() => *mut u8)?;
        Ok(text)
    }

    fn log(&self, program: Handle) -> Result<String, String> {
        let mut size = 0usize;
        call!(self.nvrtc, "nvrtcGetProgramLogSize", program => Handle, &mut size => *mut usize)?;
        let mut log = vec![0u8; size + 1];
        call!(self.nvrtc, "nvrtcGetProgramLog", program => Handle, log.as_mut_ptr() => *mut u8)?;
        Ok(String::from_utf8_lossy(&log).trim_end_matches('\0').chars().take(4000).collect())
    }
}

/// The kernel that decides about the part of a graph with this handle.
pub const CONDITION: &str = r#"extern "C" __device__ __cudart_builtin__ void CUDARTAPI cudaGraphSetConditional(unsigned long long handle, unsigned int value);
extern "C" __global__ void silk(unsigned long long handle, const unsigned int* flag) { if (*flag) cudaGraphSetConditional(handle, 1); }
"#;
