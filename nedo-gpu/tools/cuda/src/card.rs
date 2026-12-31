//! The translated programs on an NVIDIA card. The driver's libcuda and NVIDIA's compiler, libnvrtc, are found when this
//! runs, so building it needs neither.

use crate::translate::Translated;
use crate::graph::{Graph, Op, Work};
use crate::{add_time, Buffer, Groups, Kept, Read, Runner};
use libloading::{Library, Symbol};
use std::collections::HashSet;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr::{null, null_mut};

pub type Handle = *mut c_void;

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
pub(crate) use call;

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

/// NVIDIA's compiler, for one kind of card.
pub struct Compiler {
    nvrtc: Library,
    architecture: String,
}

/// Division and roots as Vulkan and WebGPU have them, which ask for less than the last bit.
const OPTIONS: [&str; 5] = ["--std=c++17", "--ftz=true", "--prec-div=false", "--prec-sqrt=false", "--fmad=true"];

impl Compiler {
    pub fn open(architecture: String) -> Result<Self, String> {
        let nvrtc = library("NEDO_NVRTC", &["libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so", "nvrtc64_120_0.dll"])?;
        Ok(Self { nvrtc, architecture })
    }

    /// What the result depends on besides the code.
    pub fn how(&self) -> String {
        format!("{} {OPTIONS:?}", self.architecture)
    }

    pub fn compile(&self, code: &str) -> Result<Vec<u8>, String> {
        let code = CString::new(code).map_err(|e| e.to_string())?;
        let architecture = format!("--gpu-architecture={}", self.architecture);
        let options: Vec<_> =
            OPTIONS.into_iter().chain([architecture.as_str()]).map(|o| CString::new(o).unwrap_or_default()).collect();
        let options: Vec<*const c_char> = options.iter().map(|o| o.as_ptr()).collect();
        let mut program: Handle = null_mut();
        call!(self.nvrtc, "nvrtcCreateProgram",
            &mut program => *mut Handle, code.as_ptr() => *const c_char, c"silk.cu".as_ptr() => *const c_char, 0 => c_int,
            null() => *const *const c_char, null() => *const *const c_char)?;
        let compiled = call!(self.nvrtc, "nvrtcCompileProgram",
            program => Handle, options.len() as c_int => c_int, options.as_ptr() => *const *const c_char);
        let result = compiled.and_then(|()| self.binary(program)).map_err(|e| format!("{e}\n{}", self.log(program).unwrap_or_default()));
        call!(self.nvrtc, "nvrtcDestroyProgram", &mut program => *mut Handle)?;
        result
    }

    fn binary(&self, program: Handle) -> Result<Vec<u8>, String> {
        let mut size = 0usize;
        call!(self.nvrtc, "nvrtcGetCUBINSize", program => Handle, &mut size => *mut usize)?;
        let mut binary = vec![0u8; size];
        call!(self.nvrtc, "nvrtcGetCUBIN", program => Handle, binary.as_mut_ptr() => *mut u8)?;
        Ok(binary)
    }

    fn log(&self, program: Handle) -> Result<String, String> {
        let mut size = 0usize;
        call!(self.nvrtc, "nvrtcGetProgramLogSize", program => Handle, &mut size => *mut usize)?;
        let mut log = vec![0u8; size + 1];
        call!(self.nvrtc, "nvrtcGetProgramLog", program => Handle, log.as_mut_ptr() => *mut u8)?;
        Ok(String::from_utf8_lossy(&log).trim_end_matches('\0').chars().take(4000).collect())
    }
}

/// A program on the card: a kernel for a set number of workgroups, and one for work that the card counts.
pub struct Program {
    pub function: Handle,
    pub counted: Handle,
    pub label: String,
    pub workgroup: [u32; 3],
}

/// The kernel that decides about the part of a graph with this handle.
const CONDITION: &str = r#"extern "C" __device__ __cudart_builtin__ void CUDARTAPI cudaGraphSetConditional(unsigned long long handle, unsigned int value);
extern "C" __global__ void silk(unsigned long long handle, const unsigned int* flag) { if (*flag) cudaGraphSetConditional(handle, 1); }
"#;

/// A program that does nothing, to see how much of a program's time is the way from one to the next.
const NOTHING: &str = "extern \"C\" __global__ void silk() {}\n";
/// How often it runs for that.
const NOTHINGS: usize = 201;

type Launch =
    unsafe extern "C" fn(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut Handle, *mut Handle) -> c_int;

pub struct Card {
    pub cuda: Library,
    launch: Launch,
    compiler: Compiler,
    kept: Kept,
    name: String,
    memory: u64,
    /// How many processors the card has, each of which works on several workgroups at once.
    processors: u32,
    pub context: Handle,
    stream: Handle,
    buffers: HashSet<u64>,
    pub programs: Vec<Program>,
    /// See [CONDITION].
    pub condition: Handle,
    /// What was handed over since the last [Runner::submit].
    work: Work,
    /// Work that was handed over once, and what the card replays of work that came again. None when it should not.
    graphs: Option<(Vec<Work>, Vec<Graph>)>,
    /// Two events around every run since the last look, while runs are timed.
    timed: Option<Vec<(usize, Handle, Handle)>>,
    /// How often work was replayed as a graph, and how often handed over piece by piece.
    replayed: u64,
    launched: u64,
}

/// Lanes that one of the card's processors keeps on their way at once, as the NeDO reference reckons, and the most workgroups.
const LANES_AT_ONCE: u32 = 1536;
const GROUPS_AT_ONCE: u32 = 32;
/// How much work is remembered to see whether it comes again, and how much of it as graphs.
const REMEMBERED: usize = 8;
const MULTIPROCESSOR_COUNT: c_int = 16;
const COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const COMPUTE_CAPABILITY_MINOR: c_int = 76;
const NOT_READY: c_int = 600;

impl Card {
    pub fn open(kept: Kept) -> Result<Self, String> {
        let cuda = library("NEDO_LIBCUDA", &["libcuda.so.1", "nvcuda.dll"])?;
        call!(cuda, "cuInit", 0 => c_uint)?;
        let mut device: c_int = 0;
        call!(cuda, "cuDeviceGet", &mut device => *mut c_int, 0 => c_int)?;
        let mut name = [0 as c_char; 256];
        call!(cuda, "cuDeviceGetName", name.as_mut_ptr() => *mut c_char, 256 => c_int, device => c_int)?;
        let (mut major, mut minor, mut processors, mut memory) = (0, 0, 0, 0usize);
        call!(cuda, "cuDeviceGetAttribute", &mut major => *mut c_int, COMPUTE_CAPABILITY_MAJOR => c_int, device => c_int)?;
        call!(cuda, "cuDeviceGetAttribute", &mut minor => *mut c_int, COMPUTE_CAPABILITY_MINOR => c_int, device => c_int)?;
        call!(cuda, "cuDeviceGetAttribute", &mut processors => *mut c_int, MULTIPROCESSOR_COUNT => c_int, device => c_int)?;
        call!(cuda, "cuDeviceTotalMem_v2", &mut memory => *mut usize, device => c_int)?;
        let (mut context, mut stream): (Handle, Handle) = (null_mut(), null_mut());
        call!(cuda, "cuDevicePrimaryCtxRetain", &mut context => *mut Handle, device => c_int)?;
        call!(cuda, "cuCtxSetCurrent", context => Handle)?;
        call!(cuda, "cuStreamCreate", &mut stream => *mut Handle, 0 => c_uint)?;
        let launch = *unsafe { cuda.get::<Launch>(b"cuLaunchKernel\0") }.map_err(|e| e.to_string())?;
        let graphs = std::env::var("NEDO_CUDA_GRAPHS").as_deref() != Ok("off");
        let mut card = Self {
            cuda,
            launch,
            compiler: Compiler::open(format!("sm_{major}{minor}"))?,
            kept,
            name: format!("CUDA ({})", unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy()),
            memory: memory as u64,
            processors: processors as u32,
            context,
            stream,
            buffers: HashSet::new(),
            programs: Vec::new(),
            condition: null_mut(),
            work: Work::default(),
            graphs: graphs.then(Default::default),
            timed: None,
            replayed: 0,
            launched: 0,
        };
        let condition = card.binary(CONDITION)?;
        card.condition = card.function(card.module(&condition)?, c"silk")?;
        Ok(card)
    }

    fn binary(&self, code: &str) -> Result<Vec<u8>, String> {
        let compiler = &self.compiler;
        let file = self.kept.file(&compiler.how(), code, |file| {
            std::fs::write(file, compiler.compile(code)?).map_err(|e| e.to_string())
        })?;
        std::fs::read(file).map_err(|e| e.to_string())
    }

    fn event(&self, flags: c_uint) -> Result<Handle, String> {
        let mut event = null_mut();
        call!(self.cuda, "cuEventCreate", &mut event => *mut Handle, flags => c_uint)?;
        call!(self.cuda, "cuEventRecord", event => Handle, self.stream => Handle)?;
        Ok(event)
    }

    fn release(&self, data: u64) -> Result<(), String> {
        call!(self.cuda, "cuMemFree_v2", data => u64)
    }

    fn forget(&self, event: Handle) -> Result<(), String> {
        call!(self.cuda, "cuEventDestroy_v2", event => Handle)
    }

    fn free_read(&self, read: &Read) -> Result<(), String> {
        self.forget(read.event)?;
        call!(self.cuda, "cuMemFreeHost", read.data as Handle => Handle)
    }

    fn module(&self, binary: &[u8]) -> Result<Handle, String> {
        let mut module: Handle = null_mut();
        call!(self.cuda, "cuModuleLoadData", &mut module => *mut Handle, binary.as_ptr() as *const c_void => *const c_void)?;
        Ok(module)
    }

    fn function(&self, module: Handle, name: &CStr) -> Result<Handle, String> {
        let mut function: Handle = null_mut();
        call!(self.cuda, "cuModuleGetFunction", &mut function => *mut Handle, module => Handle, name.as_ptr() => *const c_char)?;
        Ok(function)
    }

    /// The kernel for a run of [program], and how many blocks of it to launch. Those of counted work take turns at its
    /// workgroups, so there are as many as the card can work on at once.
    pub fn blocks(&self, program: &Program, groups: Groups) -> (Handle, [u32; 3]) {
        match groups {
            Groups::Set(groups) => (program.function, groups),
            Groups::Counted(_) => {
                let blocks = match program.workgroup.iter().product() {
                    1 => 1,
                    lanes => self.processors * (LANES_AT_ONCE / lanes).clamp(1, GROUPS_AT_ONCE),
                };
                (program.counted, [blocks, 1, 1])
            }
        }
    }

    /// Hands [work] to the card piece by piece. While runs are timed, it waits at every condition to see whether what
    /// follows is to run, so that no time is noted for what is not.
    fn launch(&mut self, work: &Work) -> Result<(), String> {
        let mut conditions = Vec::new();
        for op in &work.ops {
            let skipped = conditions.contains(&false);
            match *op {
                Op::If(flag) => {
                    let mut holds = 1u32;
                    if self.timed.is_some() && !skipped {
                        self.wait()?;
                        call!(self.cuda, "cuMemcpyDtoH_v2", &mut holds as *mut u32 as Handle => Handle, flag => u64, 4 => usize)?;
                    }
                    conditions.push(holds != 0);
                }
                Op::EndIf => {
                    conditions.pop();
                }
                _ if skipped => {}
                Op::Copy { from, to, bytes } => {
                    call!(self.cuda, "cuMemcpyDtoDAsync_v2", to => u64, from => u64, bytes as usize => usize, self.stream => Handle)?
                }
                Op::Run { program, first, groups } => self.launch_one(program, work.buffers[first..].as_ptr(), groups)?,
            }
        }
        Ok(())
    }

    fn launch_one(&mut self, number: usize, buffers: *const Buffer, groups: Groups) -> Result<(), String> {
        let program = &self.programs[number];
        let (kernel, [x, y, z]) = self.blocks(program, groups);
        let [a, b, c] = program.workgroup;
        let before = if self.timed.is_some() { Some(self.event(0)?) } else { None };
        let counts = if let Groups::Counted(counts) = groups { counts } else { 0 };
        let mut parameters = [buffers as Handle, &counts as *const u64 as Handle];
        let code = unsafe { (self.launch)(kernel, x, y, z, a, b, c, 0, self.stream, parameters.as_mut_ptr(), null_mut()) };
        if code != 0 {
            return Err(format!("{}: cuLaunchKernel failed with {code} for {x} by {y} workgroups", program.label));
        }
        if let Some(before) = before {
            let after = self.event(0)?;
            self.timed.get_or_insert_default().push((number, before, after));
        }
        Ok(())
    }

    /// How long a program that does nothing takes between two events, ms: the middle of many that follow each other as programs do.
    fn nothing(&mut self) -> Result<f32, String> {
        let nothing = self.function(self.module(&self.binary(NOTHING)?)?, c"silk")?;
        let mut none = [null_mut(); 2];
        let mut events = Vec::new();
        for _ in 0..NOTHINGS {
            let before = self.event(0)?;
            let code = unsafe { (self.launch)(nothing, 1, 1, 1, 1, 1, 1, 0, self.stream, none.as_mut_ptr(), null_mut()) };
            if code != 0 {
                return Err(format!("cuLaunchKernel failed with {code}"));
            }
            events.push((before, self.event(0)?));
        }
        self.wait()?;
        let mut times = events.into_iter().map(|(before, after)| self.elapsed(before, after)).collect::<Result<Vec<_>, _>>()?;
        times.sort_by(f32::total_cmp);
        Ok(times[NOTHINGS / 2])
    }

    /// The time between two events, ms, which are then forgotten.
    fn elapsed(&self, before: Handle, after: Handle) -> Result<f32, String> {
        let mut milliseconds = 0f32;
        call!(self.cuda, "cuEventElapsedTime", &mut milliseconds => *mut f32, before => Handle, after => Handle)?;
        self.forget(before)?;
        self.forget(after)?;
        Ok(milliseconds)
    }

    /// Has the card replay [work] if it came before, as the NeDO reference has it replay its steps. Says whether it did.
    fn replay(&mut self, work: &Work) -> Result<bool, String> {
        let Some((seen, graphs)) = &mut self.graphs else { return Ok(false) };
        if let Some(at) = graphs.iter().position(|graph| graph.work == *work) {
            // The latest is the likeliest to come again.
            graphs[..=at].rotate_right(1);
            graphs[0].launch(&self.cuda, self.stream)?;
            return Ok(true);
        }
        let Some(at) = seen.iter().position(|seen| seen == work) else {
            seen.insert(0, work.clone());
            seen.truncate(REMEMBERED);
            return Ok(false);
        };
        let again = seen.remove(at);
        let graph = match Graph::of(self, again) {
            Ok(graph) => graph,
            // To go on without would search in every place where a search can be, and its time would say nothing.
            Err(error) => return Err(format!("no graph of the work: {error} (NEDO_CUDA_GRAPHS=off goes without)")),
        };
        graph.launch(&self.cuda, self.stream)?;
        if let Some((_, graphs)) = &mut self.graphs {
            graphs.insert(0, graph);
            if graphs.len() > REMEMBERED {
                self.wait()?;
            }
        }
        if let Some((_, graphs)) = &mut self.graphs {
            graphs.drain(REMEMBERED.min(graphs.len())..).try_for_each(|graph| graph.destroy(&self.cuda))?;
        }
        Ok(true)
    }

    /// Forgets all graphs, as when a buffer they use goes. Nothing may be under way.
    fn forget_graphs(&mut self) -> Result<(), String> {
        let Some((seen, graphs)) = &mut self.graphs else { return Ok(()) };
        seen.clear();
        graphs.drain(..).try_for_each(|graph| graph.destroy(&self.cuda))
    }
}

impl Runner for Card {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn memory(&self) -> u64 {
        self.memory
    }

    fn buffer(&mut self, bytes: u64) -> Result<u64, String> {
        let mut data = 0u64;
        call!(self.cuda, "cuMemAlloc_v2", &mut data => *mut u64, bytes.max(4) as usize => usize)?;
        self.buffers.insert(data);
        call!(self.cuda, "cuMemsetD8Async", data => u64, 0 => u8, bytes.max(4) as usize => usize, self.stream => Handle)?;
        Ok(data)
    }

    fn free(&mut self, data: u64) {
        // Work that uses it may still be under way.
        if self.buffers.remove(&data) && self.wait().and_then(|()| self.forget_graphs()).and_then(|()| self.release(data)).is_err() {
            eprintln!("CUDA: could not free a buffer");
        }
    }

    fn write(&mut self, to: u64, data: &[u8]) -> Result<(), String> {
        // Ordinary memory is copied aside before this returns.
        call!(self.cuda, "cuMemcpyHtoDAsync_v2",
            to => u64, data.as_ptr() as *const c_void => *const c_void, data.len() => usize, self.stream => Handle)
    }

    fn copy(&mut self, from: u64, to: u64, bytes: u64) -> Result<(), String> {
        self.work.ops.push(Op::Copy { from, to, bytes });
        Ok(())
    }

    fn program(&mut self, label: &str, program: &Translated) -> Result<usize, String> {
        let module = self.module(&self.binary(&program.code)?)?;
        let function = self.function(module, c"silk")?;
        let counted = if program.counted { self.function(module, c"nedo_counted")? } else { null_mut() };
        self.programs.push(Program { function, counted, label: label.into(), workgroup: program.workgroup });
        Ok(self.programs.len() - 1)
    }

    fn run(&mut self, program: usize, buffers: &[Buffer], groups: Groups) -> Result<(), String> {
        let label = &self.programs.get(program).ok_or("no such program")?.label;
        match groups {
            Groups::Set(groups) if groups.contains(&0) => return Ok(()),
            Groups::Counted(_) if self.programs[program].counted.is_null() => return Err(format!("{label} cannot run in counted workgroups")),
            _ => {}
        }
        self.work.ops.push(Op::Run { program, first: self.work.buffers.len(), groups });
        self.work.buffers.extend_from_slice(buffers);
        Ok(())
    }

    fn begin_if(&mut self, flag: u64) -> Result<(), String> {
        self.work.ops.push(Op::If(flag));
        Ok(())
    }

    fn end_if(&mut self) -> Result<(), String> {
        self.work.ops.push(Op::EndIf);
        Ok(())
    }

    fn submit(&mut self) -> Result<(), String> {
        let mut work = std::mem::take(&mut self.work);
        // A replayed graph gives no times for its parts.
        let replayed = self.timed.is_none() && self.replay(&work)?;
        if !replayed {
            self.launch(&work)?;
        }
        *if replayed { &mut self.replayed } else { &mut self.launched } += 1;
        work.ops.clear();
        work.buffers.clear();
        self.work = work;
        Ok(())
    }

    fn read(&mut self, from: u64, bytes: u64) -> Result<Read, String> {
        let mut data: Handle = null_mut();
        call!(self.cuda, "cuMemAllocHost_v2", &mut data => *mut Handle, bytes as usize => usize)?;
        call!(self.cuda, "cuMemcpyDtoHAsync_v2", data => Handle, from => u64, bytes as usize => usize, self.stream => Handle)?;
        Ok(Read { data: data as *mut u8, bytes: bytes as usize, event: self.event(2)? })
    }

    fn arrived(&mut self, read: &Read) -> Result<bool, String> {
        let query: Symbol<unsafe extern "C" fn(Handle) -> c_int> =
            unsafe { self.cuda.get(b"cuEventQuery\0") }.map_err(|e| e.to_string())?;
        match unsafe { query(read.event) } {
            0 => Ok(true),
            NOT_READY => Ok(false),
            code => Err(format!("the card stopped with {code}")),
        }
    }

    fn done_with(&mut self, read: Read) {
        if let Err(error) = self.free_read(&read) {
            eprintln!("CUDA: {error}");
        }
    }

    fn wait(&mut self) -> Result<(), String> {
        call!(self.cuda, "cuStreamSynchronize", self.stream => Handle)
    }

    fn time(&mut self, on: bool) {
        self.timed = on.then(Vec::new);
    }

    fn times(&mut self) -> Result<Vec<(String, u64, u64)>, String> {
        self.wait()?;
        let mut times = Vec::new();
        for (program, before, after) in self.timed.as_mut().map(std::mem::take).unwrap_or_default() {
            let milliseconds = self.elapsed(before, after)?;
            add_time(&mut times, &self.programs[program].label, (milliseconds as f64 * 1e6) as u64);
        }
        match self.nothing() {
            Ok(milliseconds) => eprintln!("CUDA: a program that does nothing takes {:.2} us by the same clock", milliseconds * 1e3),
            Err(error) => eprintln!("CUDA: a program that does nothing could not be clocked: {error}"),
        }
        Ok(times)
    }
}

impl Drop for Card {
    fn drop(&mut self) {
        eprintln!("CUDA: {} pieces of work replayed as graphs, {} handed over piece by piece", self.replayed, self.launched);
        let freed = self.wait().and_then(|()| self.forget_graphs()).and_then(|()| self.buffers.iter().try_for_each(|&b| self.release(b)));
        if let Err(error) = freed {
            eprintln!("CUDA: {error}");
        }
    }
}
