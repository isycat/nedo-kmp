//! The translated programs on the processor, compiled by the machine's own C++ compiler. This proves the translation on
//! machines without a card; it says nothing about speed.

use crate::translate::Translated;
use crate::{add_time, Buffer, Groups, Kept, Read, Runner};
use libloading::Library;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::HashMap;
use std::ffi::{c_char, CString};
use std::path::PathBuf;
use std::process::Command;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

type Entry = unsafe extern "C" fn(*const Buffer, *const c_char, u32, u32, u32, u32, u32);

struct Program {
    entry: Entry,
    label: CString,
    _library: Library,
}

/// One run of a program, which the threads take workgroups of.
struct Work {
    entry: Entry,
    label: *const c_char,
    buffers: *const Buffer,
    groups: [u32; 3],
    next: AtomicU32,
}

// The thread that hands work out waits for it, so what the pointers point at stays.
unsafe impl Send for Work {}
unsafe impl Sync for Work {}

impl Work {
    fn all(&self) -> u32 {
        self.groups.iter().product()
    }

    fn take(&self) {
        let (all, [x, y, z]) = (self.all(), self.groups);
        let some = (all / 64).max(1);
        loop {
            let first = self.next.fetch_add(some, Ordering::Relaxed);
            if first >= all {
                return;
            }
            unsafe { (self.entry)(self.buffers, self.label, x, y, z, first, (first + some).min(all)) };
        }
    }
}

pub struct Processor {
    kept: Kept,
    compiler: String,
    /// How products, quotients and roots round: exactly, or loosely as a card may.
    rounding: &'static str,
    card_too: Option<crate::card::Compiler>,
    memory: HashMap<u64, Layout>,
    programs: Vec<Program>,
    threads: Vec<Sender<Arc<Work>>>,
    finished: Receiver<()>,
    times: Option<Vec<(String, u64, u64)>>,
    /// For every condition that work is under, whether it holds.
    conditions: Vec<bool>,
}

const FLAGS: [&str; 9] =
    ["-std=c++17", "-O2", "-march=native", "-ffp-contract=off", "-fno-strict-aliasing", "-fPIC", "-shared", "-xc++", "-w"];

impl Processor {
    pub fn open(kept: Kept) -> Result<Self, String> {
        let (done, finished) = channel();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let threads = (0..threads)
            .map(|_| {
                let (send, receive) = channel::<Arc<Work>>();
                let done = done.clone();
                std::thread::spawn(move || {
                    for work in receive {
                        work.take();
                        drop(work);
                        if done.send(()).is_err() {
                            return;
                        }
                    }
                });
                send
            })
            .collect();
        // With NVIDIA's compiler at hand every program is shown to it as well, for the card it names.
        let card_too = match std::env::var("NEDO_CUDA_CHECK") {
            Ok(architecture) => Some(crate::card::Compiler::open(architecture)?),
            Err(_) => None,
        };
        let compiler = std::env::var("CXX").unwrap_or("g++".into());
        let rounding = if std::env::var("NEDO_CUDA_ROUNDING").is_ok_and(|r| r == "loose") { "-DLOOSE" } else { "-ULOOSE" };
        Ok(Self { kept, compiler, rounding, card_too, memory: HashMap::new(), programs: Vec::new(), threads, finished, times: None, conditions: Vec::new() })
    }
}

impl Runner for Processor {
    fn name(&self) -> String {
        "CUDA programs on the processor".into()
    }

    fn memory(&self) -> u64 {
        2 << 30
    }

    fn buffer(&mut self, bytes: u64) -> Result<u64, String> {
        let layout = Layout::from_size_align(bytes.max(1) as usize, 256).map_err(|e| e.to_string())?;
        let data = unsafe { alloc_zeroed(layout) } as u64;
        if data == 0 {
            return Err(format!("no room for {bytes} bytes"));
        }
        self.memory.insert(data, layout);
        Ok(data)
    }

    fn free(&mut self, data: u64) {
        if let Some(layout) = self.memory.remove(&data) {
            unsafe { dealloc(data as *mut u8, layout) };
        }
    }

    fn write(&mut self, to: u64, data: &[u8]) -> Result<(), String> {
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), to as *mut u8, data.len()) };
        Ok(())
    }

    fn copy(&mut self, from: u64, to: u64, bytes: u64) -> Result<(), String> {
        if self.conditions.contains(&false) {
            return Ok(());
        }
        unsafe { std::ptr::copy(from as *const u8, to as *mut u8, bytes as usize) };
        Ok(())
    }

    fn program(&mut self, label: &str, program: &Translated) -> Result<usize, String> {
        if let Some(compiler) = &self.card_too {
            let binary = self.kept.file(&compiler.how(), &program.code, |file| {
                std::fs::write(file, compiler.compile(&program.code)?).map_err(|e| e.to_string())
            })?;
            if let Ok(shown) = std::env::var("NEDO_CUDA_SHOW") {
                let name = format!("{shown}/{label}-{}", binary.file_name().unwrap_or_default().to_string_lossy());
                std::fs::write(format!("{name}.cu"), &program.code).map_err(|e| e.to_string())?;
                std::fs::copy(binary, format!("{name}.cubin")).map_err(|e| e.to_string())?;
            }
        }
        let file = self.kept.file(&format!("{} {FLAGS:?} {}", self.compiler, self.rounding), &program.code, |file| {
            let code = PathBuf::from(format!("{}.cpp", file.display()));
            std::fs::write(&code, &program.code).map_err(|e| e.to_string())?;
            let made = Command::new(&self.compiler).args(FLAGS).arg(self.rounding).arg(&code).arg("-o").arg(file).output().map_err(|e| e.to_string())?;
            if !made.status.success() {
                return Err(format!("{}\n{}", code.display(), String::from_utf8_lossy(&made.stderr).chars().take(4000).collect::<String>()));
            }
            std::fs::remove_file(&code).map_err(|e| e.to_string())
        })?;
        let library = unsafe { Library::new(&file) }.map_err(|e| e.to_string())?;
        let entry = *unsafe { library.get::<Entry>(b"silk\0") }.map_err(|e| e.to_string())?;
        self.programs.push(Program { entry, label: CString::new(label).unwrap_or_default(), _library: library });
        Ok(self.programs.len() - 1)
    }

    fn begin_if(&mut self, flag: u64) -> Result<(), String> {
        self.conditions.push(unsafe { *(flag as *const u32) } != 0);
        Ok(())
    }

    fn end_if(&mut self) -> Result<(), String> {
        self.conditions.pop().map(|_| ()).ok_or("no condition ends here".into())
    }

    /// Everything has run already.
    fn submit(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn run(&mut self, program: usize, buffers: &[Buffer], groups: Groups) -> Result<(), String> {
        let groups = match groups {
            Groups::Set(groups) => groups,
            Groups::Counted(counts) => unsafe { *(counts as *const [u32; 3]) },
        };
        if self.conditions.contains(&false) || groups.contains(&0) {
            return Ok(());
        }
        let program = self.programs.get(program).ok_or("no such program")?;
        let start = Instant::now();
        let next = AtomicU32::new(0);
        let work = Arc::new(Work { entry: program.entry, label: program.label.as_ptr(), buffers: buffers.as_ptr(), groups, next });
        let threads = self.threads.len().min(work.all() as usize);
        for thread in &self.threads[..threads] {
            thread.send(work.clone()).map_err(|_| "a thread is gone")?;
        }
        for _ in 0..threads {
            self.finished.recv().map_err(|_| "the threads are gone")?;
        }
        if let Some(times) = &mut self.times {
            add_time(times, &program.label.to_string_lossy(), start.elapsed().as_nanos() as u64);
        }
        Ok(())
    }

    fn read(&mut self, from: u64, bytes: u64) -> Result<Read, String> {
        let bytes = bytes as usize;
        let copy = unsafe { std::slice::from_raw_parts(from as *const u8, bytes) }.to_vec().into_boxed_slice();
        Ok(Read { data: Box::into_raw(copy) as *mut u8, bytes, event: null_mut() })
    }

    fn arrived(&mut self, _read: &Read) -> Result<bool, String> {
        Ok(true)
    }

    fn done_with(&mut self, read: Read) {
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(read.data, read.bytes)) });
    }

    fn wait(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn time(&mut self, on: bool) {
        self.times = on.then(Vec::new);
    }

    fn times(&mut self) -> Result<Vec<(String, u64, u64)>, String> {
        Ok(self.times.as_mut().map(std::mem::take).unwrap_or_default())
    }
}

impl Drop for Processor {
    fn drop(&mut self) {
        for (data, layout) in self.memory.drain() {
            unsafe { dealloc(data as *mut u8, layout) };
        }
    }
}
