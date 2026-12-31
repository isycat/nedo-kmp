//! Runs the solver's WGSL programs through CUDA, or, where there is no card, runs the same translated programs on the
//! processor. The tests load this library and call the functions below; every pointer they get goes back to one of them.

mod card;
mod graph;
mod processor;
mod translate;

use std::collections::hash_map::DefaultHasher;
use std::ffi::{c_char, c_void, CStr, CString};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::ptr::null_mut;

/// A buffer as the programs take it: where it is and how long.
#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
pub struct Buffer {
    data: u64,
    bytes: u64,
}

/// How many workgroups a program runs in: a number of them along x, y and z, or as many as the three numbers at an address
/// say when the work gets there.
#[derive(Clone, Copy, PartialEq)]
enum Groups {
    Set([u32; 3]),
    Counted(u64),
}

/// What runs the programs. Everything runs in the order given; nothing waits unless its name says so.
trait Runner {
    fn name(&self) -> String;
    fn memory(&self) -> u64;
    /// Zeroed memory.
    fn buffer(&mut self, bytes: u64) -> Result<u64, String>;
    fn free(&mut self, data: u64);
    fn write(&mut self, to: u64, data: &[u8]) -> Result<(), String>;
    fn copy(&mut self, from: u64, to: u64, bytes: u64) -> Result<(), String>;
    fn program(&mut self, label: &str, program: &translate::Translated) -> Result<usize, String>;
    fn run(&mut self, program: usize, buffers: &[Buffer], groups: Groups) -> Result<(), String>;
    /// What is run and copied from here to the matching [Runner::end_if] does nothing while the number at [flag] is zero.
    fn begin_if(&mut self, flag: u64) -> Result<(), String>;
    fn end_if(&mut self) -> Result<(), String>;
    /// Hands over what was run and copied since the last time.
    fn submit(&mut self) -> Result<(), String>;
    /// Starts a read. Its bytes are there once [Runner::arrived] says so.
    fn read(&mut self, from: u64, bytes: u64) -> Result<Read, String>;
    fn arrived(&mut self, read: &Read) -> Result<bool, String>;
    fn done_with(&mut self, read: Read);
    fn wait(&mut self) -> Result<(), String>;
    /// Whether to time every program from now on, which costs a little by itself.
    fn time(&mut self, on: bool);
    /// The label, the runs and the nanoseconds of every program timed since the last call, once all work is done.
    fn times(&mut self) -> Result<Vec<(String, u64, u64)>, String>;
}

pub struct Read {
    data: *mut u8,
    bytes: usize,
    event: *mut c_void,
}

pub struct Device {
    runner: Box<dyn Runner>,
    /// The first thing that went wrong, for [nedo_cuda_error].
    error: Option<CString>,
}

impl Device {
    fn keep<T>(&mut self, result: Result<T, String>) -> Option<T> {
        result.map_err(|e| self.error.get_or_insert_with(|| CString::new(e.replace('\0', " ")).unwrap_or_default())).ok()
    }
}

/// Where compiled programs are kept: beside this library, so that they go when it goes.
struct Kept(PathBuf);

impl Kept {
    /// The file for [code] built by [how], made by [make] unless it is there.
    fn file(&self, how: &str, code: &str, make: impl FnOnce(&Path) -> Result<(), String>) -> Result<PathBuf, String> {
        let mut hasher = DefaultHasher::new();
        (how, code).hash(&mut hasher);
        std::fs::create_dir_all(&self.0).map_err(|e| e.to_string())?;
        let file = self.0.join(format!("{:016x}", hasher.finish()));
        if !file.exists() {
            let half = file.with_extension(format!("{}", std::process::id()));
            make(&half)?;
            std::fs::rename(&half, &file).map_err(|e| e.to_string())?;
        }
        Ok(file)
    }
}

unsafe fn text<'a>(text: *const c_char) -> &'a str {
    CStr::from_ptr(text).to_str().unwrap_or("")
}

/// Opens the card, or with [on_processor] the processor, keeping compiled programs in the directory [kept]. Null where
/// it cannot, with the reason printed.
///
/// # Safety
/// [kept] is a C string.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_open(kept: *const c_char, on_processor: bool) -> *mut Device {
    let kept = Kept(PathBuf::from(text(kept)));
    let runner: Result<Box<dyn Runner>, String> = if on_processor {
        processor::Processor::open(kept).map(|r| Box::new(r) as _)
    } else {
        card::Card::open(kept).map(|r| Box::new(r) as _)
    };
    match runner {
        Ok(runner) => Box::into_raw(Box::new(Device { runner, error: None })),
        Err(error) => {
            eprintln!("CUDA: {error}");
            null_mut()
        }
    }
}

/// # Safety
/// [device] is one of [nedo_cuda_open], and is not used again.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_close(device: *mut Device) {
    drop(Box::from_raw(device));
}

/// What went wrong first, or null. It stays the device's.
///
/// # Safety
/// [device] is open.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_error(device: *mut Device) -> *const c_char {
    (*device).error.as_ref().map_or(std::ptr::null(), |e| e.as_ptr())
}

/// The device's name, for [nedo_cuda_free_text] afterwards.
///
/// # Safety
/// [device] is open.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_name(device: *mut Device) -> *mut c_char {
    CString::new((*device).runner.name()).unwrap_or_default().into_raw()
}

/// # Safety
/// [text] came from this library.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_free_text(text: *mut c_char) {
    drop(CString::from_raw(text));
}

/// # Safety
/// [device] is open.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_memory(device: *mut Device) -> u64 {
    (*device).runner.memory()
}

/// The address of zeroed memory, or 0.
///
/// # Safety
/// [device] is open.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_buffer(device: *mut Device, bytes: u64) -> u64 {
    let made = (*device).runner.buffer(bytes);
    (*device).keep(made).unwrap_or(0)
}

/// # Safety
/// [data] is of [nedo_cuda_buffer] and is not used again.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_free(device: *mut Device, data: u64) {
    (*device).runner.free(data);
}

/// # Safety
/// [bytes] bytes can be read at [data] and written at [to], an address inside a buffer.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_write(device: *mut Device, to: u64, data: *const u8, bytes: u64) {
    let done = (*device).runner.write(to, std::slice::from_raw_parts(data, bytes as usize));
    (*device).keep(done);
}

/// # Safety
/// Both addresses have [bytes] bytes inside their buffers.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_copy(device: *mut Device, from: u64, to: u64, bytes: u64) {
    let done = (*device).runner.copy(from, to, bytes);
    (*device).keep(done);
}

/// The number of the program at [entry] of the WGSL in [code], or -1.
///
/// # Safety
/// [device] is open and the texts are C strings.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_program(device: *mut Device, label: *const c_char, code: *const c_char, entry: *const c_char) -> i32 {
    let label = text(label);
    let made = translate::translate(text(code), text(entry))
        .and_then(|t| (*device).runner.program(label, &t))
        .map_err(|e| format!("{label}: {e}"));
    (*device).keep(made).map_or(-1, |p| p as i32)
}

/// Runs [program] on [count] buffers, one for each binding, in [x] by [y] workgroups.
///
/// # Safety
/// The buffers are the ones the program was written for, and stay until the work is done.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_run(device: *mut Device, program: i32, buffers: *const Buffer, count: u32, x: u32, y: u32) {
    let done = (*device).runner.run(program as usize, std::slice::from_raw_parts(buffers, count as usize), Groups::Set([x, y, 1]));
    (*device).keep(done);
}

/// As [nedo_cuda_run], in as many workgroups as the three numbers at [counts] say when the card gets there.
///
/// # Safety
/// As there, and [counts] is an address inside a buffer.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_run_counted(device: *mut Device, program: i32, buffers: *const Buffer, count: u32, counts: u64) {
    let done = (*device).runner.run(program as usize, std::slice::from_raw_parts(buffers, count as usize), Groups::Counted(counts));
    (*device).keep(done);
}

/// Work handed over from here to the matching [nedo_cuda_end_if] does nothing while the number at [flag] is zero.
///
/// # Safety
/// [flag] is an address inside a buffer.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_begin_if(device: *mut Device, flag: u64) {
    let done = (*device).runner.begin_if(flag);
    (*device).keep(done);
}

/// # Safety
/// [device] is open.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_end_if(device: *mut Device) {
    let done = (*device).runner.end_if();
    (*device).keep(done);
}

/// Starts what was run and copied since the last call. Nothing of it starts before.
///
/// # Safety
/// [device] is open.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_submit(device: *mut Device) {
    let done = (*device).runner.submit();
    (*device).keep(done);
}

/// Starts to read [bytes] bytes at [from], or gives null.
///
/// # Safety
/// The address has [bytes] bytes inside its buffer.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_read(device: *mut Device, from: u64, bytes: u64) -> *mut Read {
    let read = (*device).runner.read(from, bytes);
    (*device).keep(read).map_or(null_mut(), |r| Box::into_raw(Box::new(r)))
}

/// What a read brought, or null while it is under way.
///
/// # Safety
/// [read] is of [nedo_cuda_read].
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_arrived(device: *mut Device, read: *mut Read) -> *const u8 {
    let arrived = (*device).runner.arrived(&*read);
    if (*device).keep(arrived).unwrap_or(false) { (*read).data } else { std::ptr::null() }
}

/// # Safety
/// [read] is of [nedo_cuda_read], has arrived, and is not used again.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_done_with(device: *mut Device, read: *mut Read) {
    (*device).runner.done_with(*Box::from_raw(read));
}

/// Waits until everything handed over is done.
///
/// # Safety
/// [device] is open.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_wait(device: *mut Device) {
    let done = (*device).runner.wait();
    (*device).keep(done);
}

/// # Safety
/// [device] is open.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_time(device: *mut Device, on: bool) {
    (*device).runner.time(on);
}

/// Waits, and gives a line for every program timed since the last call: its nanoseconds, its runs and its label, with
/// spaces between. For [nedo_cuda_free_text] afterwards.
///
/// # Safety
/// [device] is open.
#[no_mangle]
pub unsafe extern "C" fn nedo_cuda_times(device: *mut Device) -> *mut c_char {
    let times = (*device).runner.times();
    let times = (*device).keep(times).unwrap_or_default();
    let lines: Vec<_> = times.iter().map(|(label, runs, nanoseconds)| format!("{nanoseconds} {runs} {label}")).collect();
    CString::new(lines.join("\n")).unwrap_or_default().into_raw()
}

/// Adds one run of [label] to [times].
fn add_time(times: &mut Vec<(String, u64, u64)>, label: &str, nanoseconds: u64) {
    match times.iter_mut().find(|t| t.0 == label) {
        Some(time) => {
            time.1 += 1;
            time.2 += nanoseconds;
        }
        None => times.push((label.into(), 1, nanoseconds)),
    }
}
