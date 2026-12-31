//! Work the card replays by itself. The NeDO reference captures its whole time step as a CUDA graph, in which a search is
//! a part that runs only when a number on the card says so; here the graph is made of the same work the other ways to
//! the GPU are handed.

use crate::card::{call, Card, Handle};
use crate::{Buffer, Groups};
use libloading::{Library, Symbol};
use std::ffi::{c_int, c_uint, c_ulonglong};
use std::ptr::{null, null_mut};

/// A piece of work. A condition holds for everything up to its end.
#[derive(Clone, PartialEq)]
pub enum Op {
    /// The program, and where its buffers start in [Work::buffers].
    Run { program: usize, first: usize, groups: Groups },
    Copy { from: u64, to: u64, bytes: u64 },
    If(u64),
    EndIf,
}

#[derive(Clone, Default, PartialEq)]
pub struct Work {
    pub ops: Vec<Op>,
    pub buffers: Vec<Buffer>,
}

/// CUDA_KERNEL_NODE_PARAMS_v2.
#[repr(C)]
struct KernelNode {
    function: Handle,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    shared_bytes: c_uint,
    parameters: *mut Handle,
    extra: *mut Handle,
    kernel: Handle,
    context: Handle,
}

/// One side of a CUDA_MEMCPY3D.
#[repr(C)]
struct CopySide {
    place: [usize; 4],
    memory_type: c_int,
    host: Handle,
    device: u64,
    array: Handle,
    reserved: Handle,
    pitch: usize,
    height: usize,
}

/// CUDA_MEMCPY3D.
#[repr(C)]
struct CopyNode {
    from: CopySide,
    to: CopySide,
    width: usize,
    height: usize,
    depth: usize,
}

/// CUgraphNodeParams, for a conditional node.
#[repr(C)]
struct ConditionalNode {
    node_type: c_int,
    reserved0: [c_int; 3],
    handle: u64,
    condition_type: c_int,
    size: c_uint,
    bodies: *mut Handle,
    context: Handle,
    unused: [u64; 25],
    reserved2: u64,
}

const DEVICE_MEMORY: c_int = 2;
const CONDITIONAL: c_int = 13;
const IF: c_int = 0;
/// The condition is taken back to its default, not to run, whenever the graph is launched.
const ASSIGN_DEFAULT: c_uint = 1;

const _: () = {
    assert!(size_of::<KernelNode>() == 72);
    assert!(size_of::<CopyNode>() == 200);
    assert!(size_of::<ConditionalNode>() == 256);
};

pub struct Graph {
    pub work: Work,
    graph: Handle,
    replayed: Handle,
}

/// A graph, or a conditional part of one, that nodes are added to one after another.
struct Chain {
    graph: Handle,
    last: Handle,
}

impl Chain {
    /// What the next node waits for: the last one, where there is one.
    fn before(&self) -> (*const Handle, usize) {
        if self.last.is_null() { (null(), 0) } else { (&self.last, 1) }
    }
}

impl Graph {
    pub fn of(card: &Card, work: Work) -> Result<Self, String> {
        let mut graph: Handle = null_mut();
        call!(card.cuda, "cuGraphCreate", &mut graph => *mut Handle, 0 => c_uint)?;
        // Every condition's handle belongs to the whole graph; its nodes go into its part.
        let mut chains = vec![Chain { graph, last: null_mut() }];
        for op in &work.ops {
            let chain = chains.last_mut().ok_or("a condition ends that never began")?;
            match *op {
                Op::Run { program, first, groups } => {
                    let program = &card.programs[program];
                    let (kernel, grid) = card.blocks(program, groups);
                    let counts = if let Groups::Counted(counts) = groups { counts } else { 0 };
                    let mut parameters = [work.buffers[first..].as_ptr() as Handle, &counts as *const u64 as Handle];
                    kernel_node(card, chain, kernel, grid, program.workgroup, &mut parameters).map_err(|e| format!("{}: {e}", program.label))?;
                }
                Op::Copy { from, to, bytes } => copy_node(card, chain, from, to, bytes)?,
                Op::If(flag) => {
                    let part = conditional_node(card, graph, chain, flag)?;
                    chains.push(Chain { graph: part, last: null_mut() });
                }
                Op::EndIf => {
                    chains.pop();
                }
            }
        }
        if chains.len() != 1 {
            return Err("a condition has no end".into());
        }
        let mut replayed: Handle = null_mut();
        call!(card.cuda, "cuGraphInstantiateWithFlags", &mut replayed => *mut Handle, graph => Handle, 0 => c_ulonglong)?;
        Ok(Self { work, graph, replayed })
    }

    pub fn launch(&self, cuda: &Library, stream: Handle) -> Result<(), String> {
        call!(cuda, "cuGraphLaunch", self.replayed => Handle, stream => Handle)
    }

    pub fn destroy(self, cuda: &Library) -> Result<(), String> {
        call!(cuda, "cuGraphExecDestroy", self.replayed => Handle)?;
        call!(cuda, "cuGraphDestroy", self.graph => Handle)
    }
}

fn kernel_node(
    card: &Card,
    chain: &mut Chain,
    function: Handle,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    parameters: &mut [Handle],
) -> Result<(), String> {
    let node = KernelNode {
        function,
        grid,
        block,
        shared_bytes: 0,
        parameters: parameters.as_mut_ptr(),
        extra: null_mut(),
        kernel: null_mut(),
        context: null_mut(),
    };
    let (before, count) = chain.before();
    let mut added: Handle = null_mut();
    call!(card.cuda, "cuGraphAddKernelNode_v2",
        &mut added => *mut Handle, chain.graph => Handle, before => *const Handle, count => usize, &node => *const KernelNode)?;
    chain.last = added;
    Ok(())
}

fn copy_node(card: &Card, chain: &mut Chain, from: u64, to: u64, bytes: u64) -> Result<(), String> {
    let side = |device| CopySide {
        place: [0; 4],
        memory_type: DEVICE_MEMORY,
        host: null_mut(),
        device,
        array: null_mut(),
        reserved: null_mut(),
        pitch: bytes as usize,
        height: 1,
    };
    let node = CopyNode { from: side(from), to: side(to), width: bytes as usize, height: 1, depth: 1 };
    let (before, count) = chain.before();
    let mut added: Handle = null_mut();
    call!(card.cuda, "cuGraphAddMemcpyNode",
        &mut added => *mut Handle, chain.graph => Handle, before => *const Handle, count => usize, &node => *const CopyNode,
        card.context => Handle)?;
    chain.last = added;
    Ok(())
}

/// Adds a part to [whole] that runs when the number at [flag] is not zero, and gives the graph that is that part.
fn conditional_node(card: &Card, whole: Handle, chain: &mut Chain, flag: u64) -> Result<Handle, String> {
    let mut handle = 0u64;
    call!(card.cuda, "cuGraphConditionalHandleCreate",
        &mut handle => *mut u64, whole => Handle, card.context => Handle, 0 => c_uint, ASSIGN_DEFAULT => c_uint)?;
    let mut parameters = [&handle as *const u64 as Handle, &flag as *const u64 as Handle];
    kernel_node(card, chain, card.condition, [1; 3], [1; 3], &mut parameters)?;
    let mut node = ConditionalNode {
        node_type: CONDITIONAL,
        reserved0: [0; 3],
        handle,
        condition_type: IF,
        size: 1,
        bodies: null_mut(),
        context: card.context,
        unused: [0; 25],
        reserved2: 0,
    };
    let (before, count) = chain.before();
    let mut added: Handle = null_mut();
    call!(card.cuda, "cuGraphAddNode_v2",
        &mut added => *mut Handle, chain.graph => Handle, before => *const Handle, null() => *const u8, count => usize,
        &mut node => *mut ConditionalNode)?;
    chain.last = added;
    if node.bodies.is_null() {
        return Err("a conditional node came without its part".into());
    }
    Ok(unsafe { *node.bodies })
}
