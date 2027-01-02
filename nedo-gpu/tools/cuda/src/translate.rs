//! Turns one entry point of a WGSL module into C++ that both NVIDIA's compiler and the processor's take, statement by
//! statement, so that what runs through CUDA is the same program as everywhere else.

use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};
use naga::{
    AddressSpace, ArraySize, AtomicFunction, BinaryOperator, Block, BuiltIn, CollectiveOperation, Expression, Function, FunctionArgument, GatherMode, Handle, Literal,
    MathFunction, Module, RelationalFunction, Scalar, ScalarKind, Statement, SubgroupOperation, SwitchValue, Type, TypeInner, UnaryOperator, VectorSize,
};
use std::collections::HashSet;
use std::fmt::Write;

const PRELUDE: &str = include_str!("prelude.h");
/// The network as NeDO's own CUDA code has it, which is written in C++ to begin with.
const FUSED: &str = include_str!("fused.h");
/// What a request for one of its programs starts with. The numbers it wants defined follow.
const FUSED_MARK: &str = "// fused.h\n";

/// A program in C++, its workgroup's size, and whether it has a second way in for work that the card sizes.
pub struct Translated {
    pub code: String,
    pub workgroup: [u32; 3],
    pub counted: bool,
}

type Result<T> = std::result::Result<T, String>;

pub fn translate(wgsl: &str, entry: &str) -> Result<Translated> {
    if let Some(numbers) = wgsl.strip_prefix(FUSED_MARK) {
        return fused(numbers, entry);
    }
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| e.emit_to_string(wgsl))?;
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .map_err(|e| e.emit_to_string(wgsl))?;
    let index = module.entry_points.iter().position(|e| e.name == entry).ok_or_else(|| format!("no entry point {entry}"))?;
    let mut writer = Writer { module: &module, info: &info, out: String::from(PRELUDE) };
    writer.program(index)?;
    Ok(Translated { code: writer.out, workgroup: module.entry_points[index].workgroup_size, counted: true })
}

/// Every row of workgroups is a network of its own where NETWORKS_EACH says, a bit for each, which buffers hold something for
/// every network, one after another.
const ROWS: &str = r#"#ifdef NETWORKS_EACH
FN void one_of(const Buffers& buffers, Place place) {
    Buffers own = buffers;
    UNROLL for (u32 i = 0; i < SLOTS; i++) {
        if (!(NETWORKS_EACH >> i & 1)) continue;
        own.buffer[i].bytes /= place.groups.y;
        own.buffer[i].data = (char*)own.buffer[i].data + place.group.y * own.buffer[i].bytes;
    }
    program_of(own, place);
}
#else
FN void one_of(const Buffers& buffers, Place place) { program_of(buffers, place); }
#endif
"#;

/// The program [entry] of fused.h, for the [numbers] defined.
fn fused(numbers: &str, entry: &str) -> Result<Translated> {
    let number = |name: &str| {
        let mut words = numbers.lines().map(|line| line.split(' ')).filter(|words| words.clone().nth(1) == Some(name));
        words.next().and_then(|mut words| words.nth(2)?.parse::<u32>().ok()).ok_or_else(|| format!("fused.h needs {name}"))
    };
    let workgroup = [32 * number("WARPS")?, 1, 1];
    let name = entry.to_uppercase();
    let code = format!(
        "{PRELUDE}{numbers}\n#define {name}\n{}{FUSED}\n#define program_of {entry}\n{ROWS}{}",
        buffers(number("SLOTS")?),
        ways_in(workgroup, "", true, false),
    );
    Ok(Translated { code, workgroup, counted: false })
}

/// What a program is handed: where each of its buffers is, and how long.
fn buffers(slots: u32) -> String {
    format!("struct Buffer {{ void* data; unsigned long long bytes; }};\nstruct Buffers {{ Buffer buffer[{slots}]; }};\n")
}

/// The kernel for work whose workgroups an earlier program counted: however many blocks are launched take turns at them,
/// as the NeDO reference's narrow phase does with its pairs. With nothing to do they stop at once.
const COUNTED: &str = r#"extern "C" __global__ void nedo_counted(Buffers buffers, const u32* counts) {
    const vec<u32, 3> groups = {counts[0], counts[1], counts[2]};
    for (u32 g = blockIdx.x; g < groups.x * groups.y * groups.z; g += gridDim.x) {
        one_of(buffers, {{g % groups.x, g / groups.x % groups.y, g / groups.x / groups.y}, groups, {threadIdx.x, threadIdx.y, threadIdx.z}});
        wait_for_all();
    }
}
"#;

/// The ways into `one_of`: a CUDA kernel, another one for [counted] work, or a function that works a range of workgroups
/// on one of the processor's threads. There [spoil] fills what a workgroup shares, and [together] says that its
/// invocations wait for each other.
fn ways_in([x, y, z]: [u32; 3], spoil: &str, together: bool, counted: bool) -> String {
    let counted = if counted { COUNTED } else { "" };
    let (count, xy) = (x * y * z, x * y);
    let work = if together {
        format!("run_together({count}u, [](u32 i) {{ one(i); }});")
    } else {
        format!("for (u32 i = 0; i < {count}u; i++) one(i);")
    };
    format!(
        r#"#ifdef __CUDACC__
extern "C" __global__ void silk(Buffers buffers) {{
    one_of(buffers, {{{{blockIdx.x, blockIdx.y, blockIdx.z}}, {{gridDim.x, gridDim.y, gridDim.z}}, {{threadIdx.x, threadIdx.y, threadIdx.z}}}});
}}
{counted}#else
struct Held {{ const Buffers* buffers; vec<u32, 3> group, groups; }};
static thread_local Held held_by_thread;
static void one(u32 i) {{
    const Held& held = held_by_thread;
    one_of(*held.buffers, {{held.group, held.groups, {{i % {x}u, i / {x}u % {y}u, i / {xy}u}}}});
}}
extern "C" void silk(const Buffers* buffers, const char* name, u32 x, u32 y, u32 z, u32 first, u32 last) {{
    running = name;
    for (u32 g = first; g < last; g++) {{
        held_by_thread = {{buffers, {{g % x, g / x % y, g / x / y}}, {{x, y, z}}}};
{spoil}        {work}
    }}
}}
#endif
"#
    )
}

struct Writer<'a> {
    module: &'a Module,
    info: &'a ModuleInfo,
    out: String,
}

/// The function being written: which of its expressions have a variable by now, and where a `continue` goes.
struct Body<'a> {
    function: &'a Function,
    info: &'a naga::valid::FunctionInfo,
    named: HashSet<Handle<Expression>>,
    loops: Vec<usize>,
    count: usize,
}

fn size(size: VectorSize) -> usize {
    size as usize
}

const AXES: [&str; 4] = ["x", "y", "z", "w"];

impl<'a> Writer<'a> {
    fn program(&mut self, index: usize) -> Result<()> {
        for (handle, ty) in self.module.types.iter() {
            if let TypeInner::Struct { ref members, span } = ty.inner {
                if !swapped(ty) {
                    self.structure(handle, members, span)?;
                }
            }
        }
        let entry = &self.module.entry_points[index];
        let used = self.info.get_entry_point(index);
        let globals: Vec<_> = self.module.global_variables.iter().filter(|(h, _)| !used[*h].is_empty()).collect();

        // Numbers the program gets when it is loaded.
        for (handle, _) in self.module.overrides.iter() {
            let name = self.given(handle)?;
            writeln!(self.out, "#ifdef __CUDACC__\n__constant__ u32 {name};\n#else\nextern \"C\" {{ volatile u32 {name}; }}\n#endif").unwrap();
        }
        let mut context = String::from("struct Context {\n");
        for &(handle, variable) in &globals {
            let name = self.global(handle);
            match variable.space {
                AddressSpace::WorkGroup => {
                    let ty = self.ty(variable.ty)?;
                    writeln!(self.out, "WORKGROUP {ty} {name};").unwrap();
                }
                AddressSpace::Private => writeln!(context, "    {} {name};", self.ty(variable.ty)?).unwrap(),
                AddressSpace::Uniform => writeln!(context, "    {} {name};", self.ty(variable.ty)?).unwrap(),
                AddressSpace::Storage { .. } => match self.module.types[variable.ty].inner {
                    TypeInner::Array { size: ArraySize::Dynamic, .. } => writeln!(context, "    {} {name};", self.ty(variable.ty)?).unwrap(),
                    _ => writeln!(context, "    {}* {name};", self.ty(variable.ty)?).unwrap(),
                },
                other => return Err(format!("variables in {other:?} are not translated")),
            }
        }
        self.out.push_str(&context);
        self.out.push_str("};\n\n");
        for (handle, function) in self.module.functions.iter() {
            // A function whose variables this entry point does not have cannot be called by it either.
            let info = &self.info[handle];
            if self.module.global_variables.iter().all(|(h, _)| info[h].is_empty() || !used[h].is_empty()) {
                self.function(&format!("f{}_{}", handle.index(), plain(function.name.as_deref())), function, info)?;
            }
        }
        self.function("invocation", &entry.function, used)?;
        self.launch(entry, &globals)
    }

    fn given(&self, handle: Handle<naga::Override>) -> Result<String> {
        self.module.overrides[handle].name.clone().ok_or_else(|| "a number the program is given has no name".into())
    }

    /// What fills a context from a program's buffers, and the ways into the program.
    fn launch(&mut self, entry: &naga::EntryPoint, globals: &[(Handle<naga::GlobalVariable>, &naga::GlobalVariable)]) -> Result<()> {
        let mut bound: Vec<_> = globals.iter().filter_map(|(h, v)| v.binding.map(|b| (b.binding, *h, *v))).collect();
        bound.sort_by_key(|b| b.0);
        let mut fill = String::new();
        for (binding, handle, variable) in bound {
            let name = self.global(handle);
            let data = format!("buffers.buffer[{binding}]");
            let inner = &self.module.types[variable.ty].inner;
            match (variable.space, inner) {
                (AddressSpace::Uniform, _) => writeln!(fill, "    c.{name} = *(const {}*){data}.data;", self.ty(variable.ty)?),
                (_, TypeInner::Array { size: ArraySize::Dynamic, stride, .. }) => writeln!(
                    fill,
                    "    c.{name}.element = (decltype(c.{name}.element)){data}.data;\n    c.{name}.count = (u32)({data}.bytes / {stride});"
                ),
                _ => writeln!(fill, "    c.{name} = ({}*){data}.data;", self.ty(variable.ty)?),
            }
            .unwrap();
        }
        for (handle, variable) in globals.iter().filter(|(_, v)| v.space == AddressSpace::Private) {
            let value = match variable.init {
                Some(init) => self.constant(init)?,
                None => format!("{}{{}}", self.ty(variable.ty)?),
            };
            writeln!(fill, "    c.{} = {value};", self.global(*handle)).unwrap();
        }
        // What a workgroup shares starts as rubbish on a card, so it does here.
        let shared: String = globals
            .iter()
            .filter(|(_, v)| v.space == AddressSpace::WorkGroup)
            .map(|(h, _)| format!("        std::memset((void*)&{0}, 0xFF, sizeof({0}));\n", self.global(*h)))
            .collect();
        let [x, y, z] = entry.workgroup_size;
        let arguments = self.places(&entry.function.arguments)?;
        let slots = globals.iter().filter_map(|(_, v)| v.binding.map(|b| b.binding + 1)).max().unwrap_or(1);
        write!(
            self.out,
            "\n{}FN void one_of(const Buffers& buffers, Place place) {{\n    const vec<u32, 3> size = {{{x}u, {y}u, {z}u}};\n    \
             Context c;\n{fill}    invocation(c{arguments});\n}}\n{}",
            buffers(slots),
            ways_in([x, y, z], &shared, waits(self.module, &entry.function.body), true),
        )
        .unwrap();
        Ok(())
    }

    /// What an entry point is given about the place of an invocation, from the context.
    fn places(&self, arguments: &[FunctionArgument]) -> Result<String> {
        let mut text = String::new();
        for argument in arguments {
            let of = |binding: &Option<naga::Binding>| match *binding {
                Some(naga::Binding::BuiltIn(builtin)) => place(builtin),
                _ => Err("an entry point's arguments have to be built in".into()),
            };
            match self.module.types[argument.ty].inner {
                TypeInner::Struct { ref members, .. } => {
                    let parts = members.iter().map(|m| of(&m.binding)).collect::<Result<Vec<_>>>()?;
                    write!(text, ", {}{{{}}}", self.ty(argument.ty)?, parts.join(", ")).unwrap();
                }
                _ => write!(text, ", {}", of(&argument.binding)?).unwrap(),
            }
        }
        Ok(text)
    }

    fn structure(&mut self, handle: Handle<Type>, members: &[naga::StructMember], span: u32) -> Result<()> {
        let mut text = format!("struct {} {{\n", self.ty(handle)?);
        let mut end = 0;
        for (i, member) in members.iter().enumerate() {
            if let TypeInner::Array { size: ArraySize::Dynamic, .. } = self.module.types[member.ty].inner {
                return Err("an array as long as its buffer has to be the whole buffer".into());
            }
            if member.offset > end {
                writeln!(text, "    char padding{i}[{}];", member.offset - end).unwrap();
            }
            writeln!(text, "    {} {};", self.ty(member.ty)?, field(member, i)).unwrap();
            end = member.offset + self.module.types[member.ty].inner.size(self.module.to_ctx());
        }
        if span > end {
            writeln!(text, "    char padding[{}];", span - end).unwrap();
        }
        writeln!(text, "}};\nstatic_assert(sizeof({}) == {span}, \"lies as WGSL has it\");", self.ty(handle)?).unwrap();
        self.out.push_str(&text);
        Ok(())
    }

    fn scalar(scalar: Scalar) -> Result<&'static str> {
        Ok(match (scalar.kind, scalar.width) {
            (ScalarKind::Float, 4) => "f32",
            (ScalarKind::Float, 2) => "f16",
            (ScalarKind::Sint, 4) => "i32",
            (ScalarKind::Uint, 4) => "u32",
            (ScalarKind::Bool, _) => "bool",
            _ => return Err(format!("no numbers of kind {scalar:?}")),
        })
    }

    fn ty(&self, handle: Handle<Type>) -> Result<String> {
        let ty = &self.module.types[handle];
        match ty.inner {
            TypeInner::Struct { ref members, .. } if swapped(ty) => Ok(format!("Swapped<{}>", self.ty(members[0].ty)?)),
            TypeInner::Struct { .. } => Ok(format!("{}_{}", plain(ty.name.as_deref()), handle.index())),
            ref inner => self.inner(inner),
        }
    }

    fn inner(&self, inner: &TypeInner) -> Result<String> {
        Ok(match *inner {
            TypeInner::Scalar(scalar) | TypeInner::Atomic(scalar) => Self::scalar(scalar)?.into(),
            TypeInner::Vector { size: n, scalar } => format!("vec<{}, {}>", Self::scalar(scalar)?, size(n)),
            // Columns of three lie 16 bytes apart in a buffer. Only variables of a function hold them so far.
            TypeInner::Matrix { columns, rows, scalar } if scalar == Scalar::F32 => format!("mat<{}, {}>", size(columns), size(rows)),
            TypeInner::CooperativeMatrix { columns, rows, scalar, .. } => {
                format!("together<{}, {}, {}>", Self::scalar(scalar)?, columns as u8, rows as u8)
            }
            TypeInner::Array { base, size: ArraySize::Constant(n), stride } => format!("arr<{}, {n}, {stride}>", self.ty(base)?),
            TypeInner::Array { base, size: ArraySize::Dynamic, stride } => format!("run<{}, {stride}>", self.ty(base)?),
            TypeInner::Pointer { base, .. } => format!("{}&", self.ty(base)?),
            TypeInner::ValuePointer { size: Some(n), scalar, .. } => format!("vec<{}, {}>&", Self::scalar(scalar)?, size(n)),
            TypeInner::ValuePointer { size: None, scalar, .. } => format!("{}&", Self::scalar(scalar)?),
            ref other => return Err(format!("no type for {other:?}")),
        })
    }

    fn global(&self, handle: Handle<naga::GlobalVariable>) -> String {
        format!("{}_g{}", plain(self.module.global_variables[handle].name.as_deref()), handle.index())
    }

    fn function(&mut self, name: &str, function: &'a Function, info: &'a naga::valid::FunctionInfo) -> Result<()> {
        let result = match function.result {
            Some(ref result) => self.ty(result.ty)?,
            None => "void".into(),
        };
        let mut head = format!("FN {result} {name}(Context& c");
        for (i, argument) in function.arguments.iter().enumerate() {
            let space = self.module.types[argument.ty].inner.pointer_space();
            let ty = self.ty(argument.ty)?;
            // An array that is a whole buffer is a pointer and a length already.
            write!(head, ", {} a{i}", if space.is_some() && ty.starts_with("run<") { format!("const {ty}") } else { ty }).unwrap();
        }
        writeln!(self.out, "{head}) {{").unwrap();
        let mut body = Body { function, info, named: HashSet::new(), loops: Vec::new(), count: 0 };
        for (handle, variable) in function.local_variables.iter() {
            let ty = self.ty(variable.ty)?;
            let value = match variable.init {
                Some(init) => self.expression(&body, init)?,
                None => format!("{ty}{{}}"),
            };
            writeln!(self.out, "    {ty} v{} = {value};", handle.index()).unwrap();
        }
        self.block(&mut body, &function.body, 1)?;
        self.out.push_str("}\n\n");
        Ok(())
    }

    fn block(&mut self, body: &mut Body<'a>, block: &'a Block, depth: usize) -> Result<()> {
        for statement in block.iter() {
            self.statement(body, statement, depth)?;
        }
        Ok(())
    }

    fn line(&mut self, depth: usize, text: &str) {
        for _ in 0..depth {
            self.out.push_str("    ");
        }
        self.out.push_str(text);
        self.out.push('\n');
    }

    fn name(&mut self, body: &mut Body<'a>, handle: Handle<Expression>, value: &str, depth: usize) {
        self.line(depth, &format!("const auto e{} = {value};", handle.index()));
        body.named.insert(handle);
    }

    fn statement(&mut self, body: &mut Body<'a>, statement: &'a Statement, depth: usize) -> Result<()> {
        match *statement {
            Statement::Emit(ref range) => {
                for handle in range.clone() {
                    let inner = body.info[handle].ty.inner_with(&self.module.types);
                    // A pointer is written out where it is used: C++ takes it as the place itself.
                    if inner.pointer_space().is_none() {
                        let value = self.expression(body, handle)?;
                        self.name(body, handle, &value, depth);
                    }
                }
            }
            Statement::Block(ref inner) => {
                self.line(depth, "{");
                self.block(body, inner, depth + 1)?;
                self.line(depth, "}");
            }
            Statement::If { condition, ref accept, ref reject } => {
                let condition = self.expression(body, condition)?;
                self.line(depth, &format!("if ({condition}) {{"));
                self.block(body, accept, depth + 1)?;
                if !reject.is_empty() {
                    self.line(depth, "} else {");
                    self.block(body, reject, depth + 1)?;
                }
                self.line(depth, "}");
            }
            Statement::Switch { selector, ref cases } => {
                let selector = self.expression(body, selector)?;
                self.line(depth, &format!("switch ({selector}) {{"));
                for case in cases {
                    let label = match case.value {
                        SwitchValue::I32(value) => format!("case {value}: {{"),
                        SwitchValue::U32(value) => format!("case {value}u: {{"),
                        SwitchValue::Default => "default: {".into(),
                    };
                    self.line(depth, &label);
                    self.block(body, &case.body, depth + 1)?;
                    self.line(depth, if case.fall_through { "}" } else { "} break;" });
                }
                self.line(depth, "}");
            }
            Statement::Loop { body: ref inner, ref continuing, break_if } => {
                body.count += 1;
                let label = body.count;
                body.loops.push(label);
                self.line(depth, "for (;;) {");
                self.line(depth + 1, "{");
                self.block(body, inner, depth + 2)?;
                self.line(depth + 1, "}");
                self.line(depth + 1, &format!("next{label}:;"));
                body.loops.pop();
                self.block(body, continuing, depth + 1)?;
                if let Some(condition) = break_if {
                    let condition = self.expression(body, condition)?;
                    self.line(depth + 1, &format!("if ({condition}) break;"));
                }
                self.line(depth, "}");
            }
            Statement::Break => self.line(depth, "break;"),
            Statement::Continue => {
                let label = *body.loops.last().ok_or("a continue outside a loop")?;
                self.line(depth, &format!("goto next{label};"));
            }
            Statement::Return { value: None } => self.line(depth, "return;"),
            Statement::Return { value: Some(value) } => {
                let value = self.expression(body, value)?;
                self.line(depth, &format!("return {value};"));
            }
            Statement::ControlBarrier(_) => self.line(depth, "wait_for_all();"),
            Statement::Store { pointer, value } => {
                let atomic = matches!(
                    *body.info[pointer].ty.inner_with(&self.module.types),
                    TypeInner::Pointer { base, .. } if matches!(self.module.types[base].inner, TypeInner::Atomic(_))
                );
                let (pointer, value) = (self.expression(body, pointer)?, self.expression(body, value)?);
                self.line(depth, &if atomic { format!("atomic_set({pointer}, {value});") } else { format!("{pointer} = {value};") });
            }
            Statement::Atomic { pointer, fun, value, result } => {
                let (pointer, value) = (self.expression(body, pointer)?, self.expression(body, value)?);
                let call = match fun {
                    AtomicFunction::Add => format!("atomic_add({pointer}, {value})"),
                    AtomicFunction::Subtract => format!("atomic_less({pointer}, {value})"),
                    AtomicFunction::And => format!("atomic_and({pointer}, {value})"),
                    AtomicFunction::ExclusiveOr => format!("atomic_xor({pointer}, {value})"),
                    AtomicFunction::InclusiveOr => format!("atomic_or({pointer}, {value})"),
                    AtomicFunction::Min => format!("atomic_least({pointer}, {value})"),
                    AtomicFunction::Max => format!("atomic_most({pointer}, {value})"),
                    AtomicFunction::Exchange { compare: None } => format!("atomic_swap({pointer}, {value})"),
                    AtomicFunction::Exchange { compare: Some(compare) } => {
                        format!("atomic_swap_if({pointer}, {}, {value})", self.expression(body, compare)?)
                    }
                };
                match result {
                    Some(result) => self.name(body, result, &call, depth),
                    None => self.line(depth, &format!("{call};")),
                }
            }
            Statement::CooperativeStore { target, ref data } => {
                let (matrix, place) = (self.expression(body, target)?, self.expression(body, data.pointer)?);
                let stride = self.expression(body, data.stride)?;
                self.line(depth, &format!("store_together<{}>({matrix}, &{place}, {stride});", data.row_major));
            }
            Statement::WorkGroupUniformLoad { pointer, result } => {
                let pointer = self.expression(body, pointer)?;
                self.line(depth, "wait_for_all();");
                self.name(body, result, &pointer, depth);
                self.line(depth, "wait_for_all();");
            }
            Statement::Call { function, ref arguments, result } => {
                let called = plain(self.module.functions[function].name.as_deref());
                let mut call = format!("f{}_{called}(c", function.index());
                for &argument in arguments {
                    write!(call, ", {}", self.expression(body, argument)?).unwrap();
                }
                call.push(')');
                match result {
                    Some(result) => self.name(body, result, &call, depth),
                    None => self.line(depth, &format!("{call};")),
                }
            }
            Statement::SubgroupBallot { result, predicate: Some(vote) } => {
                let call = format!("voted({})", self.expression(body, vote)?);
                self.name(body, result, &call, depth);
            }
            Statement::SubgroupGather { mode, argument, result } => {
                let lane = match mode {
                    GatherMode::BroadcastFirst => "0u".into(),
                    GatherMode::Broadcast(lane) | GatherMode::Shuffle(lane) => self.expression(body, lane)?,
                    other => return Err(format!("no way to gather by {other:?}")),
                };
                let call = format!("of_lane({}, {lane})", self.expression(body, argument)?);
                self.name(body, result, &call, depth);
            }
            Statement::SubgroupCollectiveOperation {
                op: SubgroupOperation::Add,
                collective_op: CollectiveOperation::InclusiveScan,
                argument,
                result,
            } => {
                let call = format!("summed_upto({})", self.expression(body, argument)?);
                self.name(body, result, &call, depth);
            }
            Statement::SubgroupCollectiveOperation {
                op: SubgroupOperation::Any,
                collective_op: CollectiveOperation::Reduce,
                argument,
                result,
            } => {
                let call = format!("voted({}).x != 0u", self.expression(body, argument)?);
                self.name(body, result, &call, depth);
            }
            ref other => return Err(format!("no statement for {other:?}")),
        }
        Ok(())
    }

    fn constant(&self, handle: Handle<Expression>) -> Result<String> {
        self.value(&self.module.global_expressions[handle], &|h| self.constant(h), &|h| {
            Ok(self.info[h].inner_with(&self.module.types).clone())
        })
    }

    fn expression(&self, body: &Body<'a>, handle: Handle<Expression>) -> Result<String> {
        if body.named.contains(&handle) {
            return Ok(format!("e{}", handle.index()));
        }
        let inner = |h: Handle<Expression>| body.info[h].ty.inner_with(&self.module.types).clone();
        match body.function.expressions[handle] {
            Expression::FunctionArgument(i) => Ok(format!("a{i}")),
            Expression::LocalVariable(variable) => Ok(format!("v{}", variable.index())),
            Expression::GlobalVariable(variable) => {
                let name = self.global(variable);
                let global = &self.module.global_variables[variable];
                Ok(match (global.space, &self.module.types[global.ty].inner) {
                    (AddressSpace::WorkGroup, _) => name,
                    (AddressSpace::Storage { .. }, TypeInner::Array { size: ArraySize::Dynamic, .. }) => format!("c.{name}"),
                    (AddressSpace::Storage { .. }, _) => format!("(*c.{name})"),
                    _ => format!("c.{name}"),
                })
            }
            Expression::Load { pointer } => {
                let place = self.expression(body, pointer)?;
                let atomic = matches!(
                    inner(pointer),
                    TypeInner::Pointer { base, .. } if matches!(self.module.types[base].inner, TypeInner::Atomic(_))
                );
                Ok(if atomic { format!("atomic_get({place})") } else { place })
            }
            Expression::CooperativeLoad { columns, rows, ref data, .. } => {
                let (place, stride) = (self.expression(body, data.pointer)?, self.expression(body, data.stride)?);
                Ok(format!("load_together<{}, {}, {}>(&{place}, {stride})", columns as u8, rows as u8, data.row_major))
            }
            Expression::CooperativeMultiplyAdd { a, b, c } => {
                let (a, b, c) = (self.expression(body, a)?, self.expression(body, b)?, self.expression(body, c)?);
                Ok(format!("multiply_together({a}, {b}, {c})"))
            }
            Expression::ArrayLength(array) => Ok(format!("{}.count", self.expression(body, array)?)),
            ref other => self.value(other, &|h| self.expression(body, h), &|h| Ok(inner(h))),
        }
    }

    /// An expression that needs nothing of the function it is in, [of] giving its parts and [inner] their types.
    fn value(
        &self,
        expression: &Expression,
        of: &dyn Fn(Handle<Expression>) -> Result<String>,
        inner: &dyn Fn(Handle<Expression>) -> Result<TypeInner>,
    ) -> Result<String> {
        Ok(match *expression {
            Expression::Literal(literal) => number(literal)?,
            Expression::Constant(constant) => self.constant(self.module.constants[constant].init)?,
            Expression::Override(given) => self.given(given)?,
            Expression::ZeroValue(ty) => format!("{}{{}}", self.ty(ty)?),
            Expression::Compose { ty, ref components } => self.compose(ty, components, of, inner)?,
            Expression::Access { base, index } => format!("at({}, {})", of(base)?, of(index)?),
            Expression::AccessIndex { base, index } => self.part(&inner(base)?, &of(base)?, index)?,
            Expression::Splat { size: n, value } => format!("splat{}({})", size(n), of(value)?),
            Expression::Swizzle { size: n, vector, pattern } => {
                let TypeInner::Vector { scalar, .. } = inner(vector)? else { return Err("a swizzle of no vector".into()) };
                let vector = of(vector)?;
                let parts: Vec<_> = pattern[..size(n)].iter().map(|&p| format!("{vector}.{}", AXES[p as usize])).collect();
                format!("vec<{}, {}>{{{}}}", Self::scalar(scalar)?, size(n), parts.join(", "))
            }
            Expression::Unary { op, expr } => {
                let call = match op {
                    UnaryOperator::Negate => "negative",
                    UnaryOperator::LogicalNot => "negated",
                    UnaryOperator::BitwiseNot => "flipped",
                };
                format!("{call}({})", of(expr)?)
            }
            Expression::Binary { op, left, right } => {
                let (left, right) = (of(left)?, of(right)?);
                let call = match op {
                    BinaryOperator::LogicalAnd => return Ok(format!("({left} && {right})")),
                    BinaryOperator::LogicalOr => return Ok(format!("({left} || {right})")),
                    BinaryOperator::Add => "sum",
                    BinaryOperator::Subtract => "less",
                    BinaryOperator::Multiply => "times",
                    BinaryOperator::Divide => "over",
                    BinaryOperator::Modulo => "rest",
                    BinaryOperator::Equal => "same",
                    BinaryOperator::NotEqual => "unlike",
                    BinaryOperator::Less => "below",
                    BinaryOperator::LessEqual => "upto",
                    BinaryOperator::Greater => "above",
                    BinaryOperator::GreaterEqual => "from",
                    BinaryOperator::And => "both",
                    BinaryOperator::ExclusiveOr => "differing",
                    BinaryOperator::InclusiveOr => "either",
                    BinaryOperator::ShiftLeft => "shifted_left",
                    BinaryOperator::ShiftRight => "shifted_right",
                };
                format!("{call}({left}, {right})")
            }
            Expression::Select { condition, accept, reject } => format!("chosen({}, {}, {})", of(condition)?, of(accept)?, of(reject)?),
            Expression::Relational { fun, argument } => match fun {
                RelationalFunction::All => format!("all_of({})", of(argument)?),
                RelationalFunction::Any => format!("any_of({})", of(argument)?),
                other => return Err(format!("no function for {other:?}")),
            },
            Expression::Math { fun, arg, arg1, arg2, arg3 } => {
                let mut arguments = vec![of(arg)?];
                for more in [arg1, arg2, arg3].into_iter().flatten() {
                    arguments.push(of(more)?);
                }
                format!("{}({})", function_of(fun)?, arguments.join(", "))
            }
            Expression::As { expr, kind, convert } => {
                let (count, width) = match inner(expr)? {
                    TypeInner::Scalar(scalar) => (None, scalar.width),
                    TypeInner::Vector { size: n, scalar } => (Some(size(n)), scalar.width),
                    other => return Err(format!("no conversion of {other:?}")),
                };
                let to = Self::scalar(Scalar { kind, width: convert.unwrap_or(width) })?;
                match (convert, count) {
                    (Some(_), _) => format!("to<{to}>({})", of(expr)?),
                    (None, None) => format!("bits<{to}>({})", of(expr)?),
                    (None, Some(n)) => format!("bits<vec<{to}, {n}>>({})", of(expr)?),
                }
            }
            ref other => return Err(format!("no expression for {other:?}")),
        })
    }

    fn part(&self, base: &TypeInner, value: &str, index: u32) -> Result<String> {
        let inner = match *base {
            TypeInner::Pointer { base, .. } => return self.member(base, value, index),
            TypeInner::ValuePointer { .. } | TypeInner::Vector { .. } => return Ok(format!("{value}.{}", AXES[index as usize])),
            ref other => other,
        };
        // The type of a value that is a structure is one of the module's own.
        let handle = self.module.types.iter().find(|(_, t)| t.inner == *inner).map(|(h, _)| h).ok_or("a part of an unknown type")?;
        self.member(handle, value, index)
    }

    fn member(&self, ty: Handle<Type>, value: &str, index: u32) -> Result<String> {
        let ty = &self.module.types[ty];
        Ok(match ty.inner {
            TypeInner::Struct { .. } if swapped(ty) => format!("{value}.{}", ["old", "done"][index as usize]),
            TypeInner::Struct { ref members, .. } => format!("{value}.{}", field(&members[index as usize], index as usize)),
            TypeInner::Vector { .. } => format!("{value}.{}", AXES[index as usize]),
            _ => format!("at({value}, {index}u)"),
        })
    }

    fn compose(
        &self,
        ty: Handle<Type>,
        components: &[Handle<Expression>],
        of: &dyn Fn(Handle<Expression>) -> Result<String>,
        inner: &dyn Fn(Handle<Expression>) -> Result<TypeInner>,
    ) -> Result<String> {
        let name = self.ty(ty)?;
        let parts = components.iter().map(|&h| of(h)).collect::<Result<Vec<_>>>()?;
        Ok(match self.module.types[ty].inner {
            // A vector can be made of smaller ones.
            TypeInner::Vector { .. } => {
                let mut all = Vec::new();
                for (part, &handle) in parts.iter().zip(components) {
                    match inner(handle)? {
                        TypeInner::Vector { size: n, .. } => all.extend(AXES[..size(n)].iter().map(|axis| format!("{part}.{axis}"))),
                        _ => all.push(part.clone()),
                    }
                }
                format!("{name}{{{}}}", all.join(", "))
            }
            TypeInner::Matrix { .. } => format!("{name}{{{{{}}}}}", parts.join(", ")),
            TypeInner::Array { .. } => {
                format!("{name}{{{{{}}}}}", parts.iter().map(|p| format!("{{{p}}}")).collect::<Vec<_>>().join(", "))
            }
            // Between the members of a structure there can be padding, so each is named.
            TypeInner::Struct { ref members, .. } => {
                let set: String = members.iter().zip(&parts).enumerate().map(|(i, (m, p))| format!("s.{} = {p}; ", field(m, i))).collect();
                format!("[&]() {{ {name} s; {set}return s; }}()")
            }
            ref other => return Err(format!("nothing composes {other:?}")),
        })
    }
}

fn plain(name: Option<&str>) -> String {
    name.unwrap_or("unnamed").chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect()
}

fn field(member: &naga::StructMember, index: usize) -> String {
    format!("{}_{index}", plain(member.name.as_deref()))
}

/// Whether [ty] is what an atomic compare-and-exchange gives.
fn swapped(ty: &Type) -> bool {
    ty.name.as_deref().is_some_and(|n| n.starts_with("__atomic_compare_exchange_result"))
}

fn waits(module: &Module, block: &Block) -> bool {
    block.iter().any(|statement| match *statement {
        Statement::ControlBarrier(_)
        | Statement::WorkGroupUniformLoad { .. }
        | Statement::SubgroupBallot { .. }
        | Statement::SubgroupGather { .. }
        | Statement::SubgroupCollectiveOperation { .. } => true,
        Statement::Block(ref inner) => waits(module, inner),
        Statement::If { ref accept, ref reject, .. } => waits(module, accept) || waits(module, reject),
        Statement::Switch { ref cases, .. } => cases.iter().any(|c| waits(module, &c.body)),
        Statement::Loop { ref body, ref continuing, .. } => waits(module, body) || waits(module, continuing),
        Statement::Call { function, .. } => waits(module, &module.functions[function].body),
        _ => false,
    })
}

fn place(builtin: BuiltIn) -> Result<&'static str> {
    Ok(match builtin {
        BuiltIn::GlobalInvocationId => "sum(times(place.group, size), place.inside)",
        BuiltIn::LocalInvocationId => "place.inside",
        BuiltIn::LocalInvocationIndex => "place.inside.x + size.x * (place.inside.y + size.y * place.inside.z)",
        BuiltIn::WorkGroupId => "place.group",
        BuiltIn::NumWorkGroups => "place.groups",
        // A workgroup lies along x where its invocations work as warps.
        BuiltIn::SubgroupInvocationId => "place.inside.x % TEAM",
        BuiltIn::SubgroupId => "place.inside.x / TEAM",
        other => return Err(format!("nothing gives {other:?}")),
    })
}

fn number(literal: Literal) -> Result<String> {
    Ok(match literal {
        Literal::F32(value) if value.is_finite() => float(value),
        Literal::F16(value) if value.to_f32().is_finite() => format!("half({})", float(value.to_f32())),
        Literal::U32(value) => format!("{value}u"),
        Literal::I32(i32::MIN) => "(-2147483647 - 1)".into(),
        Literal::I32(value) => format!("{value}"),
        Literal::Bool(value) => format!("{value}"),
        other => return Err(format!("no number for {other:?}")),
    })
}

fn float(value: f32) -> String {
    format!("({value:e}f)")
}

fn function_of(function: MathFunction) -> Result<&'static str> {
    Ok(match function {
        MathFunction::Abs => "size_of",
        MathFunction::Min => "least",
        MathFunction::Max => "most",
        MathFunction::Clamp => "clamped",
        MathFunction::Cos => "cosine",
        MathFunction::Sin => "sine",
        MathFunction::Tan => "tangent",
        MathFunction::Tanh => "tangent_h",
        MathFunction::Acos => "arc_cosine",
        MathFunction::Asin => "arc_sine",
        MathFunction::Atan => "arc_tangent",
        MathFunction::Atan2 => "arc_tangent2",
        MathFunction::Ceil => "ceiling_of",
        MathFunction::Floor => "floor_of",
        MathFunction::Round => "nearest",
        MathFunction::Fract => "fraction",
        MathFunction::Trunc => "whole_part",
        MathFunction::Exp => "exponential",
        MathFunction::Exp2 => "exponential2",
        MathFunction::Log => "logarithm",
        MathFunction::Log2 => "logarithm2",
        MathFunction::Pow => "power",
        MathFunction::Dot => "dot",
        MathFunction::Cross => "cross",
        MathFunction::Distance => "distance",
        MathFunction::Length => "length",
        MathFunction::Normalize => "normalize",
        MathFunction::Sign => "sign_of",
        MathFunction::Fma => "fused",
        MathFunction::Sqrt => "squares_root",
        MathFunction::InverseSqrt => "one_over_root",
        MathFunction::Transpose => "transposed",
        MathFunction::Determinant => "determinant",
        MathFunction::CountOneBits => "ones",
        MathFunction::Dot4I8Packed => "dot_of_bytes",
        MathFunction::Pack4xI8 => "packed_bytes",
        other => return Err(format!("no function for {other:?}")),
    })
}
