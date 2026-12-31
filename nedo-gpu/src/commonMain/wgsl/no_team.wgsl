// What team.wgsl does, where the invocations of a workgroup can only tell each other something through its memory. All of
// them have to come here together.

var<workgroup> wanting: atomic<u32>;
var<workgroup> first_place: u32;

// A place in the list that `control[counted]` counts, for each invocation that wants one.
fn take_place(wants: bool, counted: u32, me: Lane) -> u32 {
    if (me.index == 0u) {
        atomicStore(&wanting, 0u);
    }
    workgroupBarrier();
    var turn = 0u;
    if (wants) {
        turn = atomicAdd(&wanting, 1u);
    }
    workgroupBarrier();
    if (me.index == 0u) {
        let count = atomicLoad(&wanting);
        if (count > 0u) {
            first_place = atomicAdd(&control[counted], count);
        }
    }
    workgroupBarrier();
    return first_place + turn;
}
