// How LANES invocations look for one seeker where a GPU has no teams (team.wgsl): the runs of places around it are laid
// end to end in what the workgroup shares and divided evenly, so all lanes have as much to do, and lanes next to each
// other read numbers next to each other. See seekers.wgsl.
const LANES: u32 = 32u;
const SEEKERS: u32 = 64u / LANES;

fn team_of(me: Lane) -> u32 {
    return me.index / LANES;
}

// The runs of a seeker that are not empty. `run_ends` counts them in its top bits and the places in them in the other
// 24, so that one addition gives a run both its turn and where its places start among all the seeker's. Only the first
// COUNTED runs around a seeker are listed, so the count can not overflow, and no more than there is room for. Runs do
// not overlap, so the places overflow only past 16 million triangles or edges.
const RUNS: u32 = 64u;
const COUNTED: u32 = 128u;
const TURN: u32 = 24u;
const PLACES: u32 = 0xffffffu;
var<workgroup> run_ends: array<atomic<u32>, SEEKERS>;
// Where each run's places start among the seeker's, and where the last one's end if there were more runs. Then what to
// add to have the place in the order of cells.
var<workgroup> run_first: array<array<u32, RUNS + 1u>, SEEKERS>;
var<workgroup> run_shift: array<array<u32, RUNS>, SEEKERS>;

// Whether any team of the workgroup wants something, since all of its lanes go the same way.
var<workgroup> wanted: array<u32, SEEKERS>;

fn agreed(wants: bool, me: Lane) -> bool {
    if (me.index % LANES == 0u) {
        wanted[team_of(me)] = u32(wants);
    }
    let all = workgroupUniformLoad(&wanted);
    var any_wants = false;
    for (var team = 0u; team < SEEKERS; team++) {
        any_wants = any_wants || all[team] != 0u;
    }
    return any_wants;
}

// What the workgroup found: places in the order of cells, with the bit SECOND set for its second seeker, and in the two bits below which
// of those that look together found it. All of them take their
// places in the list at once, because every workgroup takes them from the same number.
const FOUND: u32 = 128u;
const SECOND: u32 = 0x80000000u;
const WHO: u32 = 29u;
var<workgroup> found: array<u32, FOUND>;
var<workgroup> finds: atomic<u32>;
// Who the workgroup's seekers are.
var<workgroup> seeker_names: array<u32, SEEKERS>;

// Where the workgroup's pairs start in the list.
var<workgroup> first_found: u32;

fn find(seeker: Seeker, team: u32, at: u32, who: u32) {
    let turn = atomicAdd(&finds, 1u);
    if (turn < FOUND) {
        found[turn] = at | (team * SECOND) | (who << WHO);
    } else {
        write(seeker, atomicAdd(&control[seeker.counted], 1u), seeker.name + who, at);
    }
}

// Compares the seeker's box with that at one place.
fn compare(seeker: Seeker, team: u32, at: u32) {
    let near = near_ones(seeker, at);
    if (near == 0u) {
        return;
    }
    if (seeker.kind == NOT_FEW) {
        for (var who = 0u; who < BESIDE; who++) {
            if (((near >> who) & 1u) != 0u) {
                find(seeker, team, at, who);
            }
        }
        return;
    }
    let all = taken(seeker, at);
    for (var nth = 0u; nth < 3u; nth++) {
        if (all[nth] != NOTHING) {
            find(seeker, team, all[nth], 0u);
        }
    }
}

// Lists a lane's share of the runs in some rows, given how many runs came before.
fn gather(seeker: Seeker, team: u32, lane: u32, before: u32, rows: Rows) {
    for (var nth = 0u; nth < MANY; nth++) {
        let run = (lane - before) % LANES + nth * LANES;
        if (run >= rows.runs) {
            break;
        }
        let places = run_of(seeker, rows, run);
        if (places.x == places.y) {
            continue;
        }
        var turn = RUNS;
        if (before + run < COUNTED) {
            let sum = atomicAdd(&run_ends[team], (1u << TURN) + places.y - places.x);
            turn = min(sum >> TURN, RUNS + 1u);
            if (turn <= RUNS) {
                run_first[team][turn] = sum & PLACES;
            }
            if (turn < RUNS) {
                run_shift[team][turn] = places.x - (sum & PLACES);
            }
        }
        // Only a primitive much larger than the cells is near so many runs. The lane goes through the run alone then.
        if (turn >= RUNS) {
            for (var further = 0u; further < MANY; further++) {
                let at = places.x + further;
                if (at >= places.y) {
                    break;
                }
                compare(seeker, team, at);
            }
        }
    }
}

fn gather_everywhere(seeker: Seeker, team: u32, lane: u32, grid: Grid) {
    var before = 0u;
    for (var group = 0u; group < 4u; group++) {
        let rows = rows_in(seeker, grid, group);
        gather(seeker, team, lane, before, rows);
        before += rows.runs;
    }
}

// Goes through a lane's share of the places in the runs listed: every LANES-th.
fn look(seeker: Seeker, team: u32, lane: u32) {
    let sum = atomicLoad(&run_ends[team]);
    let runs = min(sum >> TURN, RUNS);
    // Runs without room come after all the others, and were gone through already.
    var places = sum & PLACES;
    if (sum >> TURN > RUNS) {
        places = run_first[team][RUNS];
    }
    var run = 0u;
    for (var nth = 0u; nth < MANY; nth++) {
        let place = lane + nth * LANES;
        if (place >= places) {
            break;
        }
        for (var passed = 0u; passed < RUNS; passed++) {
            if (run + 1u >= runs || run_first[team][run + 1u] > place) {
                break;
            }
            run++;
        }
        compare(seeker, team, place + run_shift[team][run]);
    }
}

// Lets both teams of a workgroup look for their seekers, unless they have none.
fn look_for(seeker: Seeker, is_there: bool, grid: Grid, me: Lane) {
    let team = team_of(me);
    let lane = me.index % LANES;
    if (lane == 0u) {
        atomicStore(&run_ends[team], 0u);
        seeker_names[team] = seeker.name;
    }
    if (me.index == 0u) {
        atomicStore(&finds, 0u);
    }
    workgroupBarrier();
    if (is_there) {
        gather_everywhere(seeker, team, lane, grid);
    }
    workgroupBarrier();
    if (is_there) {
        look(seeker, team, lane);
    }
    workgroupBarrier();
    let count = min(atomicLoad(&finds), FOUND);
    if (me.index == 0u && count > 0u) {
        first_found = atomicAdd(&control[seeker.counted], count);
    }
    workgroupBarrier();
    for (var nth = 0u; nth < MANY; nth++) {
        let turn = me.index + nth * LANES * SEEKERS;
        if (turn >= count) {
            break;
        }
        let one = found[turn];
        write(seeker, first_found + turn, seeker_names[one / SECOND] + ((one >> WHO) & 3u), one & ((1u << WHO) - 1u));
    }
    // Another seeker may come next.
    workgroupBarrier();
}
