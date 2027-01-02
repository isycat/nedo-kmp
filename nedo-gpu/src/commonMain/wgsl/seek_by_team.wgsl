// How a team (team.wgsl) looks for one seeker, as the warps of the NeDO reference's broad phase do: every lane takes a run
// of places around it, the runs are laid end to end and divided evenly, and all lanes compare at once. What they find
// they hold back, and then write it all next to each other. See seekers.wgsl.
//
// There the pairs held back lie in the workgroup's memory, in order. Here each lane keeps what it found itself until one of
// them has no room for more: most seekers find so little that all of it is written at once, at the end.
const SEEKERS: u32 = 64u / TEAM;

fn team_of(me: Lane) -> u32 {
    return me.team;
}

// Teams look each for themselves, so what one does is no matter to the other.
fn agreed(wants: bool, me: Lane) -> bool {
    return wants;
}

// The places this lane has found and not written yet, the last one first, and how many. The highest bits of each say which
// of the seeker's found it, and `pairs` is how many pairs that makes.
const HELD: u32 = 4u;
const WHO: u32 = 28u;
var<private> kept: vec4<u32>;
var<private> held: u32;
var<private> pairs: u32;

fn keep(at: u32, who: u32) {
    kept = vec4<u32>(at | (who << WHO), kept.xyz);
    held++;
    pairs += countOneBits(who);
}

fn hold(all: vec3<u32>) {
    for (var nth = 0u; nth < 3u; nth++) {
        if (all[nth] != NOTHING) {
            keep(all[nth], 1u);
        }
    }
}

// Writes the pairs of one place from `first` on, and says where the next ones go.
fn write_kept(seeker: Seeker, first: u32, one: u32) -> u32 {
    var place = first;
    for (var who = 0u; who < BESIDE; who++) {
        if (((one >> (WHO + who)) & 1u) != 0u) {
            write(seeker, place, seeker.name + who, one & ((1u << WHO) - 1u));
            place++;
        }
    }
    return place;
}

// Writes what the team holds back.
fn give(seeker: Seeker, me: Lane) {
    let end = subgroupInclusiveAdd(pairs);
    let all = subgroupBroadcast(end, TEAM - 1u);
    if (all == 0u) {
        return;
    }
    var place = take_places(all, seeker.counted, me) + end - pairs;
    if (held > 0u) {
        place = write_kept(seeker, place, kept.x);
    }
    if (held > 1u) {
        place = write_kept(seeker, place, kept.y);
    }
    if (held > 2u) {
        place = write_kept(seeker, place, kept.z);
    }
    if (held > 3u) {
        place = write_kept(seeker, place, kept.w);
    }
    held = 0u;
    pairs = 0u;
}

// The rows of one group of cells in two numbers, so that a lane has room for those of all four groups. No grid has more
// than 64 cells a side.
fn packed(rows: Rows) -> vec2<u32> {
    let low = vec3<u32>(rows.low) & vec3<u32>(0xffu);
    return vec2<u32>(
        low.y | (low.z << 8u) | (rows.across.y << 16u) | (rows.across.z << 24u),
        rows.first_x | (rows.straight << 8u) | (rows.wrapped << 16u),
    );
}

fn unpacked(rows: vec2<u32>, grid: Grid, group: u32) -> Rows {
    let is_large = group >= 2u;
    return Rows(
        grid.first_cell + grid_part(is_large, group % 2u), select(scene.cells_log, LARGE_LOG, is_large),
        vec3<i32>(0, i32(rows.x & 0xffu), i32((rows.x >> 8u) & 0xffu)), vec3<u32>(0u, (rows.x >> 16u) & 0xffu, rows.x >> 24u),
        rows.y & 0xffu, (rows.y >> 8u) & 0xffu, rows.y >> 16u, 0u,
    );
}

// Looks through all cells around the seeker. The team goes through as many runs at a time as it has lanes, whichever
// groups they are of: most groups have few places, and lanes that wait for the next group do nothing.
fn look(seeker: Seeker, grid: Grid, me: Lane) {
    // A triangle may find three vertices at once.
    let most = select(HELD, HELD - 2u, seeker.kind == 1u);
    let first_rows = rows_in(seeker, grid, 0u);
    let second_rows = rows_in(seeker, grid, 1u);
    let third_rows = rows_in(seeker, grid, 2u);
    let fourth_rows = rows_in(seeker, grid, 3u);
    let second_start = first_rows.runs;
    let third_start = second_start + second_rows.runs;
    let fourth_start = third_start + third_rows.runs;
    let runs = fourth_start + fourth_rows.runs;
    let rows = array<vec2<u32>, 4>(packed(first_rows), packed(second_rows), packed(third_rows), packed(fourth_rows));
    for (var nth = 0u; nth < MANY; nth++) {
        let first_run = nth * TEAM;
        if (first_run >= runs) {
            break;
        }
        let turn = first_run + me.number;
        var run = vec2<u32>();
        if (turn < runs) {
            var group = 0u;
            var before = 0u;
            var mine = rows[0];
            if (turn >= second_start) {
                group = 1u;
                before = second_start;
                mine = rows[1];
            }
            if (turn >= third_start) {
                group = 2u;
                before = third_start;
                mine = rows[2];
            }
            if (turn >= fourth_start) {
                group = 3u;
                before = fourth_start;
                mine = rows[3];
            }
            run = run_of(seeker, unpacked(mine, grid, group), turn - before);
        }
        // Where the run ends once all are laid end to end, and what to add there to have the place in the order of cells.
        let end = subgroupInclusiveAdd(run.y - run.x);
        let shift = run.y - end;
        let places = subgroupBroadcast(end, TEAM - 1u);
        for (var row = 0u; row < MANY; row++) {
            let first = row * TEAM;
            if (first >= places) {
                break;
            }
            let place = first + me.number;
            // The first run that ends beyond the place.
            var lane = 0u;
            for (var halving = 1u; halving < countTrailingZeros(TEAM) + 1u; halving++) {
                let step = TEAM >> halving;
                if (subgroupShuffle(end, lane + step - 1u) <= place) {
                    lane += step;
                }
            }
            let at = place + subgroupShuffle(shift, lane);
            if (place < places) {
                let who = near_ones(seeker, at);
                if (who != 0u) {
                    if (seeker.kind == NOT_FEW) {
                        keep(at, who);
                    } else {
                        hold(taken(seeker, at));
                    }
                }
            }
            if (subgroupAny(held >= most)) {
                give(seeker, me);
            }
        }
    }
}

// Lets a team look for its seeker, unless it has none.
fn look_for(seeker: Seeker, is_there: bool, grid: Grid, me: Lane) {
    if (!is_there) {
        return;
    }
    held = 0u;
    pairs = 0u;
    look(seeker, grid, me);
    give(seeker, me);
}
