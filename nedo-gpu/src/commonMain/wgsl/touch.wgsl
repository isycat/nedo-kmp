// The pairs that may touch (sift.wgsl), as contacts: which vertices each pair has, how its closest points are shared
// among them, how hard it pushes and how far it has slid. As `pushing`, `pairLoad` and `slideOf` of `ClothEnergy`
// on the processor, which follow the NeDO reference (`nedo/energy/contact.py`, Apache 2.0, see third-party/nedo).
@group(0) @binding(1) var<storage, read> spots: array<vec4<i32>>;
// The way each vertex has gone since the step began.
@group(0) @binding(2) var<storage, read> moves: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> net: array<u32>;
@group(0) @binding(4) var<storage, read> control: array<u32>;
@group(0) @binding(5) var<storage, read> near_pairs: array<vec2<u32>>;
// What each pair had given when the step began. See holds.wgsl.
@group(0) @binding(6) var<storage, read> kept: array<u32>;

// The distance below which two primitives count as touching, m, as in the reference: they have no direction to push
// along and are left alone.
const TOUCHING: f32 = 1e-9;

// A pair that may touch: its four vertices, how its closest points are shared among them (positive for the side that
// `apart` points to, negative for the other), how the closest points lie apart, and the pair's own two numbers.
struct Touch {
    ids: array<u32, 4>,
    weights: vec4<f32>,
    apart: vec3<f32>,
    key: vec2<u32>,
}

fn vertex_touch(pair: vec2<u32>) -> Touch {
    let face = pair.y & ~PUSHES;
    let corners = net[NET_FACES] + 3u * face;
    let ids = array<u32, 4>(pair.x, net[corners], net[corners + 1u], net[corners + 2u]);
    let x = spots[ids[0]];
    let nearest = closest_on_triangle(vec3<f32>(), between(x, spots[ids[1]]), between(x, spots[ids[2]]), between(x, spots[ids[3]]));
    return Touch(ids, vec4<f32>(1.0, -nearest.weights), nearest.offset, vec2<u32>(pair.x, face));
}

fn edge_touch(pair: vec2<u32>) -> Touch {
    let second = pair.y & ~PUSHES;
    let mine = net[NET_EDGES] + 2u * pair.x;
    let theirs = net[NET_EDGES] + 2u * second;
    let ids = array<u32, 4>(net[mine], net[mine + 1u], net[theirs], net[theirs + 1u]);
    let a = spots[ids[0]];
    let b = between(a, spots[ids[1]]);
    let c = between(a, spots[ids[2]]);
    let d = between(a, spots[ids[3]]);
    let along = closest_between_edges(vec3<f32>(), b, c, d, scene.edge_point);
    return Touch(
        ids, vec4<f32>(1.0 - along.x, along.x, along.y - 1.0, -along.y), edges_apart(vec3<f32>(), b, c, d, along),
        vec2<u32>(pair.x | EDGE_PAIR, second),
    );
}

// How hard a pair pushes, N, along which direction, and how hard friction can grip it. The load is zero when the
// pair is out of reach.
struct Press {
    load: f32,
    grip: f32,
    normal: vec3<f32>,
}

fn press_of(touch: Touch) -> Press {
    var press: Press;
    let cloth = max(max(touch.ids[0], touch.ids[1]), max(touch.ids[2], touch.ids[3])) < scene.cloth;
    let radius = select(scene.body_radius, scene.cloth_radius, cloth);
    let distance = length(touch.apart);
    let depth = radius - distance;
    if (distance <= TOUCHING || depth <= 0.0) {
        return press;
    }
    press.load = max(select(scene.pair_stiffness, scene.cloth_stiffness, cloth) * (depth / radius) * depth, 0.0);
    press.grip = select(scene.body_friction, scene.cloth_friction, cloth) * press.load;
    press.normal = touch.apart / distance;
    return press;
}

// What the pair `key` had given when the step began: nothing, when the table has no place for it.
fn held_of(key: vec2<u32>) -> vec3<f32> {
    let places = (arrayLength(&kept) - HOLD_HEAD) / HOLD;
    var place = hold_place(key, places);
    for (var tried = 0u; tried < MANY; tried++) {
        if (tried >= places) {
            break;
        }
        let at = HOLD_HEAD + HOLD * place;
        if (kept[at] == NO_HOLD) {
            break;
        }
        if (kept[at] == key.x && kept[at + 1u] == key.y) {
            return bitcast<vec3<f32>>(vec3<u32>(kept[at + 2u], kept[at + 3u], kept[at + 4u]));
        }
        place = (place + 1u) & (places - 1u);
    }
    return vec3<f32>();
}

// How far the contact point of a pair has slid: what it had given, and its way since the step began.
fn slide_of(touch: Touch) -> vec3<f32> {
    var slide = held_of(touch.key);
    for (var corner = 0u; corner < 4u; corner++) {
        slide += touch.weights[corner] * moves[touch.ids[corner]].xyz;
    }
    return slide;
}

// Goes through the pairs that may touch, 64 at a time, in turns with the other workgroups. The program this text is part
// of says what to do with each, as `fn touched(touch: Touch)`, and which list they are in, as SIFTED: where that of the
// last move is, some of its pairs do not push.
fn go_through(team: u32, lane: u32) {
    let vertex_pairs = control[SIFTED + NEAR_VERTEX_PAIRS];
    let edge_pairs = control[SIFTED + NEAR_EDGE_PAIRS];
    let vertex_turns = (vertex_pairs + 63u) / 64u;
    let turns = vertex_turns + (edge_pairs + 63u) / 64u;
    for (var nth = 0u; nth < MANY; nth++) {
        let turn = team + nth * scene.striders;
        if (turn >= turns) {
            break;
        }
        if (turn < vertex_turns) {
            let at = 64u * turn + lane;
            if (at < vertex_pairs) {
                let pair = near_pairs[at];
                if ((pair.y & PUSHES) != 0u) {
                    touched(vertex_touch(vec2<u32>(pair.x & ~MAY_MEET, pair.y)));
                }
            }
        } else {
            let at = 64u * (turn - vertex_turns) + lane;
            if (at < edge_pairs) {
                let pair = near_pairs[scene.pair_room + at];
                if ((pair.y & PUSHES) != 0u) {
                    touched(edge_touch(vec2<u32>(pair.x & ~MAY_MEET, pair.y)));
                }
            }
        }
    }
}
