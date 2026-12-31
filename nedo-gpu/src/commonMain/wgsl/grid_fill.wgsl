// Writes every primitive to its place in the grids. The buffers `ends`,
// `sides` and `names` hold all triangles and edges in the order of their cells, the triangles first. What a search reads
// of most and what it reads of few lie apart: the box along x, the box along y and z, and a triangle's corners and its
// number, or an edge's ends, its number and the marks of what is near it
// in the mesh (GpuSearch.kt).
@group(0) @binding(1) var<storage, read> net: array<u32>;
@group(0) @binding(2) var<storage, read> boxes: array<u32>;
@group(0) @binding(3) var<storage, read_write> tally: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> starts: array<u32>;
@group(0) @binding(5) var<storage, read_write> ends: array<u32>;
@group(0) @binding(6) var<storage, read_write> names: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> sides: array<vec2<u32>>;

@compute @workgroup_size(64)
fn grid_fill(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = numbered(id);
    if (p >= scene.all_faces + scene.all_edges) {
        return;
    }
    let cell = boxes[5u * p + 3u];
    let at = starts[cell] + boxes[5u * p + 4u];
    atomicStore(&tally[cell], 0u);
    ends[at] = boxes[5u * p];
    sides[at] = vec2<u32>(boxes[5u * p + 1u], boxes[5u * p + 2u]);
    if (p < scene.all_faces) {
        let corners = net[NET_FACES] + 3u * p;
        names[at] = vec4<u32>(net[corners], net[corners + 1u], net[corners + 2u], p);
    } else {
        let ends = net[NET_EDGES] + 2u * (p - scene.all_faces);
        let e = p - scene.all_faces;
        var marks = 0u;
        if (e < scene.edges) {
            marks = net[net[NET_EDGE_MARKS] + e];
        }
        names[at] = vec4<u32>(net[ends], net[ends + 1u], e, marks);
    }
}
