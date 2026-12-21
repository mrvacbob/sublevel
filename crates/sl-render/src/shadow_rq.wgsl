
// ---- Shadow rays: ray query against the level (appended to scene.wgsl) -----------------------
@group(3) @binding(5) var level_as: acceleration_structure;

// 1.0 when nothing opaque lies between `o` and `o + d * tmax` (in instances `mask` selects),
// else 0.0.
fn shadow_ray(o: vec3<f32>, d: vec3<f32>, tmax: f32, mask: u32) -> f32 {
    if tmax <= 0.003 {
        return 1.0;
    }
    var rq: ray_query;
    rayQueryInitialize(&rq, level_as, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE, mask, 0.002, tmax, o, d));
    loop {
        if !rayQueryProceed(&rq) {
            break;
        }
    }
    let hit = rayQueryGetCommittedIntersection(&rq);
    return select(1.0, 0.0, hit.kind != RAY_QUERY_INTERSECTION_NONE);
}
