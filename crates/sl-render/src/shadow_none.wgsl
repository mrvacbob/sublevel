
// ---- Shadow rays: none (no ray queries on this adapter; appended to scene.wgsl) ---------------
fn shadow_ray(o: vec3<f32>, d: vec3<f32>, tmax: f32) -> f32 {
    return 1.0;
}
