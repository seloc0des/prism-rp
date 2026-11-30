#version 460

// ============================================================================
// Prism RP — Track B test readback copy
// Copies a texture Forward+ can't copy from (normal_roughness, velocity, colour) into an RGBA32F one that can be, for
// --prism-trackb-dump. Dispatched with workgroups = (ceil(width / 8), ceil(height / 8), 1).
// ============================================================================

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D u_source;
layout(set = 0, binding = 1, rgba32f) uniform writeonly image2D out_copy;

void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(pixel, imageSize(out_copy)))) {
        return;
    }
    imageStore(out_copy, pixel, texelFetch(u_source, pixel, 0));
}
