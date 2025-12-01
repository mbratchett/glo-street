#include <metal_stdlib>
using namespace metal;

struct KernelParams {
    float threshold;
    float knee;
    uint maskBlurRadius;
};

// YUV (video-range) to RGB using BT.709 coefficients.
static inline float3 yuvToRgb(float y, float2 uv) {
    float u = uv.x - 0.5;
    float v = uv.y - 0.5;
    float r = y + 1.5748 * v;
    float g = y - 0.1873 * u - 0.4681 * v;
    float b = y + 1.8556 * u;
    return float3(r, g, b);
}

kernel void attenuateArc(texture2d<half, access::read> yTex [[texture(0)]],
                         texture2d<half, access::read> uvTex [[texture(1)]],
                         texture2d<half, access::write> outTex [[texture(2)]],
                         constant KernelParams& params [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) {
        return;
    }

    // Sample chroma at half resolution.
    uint2 uvCoord = uint2(gid.x / 2, gid.y / 2);
    float y = yTex.read(gid).r;
    float2 uv = uvTex.read(uvCoord).rg;
    float3 rgb = yuvToRgb(y, uv);

    // Compute luminance for masking.
    float lum = dot(rgb, float3(0.2126, 0.7152, 0.0722));

    // Simple box blur for the mask to soften edges.
    float sum = 0.0;
    uint count = 0;
    uint radius = params.maskBlurRadius;
    for (int yOffset = -int(radius); yOffset <= int(radius); ++yOffset) {
        for (int xOffset = -int(radius); xOffset <= int(radius); ++xOffset) {
            uint nx = clamp<int>(int(gid.x) + xOffset, 0, int(yTex.get_width() - 1));
            uint ny = clamp<int>(int(gid.y) + yOffset, 0, int(yTex.get_height() - 1));
            sum += yTex.read(uint2(nx, ny)).r;
            count += 1;
        }
    }
    float blurred = sum / float(count);

    float mask = smoothstep(params.threshold, params.threshold + params.knee, blurred);

    // Reinhard tone map only where the mask is strong.
    float3 toned = rgb / (1.0 + rgb);
    float3 result = mix(rgb, toned, mask);

    outTex.write(half4(result, 1.0), gid);
}
