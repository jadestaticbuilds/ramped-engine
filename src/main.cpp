// ============================================================================
// RAMPED — custom engine experiment
// A small game engine written from scratch in C++ (no Unity/Unreal/Godot):
//   - fixed-timestep loop, own math lib (math.h)
//   - WebGL2 renderer, GLSL ES 3.00 shaders written for this game
//   - procedural geometry only (ribbon track, car from primitives, mountains)
//   - input from JS (touch + keyboard) through exported setters
// Compiled to WebAssembly with Emscripten. Runs in the phone browser.
// ============================================================================
#include <GLES3/gl3.h>
#include <emscripten.h>
#include <emscripten/html5.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include "math.h"

// ---- JS bridge (HUD / overlays live in the page, engine calls out) --------
EM_JS(void, js_callout, (const char* txt), {
    if (window.__reCallout) window.__reCallout(UTF8ToString(txt));
});
EM_JS(void, js_runover, (float dist, int mode), {
    if (window.__reRunOver) window.__reRunOver(dist, mode);
});
EM_JS(void, js_started, (int mode), {
    if (window.__reStarted) window.__reStarted(mode);
});

// ============================================================================
// Renderer core
// ============================================================================
static GLuint compileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048]; glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        std::fprintf(stderr, "shader error: %s\n", log);
    }
    return s;
}
static GLuint makeProgram(const char* vs, const char* fs) {
    GLuint p = glCreateProgram();
    glAttachShader(p, compileShader(GL_VERTEX_SHADER, vs));
    glAttachShader(p, compileShader(GL_FRAGMENT_SHADER, fs));
    glLinkProgram(p);
    GLint ok = 0; glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) { char log[2048]; glGetProgramInfoLog(p, sizeof(log), nullptr, log); std::fprintf(stderr, "link error: %s\n", log); }
    return p;
}

// Lit material shader: directional sun + hemisphere ambient + Blinn specular
// + exponential distance fog. Optional texture. Vertex colors multiply.
static const char* LIT_VS = R"(#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNor;
layout(location=2) in vec3 aCol;
layout(location=3) in vec2 aUv;
uniform mat4 uMVP; uniform mat4 uModel;
out vec3 vNor; out vec3 vCol; out vec2 vUv; out vec3 vWorld;
void main(){
    vec4 w = uModel * vec4(aPos,1.0);
    vWorld = w.xyz;
    vNor = mat3(uModel) * aNor;
    vCol = aCol; vUv = aUv;
    gl_Position = uMVP * vec4(aPos,1.0);
})";
static const char* LIT_FS = R"(#version 300 es
precision highp float;
in vec3 vNor; in vec3 vCol; in vec2 vUv; in vec3 vWorld;
uniform vec3 uSunDir; uniform vec3 uSunCol; uniform vec3 uCamPos;
uniform vec3 uFogCol; uniform float uFogDensity;
uniform vec3 uBaseCol; uniform float uShine; uniform float uTexMix; uniform float uBlob;
uniform sampler2D uTex;
uniform sampler2D uShadowMap; uniform mat4 uLightVP; uniform float uShadowOn;
// Directional shadow factor: 3x3 PCF against the depth map, slope-scaled bias.
// Fragments outside the light frustum are fully lit (returns 1.0).
float shadowFactor(vec3 w, float ndotl){
    vec4 lp = uLightVP * vec4(w, 1.0);
    vec3 uvz = lp.xyz / lp.w * 0.5 + 0.5;
    if (uvz.x < 0.0 || uvz.x > 1.0 || uvz.y < 0.0 || uvz.y > 1.0 || uvz.z < 0.0 || uvz.z > 1.0) return 1.0;
    float bias = 0.0005 + 0.0015 * (1.0 - clamp(ndotl, 0.0, 1.0));
    vec2 texel = vec2(1.0 / 2048.0);
    float sum = 0.0;
    for (int i = -1; i <= 1; i++)
        for (int j = -1; j <= 1; j++) {
            float d = texture(uShadowMap, uvz.xy + vec2(float(i), float(j)) * texel * 1.5).r;
            sum += (uvz.z - bias <= d) ? 1.0 : 0.0;
        }
    return sum / 9.0;
}
out vec4 outColor;
void main(){
    if (uBlob > 0.5) { float a = texture(uTex, vUv).a; if (uBlob < 1.5) outColor = vec4(vec3(0.02), a * 0.45); else outColor = vec4(uBaseCol, a * 0.50); return; }
    vec3 N = normalize(vNor);
    vec3 base = uBaseCol * vCol;
    if (uTexMix > 0.001) base *= mix(vec3(1.0), texture(uTex, vUv).rgb, uTexMix);
    float ndotl = dot(N, uSunDir);
    float diff = max(ndotl, 0.0);
    float shadow = (uShadowOn > 0.5) ? shadowFactor(vWorld, ndotl) : 1.0;
    vec3 hemi = mix(vec3(0.32,0.30,0.34), vec3(0.55,0.62,0.72), N.y*0.5+0.5);
    vec3 col = base * (hemi + uSunCol * diff * shadow);
    vec3 V = normalize(uCamPos - vWorld);
    vec3 H = normalize(V + uSunDir);
    float spec = pow(max(dot(N,H),0.0), uShine) * step(0.01, uShine);
    col += uSunCol * spec * 0.6 * shadow;
    float dist = length(uCamPos - vWorld);
    float f = 1.0 - exp(-uFogDensity*uFogDensity*dist*dist);
    col = mix(col, uFogCol, clamp(f,0.0,1.0));
    outColor = vec4(col, 1.0);
})";

// Sky dome shader: vertical gradient + sun disc and glare, drawn unlit.
static const char* SKY_VS = R"(#version 300 es
layout(location=0) in vec3 aPos;
uniform mat4 uMVP;
out vec3 vDir;
void main(){ vDir = aPos; vec4 p = uMVP * vec4(aPos,1.0); gl_Position = p.xyww; })";
static const char* SKY_FS = R"(#version 300 es
precision highp float;
in vec3 vDir;
uniform vec3 uSunDir;
out vec4 outColor;
void main(){
    vec3 d = normalize(vDir);
    float h = clamp(d.y, -0.12, 1.0);
    vec3 zen = vec3(0.145,0.32,0.62);
    vec3 mid = vec3(0.45,0.63,0.83);
    vec3 hor = vec3(0.86,0.90,0.95);
    vec3 col = mix(hor, mid, smoothstep(0.0,0.22,h));
    col = mix(col, zen, smoothstep(0.18,0.75,h));
    col = mix(vec3(0.62,0.68,0.75), col, smoothstep(-0.12,0.005,d.y)); // below-horizon haze floor
    float s = max(dot(d, uSunDir), 0.0);
    col += vec3(1.0,0.93,0.78) * pow(s, 700.0) * 3.2;   // disc
    col += vec3(1.0,0.90,0.70) * pow(s, 18.0) * 0.28;   // glare
    col += vec3(0.95,0.80,0.60) * pow(s, 3.0) * 0.10;   // warm scatter
    outColor = vec4(col, 1.0);
})";

// Depth-only shader for the directional shadow map pass (position + MVP only).
static const char* DEPTH_VS = R"(#version 300 es
layout(location=0) in vec3 aPos;
uniform mat4 uMVP;
void main(){ gl_Position = uMVP * vec4(aPos,1.0); })";
static const char* DEPTH_FS = R"(#version 300 es
precision highp float;
void main(){ })";

// Orthographic projection (math.h has none; needed for the light frustum).
static Mat4 makeOrtho(float l, float r, float b, float t, float n, float f) {
    Mat4 m = Mat4::identity();
    m.m[0] = 2.0f / (r - l);  m.m[5] = 2.0f / (t - b);  m.m[10] = -2.0f / (f - n);
    m.m[12] = -(r + l) / (r - l); m.m[13] = -(t + b) / (t - b); m.m[14] = -(f + n) / (f - n);
    return m;
}

struct Mesh {
    GLuint vao = 0, vbo = 0, ebo = 0;
    int indexCount = 0;
    bool dynamic = false;
    // interleaved: pos3 nor3 col3 uv2 = 11 floats
    void build(const std::vector<float>& verts, const std::vector<unsigned int>& idx, bool dyn = false) {
        dynamic = dyn; indexCount = (int)idx.size();
        glGenVertexArrays(1, &vao); glGenBuffers(1, &vbo); glGenBuffers(1, &ebo);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(float), verts.data(), dyn ? GL_DYNAMIC_DRAW : GL_STATIC_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.size() * sizeof(unsigned int), idx.data(), GL_STATIC_DRAW);
        const GLsizei stride = 11 * sizeof(float);
        glEnableVertexAttribArray(0); glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, (void*)0);
        glEnableVertexAttribArray(1); glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, (void*)(3 * sizeof(float)));
        glEnableVertexAttribArray(2); glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, (void*)(6 * sizeof(float)));
        glEnableVertexAttribArray(3); glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, stride, (void*)(9 * sizeof(float)));
        glBindVertexArray(0);
    }
    void updateVerts(const std::vector<float>& verts) {
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(float), verts.data(), GL_DYNAMIC_DRAW);
    }
    void draw() const {
        glBindVertexArray(vao);
        glDrawElements(GL_TRIANGLES, indexCount, GL_UNSIGNED_INT, nullptr);
        glBindVertexArray(0);
    }
};

static void pushVert(std::vector<float>& v, const Vec3& p, const Vec3& n, const Vec3& c, float u, float vv) {
    v.insert(v.end(), {p.x, p.y, p.z, n.x, n.y, n.z, c.x, c.y, c.z, u, vv});
}
// Axis-aligned box appended to a vertex/index soup (for the car, built from primitives)
static void pushBox(std::vector<float>& v, std::vector<unsigned int>& idx,
                    const Vec3& c, const Vec3& h, const Vec3& col, const Mat4& rot) {
    static const float F[6][4][3] = {
        {{-1,-1, 1},{ 1,-1, 1},{ 1, 1, 1},{-1, 1, 1}}, // +z
        {{ 1,-1,-1},{-1,-1,-1},{-1, 1,-1},{ 1, 1,-1}}, // -z
        {{ 1,-1, 1},{ 1,-1,-1},{ 1, 1,-1},{ 1, 1, 1}}, // +x
        {{-1,-1,-1},{-1,-1, 1},{-1, 1, 1},{-1, 1,-1}}, // -x
        {{-1, 1, 1},{ 1, 1, 1},{ 1, 1,-1},{-1, 1,-1}}, // +y
        {{-1,-1,-1},{ 1,-1,-1},{ 1,-1, 1},{-1,-1, 1}}, // -y
    };
    static const float N[6][3] = {{0,0,1},{0,0,-1},{1,0,0},{-1,0,0},{0,1,0},{0,-1,0}};
    for (int f = 0; f < 6; f++) {
        unsigned int base = (unsigned int)(v.size() / 11);
        Vec3 n = rot.xformDir({N[f][0], N[f][1], N[f][2]}).norm();
        for (int k = 0; k < 4; k++) {
            Vec3 p = {c.x + F[f][k][0] * h.x, c.y + F[f][k][1] * h.y, c.z + F[f][k][2] * h.z};
            p = rot.xformPoint(p);
            pushVert(v, p, n, col, 0, 0);
        }
        idx.insert(idx.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
}

// Smooth value noise (interpolated lattice) + 4-octave fBm — the "more math"
// surface for texture v2: no per-pixel hash speckle anywhere.
static float vnoise2(float x, float y) {
    float ix = std::floor(x), iy = std::floor(y);
    float fx = x - ix, fy = y - iy;
    float sx = fx * fx * (3.0f - 2.0f * fx), sy = fy * fy * (3.0f - 2.0f * fy);
    float a = hash1(ix * 12.9898f + iy * 78.233f);
    float b = hash1((ix + 1.0f) * 12.9898f + iy * 78.233f);
    float c = hash1(ix * 12.9898f + (iy + 1.0f) * 78.233f);
    float d = hash1((ix + 1.0f) * 12.9898f + (iy + 1.0f) * 78.233f);
    return lerpf(lerpf(a, b, sx), lerpf(c, d, sx), sy);
}
static float fbm2(float x, float y) {
    float v = 0.0f, amp = 0.5f, f = 1.0f;
    for (int o = 0; o < 4; o++) { v += amp * vnoise2(x * f, y * f); amp *= 0.5f; f *= 2.03f; }
    return v / 0.9375f; // normalize to ~0..1
}
// Procedural ribbon texture v3 — Hot Wheels orange plastic (George, Dec 23
// 2026). 512x512, value-noise shading. u spans the full profile width
// including skirts (u = (x + 9.6) / 19.2), so the wall bands sit at
// u ~ 0.052-0.135 and 0.865-0.948 and the floor between them. Paint zones
// are computed in track-x units: vivid orange floor with transverse rib
// shading (one texture tile = 12 m of track, ribs every 0.5 m -> 24 per
// tile) and a darker center groove seam; walls a deeper orange; the top
// rail a pale stripe; the outer skirt darkest. Generated in code.
static GLuint makeTrackTexture() {
    const int S = 512;
    std::vector<unsigned char> px(S * S * 4);
    for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
        float u = x / (float)S, vv = y / (float)S;
        float tx = u * 19.2f - 9.6f;                 // texture x in track metres
        float ax = std::fabs(tx);
        float n = fbm2(u * 22.0f, vv * 22.0f);                    // fine smooth grain
        float patch = fbm2(u * 5.0f + 31.7f, vv * 5.0f + 11.3f);  // broad patchiness
        float shade = 0.93f + (n - 0.5f) * 0.09f + (patch - 0.5f) * 0.05f;
        // transverse ribs across the floor (fade out on the walls)
        float ph = std::fmod(vv * 24.0f, 1.0f);
        float ribD = std::min(ph, 1.0f - ph);
        float rib = 0.93f + 0.07f * smoothstepf(0.02f, 0.16f, ribD);
        shade *= lerpf(rib, 1.0f, smoothstepf(6.9f, 7.3f, ax));
        // floor: vivid Hot Wheels orange (#f96d00 family)
        float r = 0.976f * shade, g = 0.427f * shade, b = 0.02f * shade;
        // walls: deeper orange
        float wallM = smoothstepf(6.9f, 7.1f, ax) * (1.0f - smoothstepf(8.55f, 8.65f, ax));
        r = lerpf(r, 0.80f * shade, wallM); g = lerpf(g, 0.30f * shade, wallM); b = lerpf(b, 0.015f * shade, wallM);
        // top rail: pale stripe on the outermost part of the wall band
        float railM = smoothstepf(8.38f, 8.44f, ax) * (1.0f - smoothstepf(8.58f, 8.64f, ax));
        r = lerpf(r, 1.0f, railM); g = lerpf(g, 0.83f, railM); b = lerpf(b, 0.58f, railM);
        // outer face + skirt: darkest orange, in shadow under the rail
        float skirtM = smoothstepf(8.60f, 8.70f, ax);
        r = lerpf(r, 0.45f * shade, skirtM); g = lerpf(g, 0.18f * shade, skirtM); b = lerpf(b, 0.02f * shade, skirtM);
        // center groove seam (the Hot Wheels slot), soft-edged
        float groove = 1.0f - smoothstepf(0.02f, 0.055f, ax);
        r = lerpf(r, 0.50f * shade, groove * 0.85f); g = lerpf(g, 0.20f * shade, groove * 0.85f); b = lerpf(b, 0.01f, groove * 0.85f);
        unsigned char* p = &px[(y * S + x) * 4];
        p[0] = (unsigned char)(clampf(r, 0, 1) * 255); p[1] = (unsigned char)(clampf(g, 0, 1) * 255);
        p[2] = (unsigned char)(clampf(b, 0, 1) * 255); p[3] = 255;
    }
    GLuint t; glGenTextures(1, &t); glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, S, S, 0, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glGenerateMipmap(GL_TEXTURE_2D);
    return t;
}
// Soft radial blob (car shadow + cloud puffs)
static GLuint makeBlobTexture() {
    const int S = 128;
    std::vector<unsigned char> px(S * S * 4);
    for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
        float dx = (x - S / 2) / (float)(S / 2), dy = (y - S / 2) / (float)(S / 2);
        float d = std::sqrt(dx * dx + dy * dy);
        float a = clampf(1.0f - smoothstepf(0.25f, 1.0f, d), 0, 1);
        unsigned char* p = &px[(y * S + x) * 4];
        p[0] = p[1] = p[2] = 255; p[3] = (unsigned char)(a * 255);
    }
    GLuint t; glGenTextures(1, &t); glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, S, S, 0, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    return t;
}

// ============================================================================
// World: TRACK mode — one curved, banked, walled channel in the sky.
// George, Dec 23 2026: turns, flattened track, boosters; UP/DOWN retired
// (the real Ramped elsewhere is untouched). ONE surface function (trackY)
// remains the source of truth for physics, mesh and visual grounding.
// ============================================================================
static const float SEG = 6.0f;          // segment length (m)
static const float HALF_W = 7.0f;       // ribbon half width
static const float GRAV = 18.0f;        // the original's floaty gravity
static int   g_mode = 0;                // single TRACK mode; kept for the page bridge (run-over label)
static bool  g_running = false;

// ---- Centerline: C(z) = E(z) * S(z). S is layered sines (wandering Hot
// Wheels layout); E is a smoothstep envelope over the first 350 m so the
// spawn straight stays gentle. Phases come from a per-run seed (resetRun),
// so every run's layout differs.
static float g_ph1 = 0.0f, g_ph2 = 0.0f, g_ph3 = 0.0f; // centerline phases
static float g_q1 = 0.0f, g_q2 = 0.0f;                  // rolling-base phases
static unsigned int g_runCounter = 0;
static float centerRaw(float z) {
    return 30.0f * std::sin(z * 0.0021f + g_ph1)
         + 16.0f * std::sin(z * 0.0053f + g_ph2)
         +  6.0f * std::sin(z * 0.0137f + g_ph3);
}
static float centerC(float z) { return smoothstepf(0.0f, 350.0f, z) * centerRaw(z); }
static Vec3 headingAt(float z) { // unit forward of the track at z (XZ plane)
    float d = (centerC(z + 2.0f) - centerC(z - 2.0f)) * 0.25f;
    return Vec3{d, 0.0f, 1.0f}.norm();
}
static Vec3 rightAt(float z) { // R(z) = (H.z, -H.x): at H = +Z this is world +X
    Vec3 h = headingAt(z);
    return {h.z, 0.0f, -h.x};
}
static float centerC2(float z) { // numeric second derivative of C
    return (centerC(z + 2.0f) - 2.0f * centerC(z) + centerC(z - 2.0f)) * 0.25f;
}
// Banking: cross-slope of the surface (dy per metre of lat). Sign derivation:
// C'' > 0 means the heading rotates toward +X; the camera convention here
// makes +X screen-LEFT, so that is a left turn whose INSIDE is the +lat side
// (R ~ +X at spawn heading). The inside must be LOWER -> dy/dlat < 0 when
// C'' > 0 -> bankTilt = -C'' * k. (Verified numerically in the build report.)
static float bankTilt(float z) { return clampf(-centerC2(z) * 1600.0f, -0.30f, 0.30f); }
// Flattened terrain (George: "flatten the track"): the constant grade is
// gone; what remains is rolling ground — long swells, a medium roll, and the
// small ripple term kept from the old undulation.
static float rollingBase(float z) {
    return 2.2f * std::sin(z * 0.016f + g_q1)
         + 1.1f * std::sin(z * 0.043f + g_q2)
         + 0.15f * std::sin(z * 0.11f);
}
static float baseY(float z) { return rollingBase(z); }
// Kickers: every 7th segment is a leaning dome. Lean direction from a seeded hash.
static bool isKicker(int seg) { return seg >= 4 && (seg % 7) == 3; }
static float kickerLean(int seg) { return (hash1((float)seg * 3.17f) - 0.5f) * 2.0f * 0.85f; } // -0.85..0.85
static float kickerHeight(int seg) { return 2.6f + hash1((float)seg * 1.71f) * 1.6f; }
// Hot Wheels channel wall (George, Dec 23 2026): beyond the floor edge the
// surface rises along a banked curve to a 2.2 m wall top at |x| = 8.1, held
// to the ribbon edge 8.6. pow(smoothstep, 1.5) keeps the foot gentle (flat
// tangent at the floor) and the top half steep, and is C1 at both ends so
// trackNormal() stays sane across the bank.
static const float RIBBON_EDGE = 8.6f;   // |x| of the wall top outer edge
static const float WALL_H = 2.2f;
static float wallHeight(float ax) {
    float t = clampf((ax - HALF_W) / 1.1f, 0.0f, 1.0f);
    float s = t * t * (3.0f - 2.0f * t);
    return WALL_H * std::pow(s, 1.5f);
}
// Full surface height of the ribbon at world (x, z). The lateral coordinate
// is measured from the centerline: lat = x - C(z). Surface = rolling base
// + banking (lat * bankTilt) + kicker dome/lean (floor only) + channel wall.
static float trackY(float x, float z) {
    float lat = x - centerC(z);
    float y = baseY(z) + lat * bankTilt(z);
    float lc = clampf(lat, -HALF_W, HALF_W); // kicker/lean terms live on the floor only
    float sf = z / SEG;
    int seg = (int)std::floor(sf);
    for (int s = seg - 1; s <= seg + 1; s++) {
        if (!isKicker(s)) continue;
        float t = (z - s * SEG) / SEG;               // 0..1 across the kicker segment
        if (t < -0.25f || t > 1.25f) continue;
        float dome = std::sin(clampf(t, 0.0f, 1.0f) * 3.14159f);
        dome = std::pow(dome, 1.4f);
        float edge = smoothstepf(-0.25f, 0.05f, t) * (1.0f - smoothstepf(0.95f, 1.25f, t));
        y += kickerHeight(s) * dome * edge;
        y += kickerLean(s) * (lc / HALF_W) * dome * edge * 2.2f;  // the lean that walks you sideways
    }
    y += wallHeight(std::fabs(lat)); // the channel wall rides the terrain and the kickers too
    return y;
}
// ---- Boost pads (George, Dec 23 2026: "a speed booster every so often"):
// one pad per 220 m cell of track, 12 m long, start jittered inside the cell
// by a deterministic hash. Pad spans |lat| < 6.5 (visual mesh matches).
static int boostCellOf(float z) { return (int)std::floor(z / 220.0f); }
static float boostCellStart(int k) { return k * 220.0f + hash1((float)(k + 13) * 7.31f) * 60.0f; }
static Vec3 trackNormal(float x, float z) {
    float e = 0.35f;
    float dx = trackY(x + e, z) - trackY(x - e, z);
    float dz = trackY(x, z + e) - trackY(x, z - e);
    return Vec3{-dx / (2 * e), 1.0f, -dz / (2 * e)}.norm();
}

// ---- Track mesh: sliding window of segments, rebuilt as the car advances --
static const int TRACK_SEGS = 260;      // ~1560 m of ribbon in view
static Mesh g_track;
static Mesh g_boostMesh;
static int g_trackStartSeg = -100000;
// World position of the surface point at (lat, z): center + R * lat in XZ.
// trackY is evaluated at that world point, so mesh and physics agree.
static Vec3 surfPoint(float lat, float z) {
    Vec3 R = rightAt(z);
    float cx = centerC(z);
    return {cx + R.x * lat, 0.0f, z + R.z * lat};
}
static void buildBoostMesh(int startSeg) {
    // One merged mesh of every boost pad intersecting the window; each pad
    // is a small grid draped on the surface (corners/edges sampled from
    // trackY like the track mesh), drawn pulsing with the lit program.
    std::vector<float> v; std::vector<unsigned int> idx;
    const float z0 = startSeg * SEG, z1 = z0 + TRACK_SEGS * SEG;
    const int LZ = 6; // segments along the 12 m pad
    static const float LX[5] = {-6.5f, -3.25f, 0.0f, 3.25f, 6.5f};
    for (int k = boostCellOf(z0) - 1; k <= boostCellOf(z1) + 1; k++) {
        float ps = boostCellStart(k);
        if (ps + 12.0f < z0 || ps > z1) continue;
        unsigned int base0 = (unsigned int)(v.size() / 11);
        for (int j = 0; j <= LZ; j++) {
            float z = ps + j * (12.0f / LZ);
            for (int q = 0; q < 5; q++) {
                Vec3 wp = surfPoint(LX[q], z);
                float y = trackY(wp.x, wp.z) + 0.07f;
                pushVert(v, {wp.x, y, wp.z}, trackNormal(wp.x, wp.z), {1, 1, 1}, (LX[q] + 6.5f) / 13.0f, j / (float)LZ);
            }
        }
        for (int j = 0; j < LZ; j++) {
            int a = (int)base0 + j * 5, b = a + 5;
            for (int q = 0; q < 4; q++)
                idx.insert(idx.end(), {(unsigned)(a + q), (unsigned)(b + q), (unsigned)(b + q + 1),
                                       (unsigned)(a + q), (unsigned)(b + q + 1), (unsigned)(a + q + 1)});
        }
    }
    if (g_boostMesh.vao == 0) g_boostMesh.build(v, idx, true);
    else {
        glBindBuffer(GL_ARRAY_BUFFER, g_boostMesh.vbo);
        glBufferData(GL_ARRAY_BUFFER, v.size() * sizeof(float), v.data(), GL_DYNAMIC_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, g_boostMesh.ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.size() * sizeof(unsigned int), idx.data(), GL_STATIC_DRAW);
        g_boostMesh.indexCount = (int)idx.size();
    }
}
static void buildTrackWindow(int startSeg) {
    g_trackStartSeg = startSeg;
    // Rows every SEG/4 (1.5 m) over the same ~1560 m window, so the rendered
    // chords hug the analytic surface on curved kicker faces.
    // The mesh is render-only: physics reads trackY() directly, never the mesh.
    const int ROWS = TRACK_SEGS * 4;
    const float ROW_STEP = SEG * 0.25f;
    const float z0 = startSeg * SEG;
    std::vector<float> v; v.reserve((ROWS + 1) * 27 * 11);
    std::vector<unsigned int> idx;
    // Cross-section of the Hot Wheels channel, 23 points in LAT: outer skirt,
    // wall outer face, rounded top rail (8.6 -> 8.88), wall inner face sampled
    // up the bank, flat floor between the wall bases. Every point with
    // |lat| <= 8.6 sits at y = trackY(world point) EXACTLY — the visible wall
    // is the physics wall. Beyond the rail, heights hang off that side's
    // rail-top height (banking makes the two rails differ).
    static const float XS[23] = {-9.60f, -9.30f, -8.88f, -8.60f, -8.40f, -8.05f, -7.70f, -7.35f, -7.00f, -4.70f, -2.35f, 0.0f,
                                  2.35f, 4.70f, 7.00f, 7.35f, 7.70f, 8.05f, 8.40f, 8.60f, 8.88f, 9.30f, 9.60f};
    static const int NX = 23;
    for (int i = 0; i <= ROWS; i++) {
        float z = z0 + i * ROW_STEP;
        float railY[2];
        for (int s = 0; s < 2; s++) {
            Vec3 rp = surfPoint(s == 0 ? -RIBBON_EDGE : RIBBON_EDGE, z);
            railY[s] = trackY(rp.x, rp.z);
        }
        for (int k = 0; k < NX; k++) {
            float lat = XS[k];
            float alat = std::fabs(lat);
            Vec3 wp = surfPoint(lat, z);
            float y; Vec3 n;
            if (alat <= RIBBON_EDGE) {
                y = trackY(wp.x, wp.z);
                n = trackNormal(wp.x, wp.z); // every top vertex at its own point, wall included
            } else { // rail cap, outer face, skirt: hang off this side's rail height
                float drop = (alat <= 8.88f) ? 0.10f : (alat <= 9.30f ? 1.35f : 2.90f);
                y = railY[lat < 0 ? 0 : 1] - drop;
                Vec3 ep = surfPoint(std::copysign(RIBBON_EDGE, lat), z);
                Vec3 tn = trackNormal(ep.x, ep.z);
                Vec3 R = rightAt(z), H = headingAt(z);
                n = (R * (lat < 0 ? -0.85f : 0.85f) + Vec3{0, 0.30f, 0} + H * tn.dot(H)).norm(); // tilted outward, keeps the along-track slope
            }
            pushVert(v, {wp.x, y, wp.z}, n, {1, 1, 1}, (lat + 9.6f) / 19.2f, z / SEG * 0.5f);
        }
        if (i > 0) {
            int a = (i - 1) * NX, b = i * NX;
            for (int k = 0; k < NX - 1; k++)
                idx.insert(idx.end(), {(unsigned)(a + k), (unsigned)(b + k), (unsigned)(b + k + 1),
                                       (unsigned)(a + k), (unsigned)(b + k + 1), (unsigned)(a + k + 1)});
        }
    }
    // slab sides + underside below the skirt (solid slab: the car can see the edge it slides on)
    int sideBase = (int)(v.size() / 11);
    for (int i = 0; i <= ROWS; i++) {
        float z = z0 + i * ROW_STEP;
        for (int s = 0; s < 2; s++) {
            float lat = s == 0 ? -9.6f : 9.6f;
            Vec3 wp = surfPoint(lat, z);
            Vec3 ep = surfPoint(s == 0 ? -RIBBON_EDGE : RIBBON_EDGE, z);
            float yt = trackY(ep.x, ep.z) - 2.90f; // meets the skirt's bottom point
            Vec3 R = rightAt(z);
            Vec3 nrm = R * (s == 0 ? -1.0f : 1.0f);
            pushVert(v, {wp.x, yt, wp.z}, nrm, {0.45f, 0.5f, 0.58f}, s == 0 ? 0.0f : 1.0f, z / SEG * 0.5f);
            pushVert(v, {wp.x, yt - 2.0f, wp.z}, nrm, {0.30f, 0.34f, 0.42f}, s == 0 ? 0.0f : 1.0f, z / SEG * 0.5f);
        }
        if (i > 0) {
            int a = sideBase + (i - 1) * 4, b = sideBase + i * 4;
            idx.insert(idx.end(), {(unsigned)a, (unsigned)b, (unsigned)(b + 1), (unsigned)a, (unsigned)(b + 1), (unsigned)(a + 1)});
            idx.insert(idx.end(), {(unsigned)(a + 2), (unsigned)(a + 3), (unsigned)(b + 3), (unsigned)(a + 2), (unsigned)(b + 3), (unsigned)(b + 2)});
        }
    }
    if (g_track.vao == 0) g_track.build(v, idx, true);
    else { // topology is identical every rebuild; refresh both buffers
        glBindBuffer(GL_ARRAY_BUFFER, g_track.vbo);
        glBufferData(GL_ARRAY_BUFFER, v.size() * sizeof(float), v.data(), GL_DYNAMIC_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, g_track.ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.size() * sizeof(unsigned int), idx.data(), GL_STATIC_DRAW);
        g_track.indexCount = (int)idx.size();
    }
    buildBoostMesh(startSeg);
}

// ---- Backdrop: two layered mountain rings (procedural silhouettes) --------
static float vnoise(float x, float seed) { // smooth value noise for ridge profiles
    float i = std::floor(x), f = x - i;
    float t = f * f * (3 - 2 * f);
    return lerpf(hash1(seed + i * 1.37f), hash1(seed + (i + 1) * 1.37f), t);
}
static Mesh makeMountainRing(float radius, float maxH, float seed, const Vec3& low, const Vec3& high) {
    // Proper radial grid terrain: NC columns wrapped seam-free around the ring,
    // NR rows running outer base -> crest -> inner face (we view the inner face).
    // Smooth per-vertex normals from central differences give the sun real
    // slopes to model — this replaces the old 2-vertex silhouette strip.
    const int NC = 420, NR = 16;
    std::vector<Vec3> pos(NC * NR);
    std::vector<float> peak(NC), rad(NC);
    for (int i = 0; i < NC; i++) {
        rad[i] = radius * (0.94f + vnoise(i * 0.35f, seed + 40.0f) * 0.12f);
        peak[i] = (0.30f + vnoise(i * 0.16f, seed) * 0.55f + vnoise(i * 0.55f, seed + 9.0f) * 0.30f) * maxH;
    }
    for (int i = 0; i < NC; i++) {
        float a = i / (float)NC * 6.28318f;
        float sa = std::sin(a), ca = std::cos(a);
        float rOut = rad[i] * 1.16f, rIn = rad[i] * 0.84f;
        for (int j = 0; j < NR; j++) {
            float t = j / (float)(NR - 1);
            float y, r;
            if (t < 0.5f) { // outer base up to the crest
                float u = t * 2.0f, s = u * u * (3.0f - 2.0f * u);
                y = -140.0f + peak[i] * s; r = lerpf(rOut, rad[i], s);
            } else {       // crest down the inner face
                float u = (t - 0.5f) * 2.0f, s = u * u * (3.0f - 2.0f * u);
                y = -140.0f + peak[i] * (1.0f - s); r = lerpf(rad[i], rIn, s);
            }
            pos[i * NR + j] = {sa * r, y, ca * r};
        }
    }
    std::vector<float> v; v.reserve(NC * NR * 11);
    std::vector<unsigned int> idx;
    for (int i = 0; i < NC; i++) {
        int ip = (i + 1) % NC, im = (i - 1 + NC) % NC;
        float a = i / (float)NC * 6.28318f;
        Vec3 ref{-std::sin(a), 0.45f, -std::cos(a)}; // toward the ring interior, slightly up
        for (int j = 0; j < NR; j++) {
            int jp = std::min(j + 1, NR - 1), jm = std::max(j - 1, 0);
            Vec3 dC = pos[ip * NR + j] - pos[im * NR + j];   // around the ring (wrapped)
            Vec3 dR = pos[i * NR + jp] - pos[i * NR + jm];   // across the profile
            Vec3 n = dR.cross(dC);
            if (n.dot(ref) < 0) n = n * -1.0f;
            n = n.norm();
            Vec3 P = pos[i * NR + j];
            float hf = clampf((P.y + 140.0f) / maxH, 0.0f, 1.0f);
            Vec3 rock{lerpf(low.x, high.x, hf), lerpf(low.y, high.y, hf), lerpf(low.z, high.z, hf)};
            // snow: high AND gentle slope, both blended smoothly
            float snow = smoothstepf(0.38f, 0.72f, hf) * smoothstepf(0.55f, 0.78f, n.y);
            Vec3 c{lerpf(rock.x, 1.0f, snow), lerpf(rock.y, 1.0f, snow), lerpf(rock.z, 1.05f, snow)};
            pushVert(v, P, n, c, 0, hf);
        }
    }
    for (int i = 0; i < NC; i++) {
        int in = (i + 1) % NC;
        for (int j = 0; j < NR - 1; j++) {
            unsigned a0 = (unsigned)(i * NR + j), b0 = (unsigned)(in * NR + j);
            idx.insert(idx.end(), {a0, b0, b0 + 1, a0, b0 + 1, a0 + 1});
        }
    }
    Mesh m; m.build(v, idx); return m;
}
// ---- Sky dome --------------------------------------------------------------
static Mesh makeSky() {
    std::vector<float> v; std::vector<unsigned int> idx;
    const int W = 32, H = 16;
    for (int j = 0; j <= H; j++) for (int i = 0; i <= W; i++) {
        float phi = j / (float)H * 3.14159f, th = i / (float)W * 6.28318f;
        Vec3 p{std::sin(phi) * std::sin(th), std::cos(phi), std::sin(phi) * std::cos(th)};
        pushVert(v, p * 6000.0f, p, {1, 1, 1}, 0, 0);
        if (j < H && i < W) { int a = j * (W + 1) + i, b = a + W + 1; idx.insert(idx.end(), {(unsigned)a, (unsigned)(a + 1), (unsigned)b, (unsigned)(a + 1), (unsigned)(b + 1), (unsigned)b}); }
    }
    Mesh m; m.build(v, idx); return m;
}
// ---- Clouds: soft billboards scattered high -------------------------------
struct Cloud { Vec3 pos; float scale; };
static std::vector<Cloud> g_clouds;
static Mesh g_cloudQuad;

// ============================================================================
// Car + physics
// ============================================================================
struct Car {
    Vec3 pos{0, 0, 0}, vel{0, 0, 0};
    bool grounded = true;
    float pitch = 0, roll = 0;          // visual/air orientation (radians)
    float pitchAccum = 0, rollAccum = 0; // stunt accounting while airborne
    float airTime = 0;
    float dist = 0;                     // arc length along the track this run
    float wheelSpin = 0;
    int stunts = 0;
};
static Car g_car;
// Penetration instrument: max pre-resolution depth (m) the car has sunk below
// the ribbon surface while over it, this run. The slab rule says this should
// stay at substep-travel scale; tests/clip-test.js asserts < 0.6 m.
static float g_clipMax = 0;
static float g_maxXLow = 0;      // max |lat| while grounded / below the wall top
static float g_outsideDepth = 0; // deepest below floor level while off-ribbon
static float g_steer = 0;      // -1..1 (JS input)
static float g_pitchIn = 0;    // -1..1 (JS input, air only)
static bool  g_stabilize = false;
static int   g_boosts = 0;              // boost pads triggered this run
static int   g_lastBoostCell = -100000; // last boost cell triggered (one shot per cell)
static float g_boostKick = 0;           // FOV kick envelope, set on boost, decays in frame()

static void resetRun() {
    g_clipMax = 0;
    g_maxXLow = 0;
    g_outsideDepth = 0;
    g_boosts = 0;
    g_lastBoostCell = -100000;
    g_boostKick = 0;
    // Per-run layout seed: run counter + wall clock, hashed into the
    // centerline and rolling-base phases — every run's track differs.
    g_runCounter++;
    float seed = (float)g_runCounter * 12.9898f + (float)(emscripten_get_now() * 0.001);
    g_ph1 = hash1(seed * 1.13f) * 6.28318f;
    g_ph2 = hash1(seed * 2.71f) * 6.28318f;
    g_ph3 = hash1(seed * 4.37f) * 6.28318f;
    g_q1  = hash1(seed * 6.53f) * 6.28318f;
    g_q2  = hash1(seed * 8.91f) * 6.28318f;
    g_car = Car();
    float sx = centerC(2.0f);
    g_car.pos = {sx, trackY(sx, 2.0f) + 0.55f, 2.0f};
    Vec3 H = headingAt(2.0f);
    g_car.vel = {H.x * 10.0f, 0.0f, H.z * 10.0f};
    int startSeg = -6;
    buildTrackWindow(startSeg);
}

static void callout(const char* s) { js_callout(s); }

static void stepPhysics(float dt) {
    Car& c = g_car;
    // Track frame at the car: heading H (forward), right R. All drive forces
    // are expressed in this frame; gravity and the contact slide stay world.
    Vec3 H = headingAt(c.pos.z), R = rightAt(c.pos.z);
    float vF = c.vel.dot(H);   // forward speed along the track
    float vR = c.vel.dot(R);   // lateral speed along the track's right
    float speed = c.vel.len();

    // --- forces
    Vec3 acc{0, -GRAV * (g_stabilize && !c.grounded ? 0.72f : 1.0f), 0};
    // Engine: auto-accelerate along H at 42 m/s^2 (TRACK mode: speed comes
    // from the engine and the boosters, not from a constant grade), opposed
    // by quadratic drag -> terminal ~70 m/s on the flat. No braking.
    {
        float engineA = c.grounded ? 42.0f : 3.0f;
        acc += H * engineA;
        acc += c.vel * (-0.0085f * speed);
    }
    // Steering overhaul numbers carried into the track frame (George, Dec 23
    // 2026): strong force AND strong lateral grip so direction changes bite;
    // authority tapers with speed. Grip damps the R-component of velocity.
    float steerTaper = clampf(1.2f - 0.0035f * speed, 0.5f, 1.0f);
    if (c.grounded) {
        acc += R * (g_steer * 44.0f * steerTaper);
        acc += R * (-vR * 1.4f); // lateral grip
    } else {
        acc += R * (g_steer * 7.5f * steerTaper);   // air steering: same hands, gentler authority
        acc += R * (-vR * 0.08f);
    }
    c.vel += acc * dt;

    // --- air orientation + stunt accounting
    if (!c.grounded) {
        float pitchRate = g_pitchIn * 4.3f;
        float rollRate = g_steer * 3.6f;
        if (g_stabilize) {
            // STABILIZE = ACTIVE LEVELER (George, Dec 23 2026: "hard to flip
            // the car so it's level"). While held, each axis with NO manual
            // input rotates toward the landing attitude of the surface below
            // at up to 3.2 rad/s, shortest arc (nearest 2pi equivalent, so a
            // car mid-flip levels the short way). An axis WITH input is left
            // entirely to that input. Gravity softening lives in the forces.
            // Targets are sampled in the track frame: pitch from the surface
            // ahead/behind along H, roll from the surface at +-R (the same
            // construction the render grounding uses, so they agree).
            if (std::fabs(g_pitchIn) < 0.05f) {
                pitchRate = 0.0f;
                float pitchTarget = std::atan2(
                    trackY(c.pos.x - H.x * 1.2f, c.pos.z - H.z * 1.2f) -
                    trackY(c.pos.x + H.x * 1.2f, c.pos.z + H.z * 1.2f), 2.4f);
                float goal = pitchTarget + 6.28318f * std::round((c.pitch - pitchTarget) / 6.28318f);
                c.pitch += clampf(goal - c.pitch, -3.2f * dt, 3.2f * dt);
            }
            if (std::fabs(g_steer) < 0.05f) {
                rollRate = 0.0f;
                Vec3 pl{c.pos.x - R.x * 0.95f, 0.0f, c.pos.z - R.z * 0.95f};
                Vec3 pr{c.pos.x + R.x * 0.95f, 0.0f, c.pos.z + R.z * 0.95f};
                float rollTarget = std::atan2(trackY(pr.x, pr.z) - trackY(pl.x, pl.z), 1.9f);
                float goal = rollTarget + 6.28318f * std::round((c.roll - rollTarget) / 6.28318f);
                c.roll += clampf(goal - c.roll, -3.2f * dt, 3.2f * dt);
            }
        }
        c.pitch += pitchRate * dt; c.roll += rollRate * dt;
        c.pitchAccum += pitchRate * dt; c.rollAccum += rollRate * dt;
        c.airTime += dt;
        if (std::fabs(c.pitchAccum) >= 6.28318f) {
            callout(c.pitchAccum > 0 ? "BACKFLIP +stunt" : "FRONTFLIP +stunt");
            c.pitchAccum = std::fmod(c.pitchAccum, 6.28318f); c.stunts++;
        }
        if (std::fabs(c.rollAccum) >= 6.28318f) {
            callout("BARREL ROLL +stunt");
            c.rollAccum = std::fmod(c.rollAccum, 6.28318f); c.stunts++;
        }
    }

    // --- integrate
    c.pos += c.vel * dt;
    c.wheelSpin += vF * dt / 0.34f;
    // Lateral offset from the centerline at the NEW position (offset vector
    // is (dx, 0) in XZ at parameter z; lat = offset . R). Contact, boost,
    // containment and the instruments all read this one value.
    float lat = (c.pos.x - centerC(c.pos.z)) * R.x;
    // Distance is arc length along the track now (the centerline wanders, so
    // world z no longer measures the run).
    if (g_running) c.dist += vF * dt;

    // --- ground contact: solid slab, slide on contact, never phase through.
    // The surface includes the channel wall, so contact samples the real lat
    // out to the ribbon edge: pressing into the bank rides it up and the
    // tilted normal slides the car along it, like the floor but sideways.
    bool onRibbon = std::fabs(lat) <= RIBBON_EDGE;
    float gy = onRibbon ? trackY(c.pos.x, c.pos.z) : -1e9f;
    if (onRibbon) { // instrument: how deep are we BEFORE this substep resolves it?
        float pen = gy - (c.pos.y - 0.55f);
        if (pen > g_clipMax) g_clipMax = pen;
    }
    // NOTE: no vel.y gate here — an earlier port had `vel.y <= 2.0f`, which
    // skipped contact for whole substeps while driving up steep kicker faces
    // (vel.y >> 2) and let the car phase into the dome (George, Dec 23 2026).
    if (onRibbon && c.pos.y - 0.55f <= gy) {
        Vec3 n = trackNormal(c.pos.x, c.pos.z);
        c.pos.y = gy + 0.55f;
        float vn = c.vel.dot(n);
        if (vn < 0) c.vel -= n * vn;      // remove only the into-surface part: slide, don't stop
        if (!c.grounded && c.airTime > 0.45f) {
            if (std::fabs(c.pitchAccum) > 1.2f || std::fabs(c.rollAccum) > 1.2f)
                callout("ROUGH LANDING");
            else if (c.airTime > 1.4f) callout("CLEAN LANDING");
        }
        c.grounded = true; c.airTime = 0; c.pitchAccum = 0; c.rollAccum = 0;
        // settle visual orientation onto the surface (track frame: ahead and
        // behind are along H now, not world +-z)
        float pitchT = std::atan2(
            trackY(c.pos.x - H.x * 1.2f, c.pos.z - H.z * 1.2f) -
            trackY(c.pos.x + H.x * 1.2f, c.pos.z + H.z * 1.2f), 2.4f);
        c.pitch = lerpf(c.pitch, pitchT, 0.35f);
        c.roll = lerpf(c.roll, clampf(-g_steer * 0.10f, -0.2f, 0.2f), 0.3f);
        // --- boost pads: grounded, inside a pad's z range and |lat| span,
        // one shot per cell. The kick goes along the heading, horizontal.
        int cell = boostCellOf(c.pos.z);
        if (cell != g_lastBoostCell && std::fabs(lat) < 6.5f) {
            float ps = boostCellStart(cell);
            if (c.pos.z >= ps && c.pos.z <= ps + 12.0f) {
                g_lastBoostCell = cell;
                g_boosts++;
                g_boostKick = 1.0f;
                c.vel += Vec3{H.x, 0.0f, H.z} * 24.0f;
                callout("BOOST");
            }
        }
    } else {
        c.grounded = false;
    }

    // --- wall containment in lat (George, Dec 23 2026: walls catch
    // EVERYTHING). While the car is grounded, or flying with its bottom
    // below the catch ceiling (wall top + 10 m above the CENTER surface —
    // the wall's invisible catch-fence), the channel always catches it:
    // lat is clamped at +-8.35 and only the outward lateral velocity is
    // killed, so it slides along the wall. Only a car flying ABOVE the
    // catch ceiling is unclamped, and the catch below drops it back in the
    // moment it descends toward the track outside the walls. Runs after
    // contact resolution so it never fights the ground slide on the bank.
    {
        Vec3 ctr = surfPoint(0.0f, c.pos.z);
        float ceilY = trackY(ctr.x, ctr.z) + WALL_H + 10.0f;
        if ((c.grounded || (c.pos.y - 0.55f) < ceilY) && std::fabs(lat) > 8.35f) {
            float clamped = lat > 0 ? 8.35f : -8.35f;
            c.pos.x += (clamped - lat) * R.x;
            c.pos.z += (clamped - lat) * R.z;
            float outR = c.vel.dot(R) * (lat > 0 ? 1.0f : -1.0f); // outward lateral speed
            if (outR > 0) c.vel -= R * (c.vel.dot(R));
            lat = clamped;
        }
    }

    // --- walls catch everything (George, Dec 23 2026): a run NEVER ends
    // from a fall. If the car escapes the channel and drops away — off the
    // side and below the surface, or fallen deep in any case — drop it back
    // in over the centerline at the same z, keeping most of its forward
    // speed. Runs now end only through re_end_run() (the END RUN button).
    if (g_running) {
        Vec3 ctr = surfPoint(0.0f, c.pos.z);
        float surfC = trackY(ctr.x, ctr.z);
        // containment instruments (tests read these; race-free, per-substep)
        if (c.grounded || (c.pos.y - 0.55f) < surfC + WALL_H - 0.15f) {
            float al = std::fabs(lat);
            if (al > g_maxXLow) g_maxXLow = al;
        }
        if (std::fabs(lat) > RIBBON_EDGE) {
            float depth = surfC - (c.pos.y - 0.55f);
            if (depth > g_outsideDepth) g_outsideDepth = depth;
        }
        bool escaped = std::fabs(lat) > RIBBON_EDGE && c.pos.y < surfC - 4.0f;
        bool deepFall = c.pos.y < surfC - 55.0f;
        // descending back into the catch zone while outside the walls:
        // caught at the ceiling, never allowed to fall outside the track
        bool reentry = std::fabs(lat) > RIBBON_EDGE && c.vel.y < 0.0f &&
                       (c.pos.y - 0.55f) < surfC + WALL_H + 10.0f;
        if (escaped || deepFall || reentry) {
            float fwd = std::max(vF * 0.55f, 20.0f);
            c.pos = {ctr.x, surfC + 3.0f, c.pos.z};
            c.vel = {H.x * fwd, -2.0f, H.z * fwd};
            c.pitch = c.roll = c.pitchAccum = c.rollAccum = 0.0f;
            c.grounded = false; c.airTime = 0; c.stunts = 0;
            callout("BACK ON TRACK");
        }
    }
    // --- slide the track window
    int seg = (int)std::floor(c.pos.z / SEG);
    if (seg - 30 > g_trackStartSeg) buildTrackWindow(seg - 30);
}

// ============================================================================
// Scene assembly + render
// ============================================================================
static GLuint g_litProg = 0, g_skyProg = 0, g_depthProg = 0;
static GLuint g_trackTex = 0, g_blobTex = 0;
static GLuint g_shadowTex = 0, g_shadowFBO = 0;
static const int SHADOW_RES = 2048;
static Mat4 g_lightVP = Mat4::identity();
static Mesh g_sky, g_mtnFar, g_mtnNear, g_mtnFoot, g_carBody, g_wheel, g_blob;
static Vec3 g_sunDir = Vec3{0.35f, 0.80f, -0.50f}.norm(); // high, slightly behind the chase camera
static Vec3 g_camPos, g_camTarget;
static float g_fovKick = 0;

static void buildCarMeshes() {
    {   // body: primitives only — lower body, cabin, spoiler. Jade-gloss paint via material.
        std::vector<float> v; std::vector<unsigned int> idx;
        Mat4 I = Mat4::identity();
        Vec3 paint{0.07f, 0.60f, 0.40f};       // jade
        Vec3 dark{0.05f, 0.06f, 0.08f};
        Vec3 glass{0.35f, 0.52f, 0.70f};
        Vec3 tail{0.95f, 0.12f, 0.10f};
        pushBox(v, idx, {0, 0.32f, 0}, {0.92f, 0.26f, 2.05f}, paint, I);            // main body
        pushBox(v, idx, {0, 0.20f, 1.55f}, {0.88f, 0.16f, 0.45f}, paint, I);        // nose taper block
        pushBox(v, idx, {0, 0.66f, -0.25f}, {0.78f, 0.20f, 0.95f}, glass, I);       // cabin
        pushBox(v, idx, {0, 0.52f, -0.25f}, {0.84f, 0.07f, 1.05f}, paint, I);       // roof rails hint
        pushBox(v, idx, {0, 0.78f, -1.95f}, {0.95f, 0.05f, 0.32f}, dark, I);        // spoiler wing
        pushBox(v, idx, {-0.7f, 0.58f, -1.9f}, {0.06f, 0.18f, 0.06f}, dark, I);     // spoiler struts
        pushBox(v, idx, {0.7f, 0.58f, -1.9f}, {0.06f, 0.18f, 0.06f}, dark, I);
        pushBox(v, idx, {0, 0.13f, 0}, {0.96f, 0.10f, 2.0f}, dark, I);              // undertray
        pushBox(v, idx, {0, 0.42f, -2.06f}, {0.80f, 0.07f, 0.03f}, tail, I);        // tail light strip (the face the camera sees)
        pushBox(v, idx, {0, 0.40f, 2.06f}, {0.70f, 0.06f, 0.03f}, {0.9f, 0.92f, 0.85f}, I); // headlight strip
        g_carBody.build(v, idx);
    }
    {   // wheel: true cylinder, 28 radial segments — tread band, sidewall rings,
        // and a spoked rim face on BOTH sides so the spin reads at speed.
        // Local frame unchanged: circle in XY, radius 0.34, width along Z +-0.22.
        std::vector<float> v; std::vector<unsigned int> idx;
        const int S = 28;
        const float R = 0.34f, HW = 0.22f;
        const Vec3 tread{0.05f, 0.05f, 0.055f};   // near-black rubber
        const Vec3 sidewall{0.10f, 0.10f, 0.11f};
        const Vec3 rim{0.55f, 0.57f, 0.60f};      // medium grey spokes
        const Vec3 gap{0.16f, 0.17f, 0.19f};      // dark between spokes
        const Vec3 hub{0.12f, 0.12f, 0.13f};
        auto ringPt = [](float r, float a) { return Vec3{std::cos(a) * r, std::sin(a) * r, 0.0f}; };
        // tread band: quads around the circumference, radial normals
        for (int i = 0; i < S; i++) {
            float a0 = i / (float)S * 6.28318f, a1 = (i + 1) / (float)S * 6.28318f;
            float am = (a0 + a1) * 0.5f;
            Vec3 n{std::cos(am), std::sin(am), 0};
            Vec3 p0 = ringPt(R, a0), p1 = ringPt(R, a1);
            unsigned int base = (unsigned int)(v.size() / 11);
            pushVert(v, {p0.x, p0.y, -HW}, n, tread, 0, 0);
            pushVert(v, {p1.x, p1.y, -HW}, n, tread, 0, 0);
            pushVert(v, {p1.x, p1.y, HW}, n, tread, 0, 0);
            pushVert(v, {p0.x, p0.y, HW}, n, tread, 0, 0);
            idx.insert(idx.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        }
        // caps on both sides: sidewall annulus (R -> 0.24), spoked rim ring
        // (0.24 -> 0.07, vertex colors alternate 6 spokes / gaps), hub fan.
        for (int side = 0; side < 2; side++) {
            float zs = side == 0 ? -HW : HW;
            float zn = side == 0 ? -1.0f : 1.0f;
            Vec3 n{0, 0, zn};
            float zo = zs + zn * 0.006f; // rim face a hair proud of the sidewall
            for (int i = 0; i < S; i++) {
                float a0 = i / (float)S * 6.28318f, a1 = (i + 1) / (float)S * 6.28318f;
                Vec3 o0 = ringPt(R, a0), o1 = ringPt(R, a1);
                Vec3 i0 = ringPt(0.24f, a0), i1 = ringPt(0.24f, a1);
                unsigned int base = (unsigned int)(v.size() / 11);
                pushVert(v, {o0.x, o0.y, zs}, n, sidewall, 0, 0);
                pushVert(v, {o1.x, o1.y, zs}, n, sidewall, 0, 0);
                pushVert(v, {i1.x, i1.y, zs}, n, sidewall, 0, 0);
                pushVert(v, {i0.x, i0.y, zs}, n, sidewall, 0, 0);
                if (side == 0) idx.insert(idx.end(), {base, base + 2, base + 1, base, base + 3, base + 2});
                else idx.insert(idx.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
                // rim ring quad, colored by angle: 6 spokes
                Vec3 m0 = ringPt(0.07f, a0), m1 = ringPt(0.07f, a1);
                Vec3 c0 = std::fmod(a0 / 6.28318f * 6.0f, 1.0f) < 0.52f ? rim : gap;
                Vec3 c1 = std::fmod(a1 / 6.28318f * 6.0f, 1.0f) < 0.52f ? rim : gap;
                base = (unsigned int)(v.size() / 11);
                pushVert(v, {i0.x, i0.y, zo}, n, c0, 0, 0);
                pushVert(v, {i1.x, i1.y, zo}, n, c1, 0, 0);
                pushVert(v, {m1.x, m1.y, zo}, n, c1, 0, 0);
                pushVert(v, {m0.x, m0.y, zo}, n, c0, 0, 0);
                if (side == 0) idx.insert(idx.end(), {base, base + 2, base + 1, base, base + 3, base + 2});
                else idx.insert(idx.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
            }
            // hub disc: triangle fan at r = 0.07
            unsigned int center = (unsigned int)(v.size() / 11);
            pushVert(v, {0, 0, zo}, n, hub, 0, 0);
            unsigned int ringStart = (unsigned int)(v.size() / 11);
            for (int i = 0; i < S; i++) {
                Vec3 p = ringPt(0.07f, i / (float)S * 6.28318f);
                pushVert(v, {p.x, p.y, zo}, n, hub, 0, 0);
            }
            for (int i = 0; i < S; i++) {
                unsigned int r0 = ringStart + (unsigned)i, r1 = ringStart + (unsigned)((i + 1) % S);
                if (side == 0) idx.insert(idx.end(), {center, r1, r0});
                else idx.insert(idx.end(), {center, r0, r1});
            }
        }
        g_wheel.build(v, idx);
    }
    {   // blob quad for the shadow
        std::vector<float> v; std::vector<unsigned int> idx = {0, 1, 2, 0, 2, 3};
        pushVert(v, {-1, 0, -1}, {0, 1, 0}, {0, 0, 0}, 0, 0);
        pushVert(v, {1, 0, -1}, {0, 1, 0}, {0, 0, 0}, 1, 0);
        pushVert(v, {1, 0, 1}, {0, 1, 0}, {0, 0, 0}, 1, 1);
        pushVert(v, {-1, 0, 1}, {0, 1, 0}, {0, 0, 0}, 0, 1);
        g_blob.build(v, idx);
    }
    // clouds
    for (int i = 0; i < 42; i++) {
        float a = hash1(i * 3.3f) * 6.28318f, r = 500.0f + hash1(i * 7.9f) * 2200.0f;
        g_clouds.push_back({{std::sin(a) * r, 300.0f + hash1(i * 5.1f) * 380.0f, std::cos(a) * r}, 170.0f + hash1(i * 9.4f) * 300.0f});
    }
    {   // cloud quad (XZ billboards at fixed heights, camera-facing around Y only is fine at distance)
        std::vector<float> v; std::vector<unsigned int> idx = {0, 1, 2, 0, 2, 3};
        pushVert(v, {-1, 0, 0}, {0, 0, 1}, {1, 1, 1}, 0, 0);
        pushVert(v, {1, 0, 0}, {0, 0, 1}, {1, 1, 1}, 1, 0);
        pushVert(v, {1, 1, 0}, {0, 0, 1}, {1, 1, 1}, 1, 1);
        pushVert(v, {-1, 1, 0}, {0, 0, 1}, {1, 1, 1}, 0, 1);
        g_cloudQuad.build(v, idx);
    }
}

// Uniform locations are looked up ONCE after linking and cached — no string
// lookups on the per-frame path (the old code did ~14 per draw call).
struct LitLocs {
    GLint mvp, model, sunDir, sunCol, camPos, fogCol, fogDensity, baseCol, shine, texMix, blob, tex, shadowMap, lightVP, shadowOn;
};
struct SkyLocs { GLint mvp, sunDir; };
static LitLocs g_litLoc;
static SkyLocs g_skyLoc;
static GLint g_depthLocMVP = -1;
static void cacheUniformLocations() {
    g_litLoc.mvp = glGetUniformLocation(g_litProg, "uMVP");
    g_litLoc.model = glGetUniformLocation(g_litProg, "uModel");
    g_litLoc.sunDir = glGetUniformLocation(g_litProg, "uSunDir");
    g_litLoc.sunCol = glGetUniformLocation(g_litProg, "uSunCol");
    g_litLoc.camPos = glGetUniformLocation(g_litProg, "uCamPos");
    g_litLoc.fogCol = glGetUniformLocation(g_litProg, "uFogCol");
    g_litLoc.fogDensity = glGetUniformLocation(g_litProg, "uFogDensity");
    g_litLoc.baseCol = glGetUniformLocation(g_litProg, "uBaseCol");
    g_litLoc.shine = glGetUniformLocation(g_litProg, "uShine");
    g_litLoc.texMix = glGetUniformLocation(g_litProg, "uTexMix");
    g_litLoc.blob = glGetUniformLocation(g_litProg, "uBlob");
    g_litLoc.tex = glGetUniformLocation(g_litProg, "uTex");
    g_litLoc.shadowMap = glGetUniformLocation(g_litProg, "uShadowMap");
    g_litLoc.lightVP = glGetUniformLocation(g_litProg, "uLightVP");
    g_litLoc.shadowOn = glGetUniformLocation(g_litProg, "uShadowOn");
    g_skyLoc.mvp = glGetUniformLocation(g_skyProg, "uMVP");
    g_skyLoc.sunDir = glGetUniformLocation(g_skyProg, "uSunDir");
    g_depthLocMVP = glGetUniformLocation(g_depthProg, "uMVP");
}

static void setLitUniforms(const Mat4& vp, const Mat4& model, const Vec3& baseCol, float shine, float texMix, GLuint tex, float shadowOn = 0.0f) {
    glUseProgram(g_litProg);
    Mat4 mvp = vp * model;
    glUniformMatrix4fv(g_litLoc.mvp, 1, GL_FALSE, mvp.m);
    glUniformMatrix4fv(g_litLoc.model, 1, GL_FALSE, model.m);
    glUniform3f(g_litLoc.sunDir, g_sunDir.x, g_sunDir.y, g_sunDir.z);
    glUniform3f(g_litLoc.sunCol, 1.05f, 0.98f, 0.88f);
    glUniform3f(g_litLoc.camPos, g_camPos.x, g_camPos.y, g_camPos.z);
    glUniform3f(g_litLoc.fogCol, 0.80f, 0.85f, 0.92f);
    glUniform1f(g_litLoc.fogDensity, 0.00042f);
    glUniform3f(g_litLoc.baseCol, baseCol.x, baseCol.y, baseCol.z);
    glUniform1f(g_litLoc.shine, shine);
    glUniform1f(g_litLoc.texMix, texMix);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex ? tex : g_blobTex);
    glUniform1i(g_litLoc.tex, 0);
    // shadow map lives on unit 1; uLightVP/uShadowOn drive the PCF lookup
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, g_shadowTex);
    glUniform1i(g_litLoc.shadowMap, 1);
    glUniformMatrix4fv(g_litLoc.lightVP, 1, GL_FALSE, g_lightVP.m);
    glUniform1f(g_litLoc.shadowOn, shadowOn);
    glActiveTexture(GL_TEXTURE0);
}

static double g_lastMs = 0;
static void frame() {
    double now = emscripten_get_now();
    float dtMs = g_lastMs ? (float)(now - g_lastMs) : 16.0f;
    g_lastMs = now;
    // fixed timestep physics (120 Hz substeps), render decoupled
    static float acc = 0;
    if (g_running) {
        acc += std::min(dtMs, 100.0f) / 1000.0f;
        const float h = 1.0f / 120.0f;
        int n = 0;
        // Per-substep travel is capped at ~0.5 m: at speed, the base 120 Hz
        // step is subdivided (h_eff = min(h, 0.5/speed)) so a fast car can
        // never tunnel through a kicker face between contact checks.
        while (acc >= h && n < 60) {
            float hEff = std::min(h, 0.5f / std::max(g_car.vel.len(), 1.0f));
            stepPhysics(hEff);
            acc -= hEff;
            n++;
        }
        if (n == 60) acc = 0;
    }
    // menu attract mode: slow drift forward along the (curved) ribbon
    if (!g_running && g_car.dist == 0) {
        static float mt = 0; mt += dtMs / 1000.0f;
        float az = mt * 9.0f;
        float alat = std::sin(mt * 0.11f) * 2.0f;
        Vec3 ap = surfPoint(alat, az);
        g_car.pos = {ap.x, trackY(ap.x, ap.z) + 0.55f, ap.z};
        Vec3 aH = headingAt(az);
        g_car.vel = {aH.x * 9.0f, 0.0f, aH.z * 9.0f};
        int seg = (int)std::floor(g_car.pos.z / SEG);
        if (seg - 30 > g_trackStartSeg) buildTrackWindow(seg - 30);
        if (g_car.pos.z > 4000) { g_car.pos.z = 2.0f; buildTrackWindow(-6); }
    }

    int W = 0, H = 0;
    emscripten_get_canvas_element_size("#canvas", &W, &H);
    glViewport(0, 0, W, H);
    glClearColor(0.80f, 0.85f, 0.92f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    // camera: chase behind the car along the track heading, FOV widens with
    // speed (and kicks on boost). Lateral lag follows the R-component of the
    // velocity, so the camera swings gently wide in turns.
    float speed = g_car.vel.len();
    g_boostKick = std::max(0.0f, g_boostKick - dtMs / 1000.0f * 0.8f);
    g_fovKick = lerpf(g_fovKick, clampf(speed / 175.0f + g_boostKick * 0.45f, 0.0f, 1.15f), 0.06f);
    float fov = (64.0f + g_fovKick * 15.0f) * 3.14159f / 180.0f;
    Vec3 cH = headingAt(g_car.pos.z), cR = rightAt(g_car.pos.z);
    float latLag = clampf(g_car.vel.dot(cR) * 0.14f, -3.5f, 3.5f);
    Vec3 desired = g_car.pos - cH * 10.5f - cR * latLag + Vec3{0, 4.2f, 0};
    g_camPos = (g_camPos.len() == 0) ? desired : Vec3{lerpf(g_camPos.x, desired.x, 0.12f), lerpf(g_camPos.y, desired.y, 0.10f), lerpf(g_camPos.z, desired.z, 0.22f)};
    float camLat = (g_camPos.x - centerC(g_camPos.z)) * cR.x;
    if (std::fabs(camLat) <= RIBBON_EDGE + 0.7f) {
        float groundAtCam = trackY(g_camPos.x, g_camPos.z);
        if (g_camPos.y < groundAtCam + 1.1f) g_camPos.y = groundAtCam + 1.1f;
    }
    g_camTarget = g_car.pos + cH * 14.0f + Vec3{0, 1.2f, 0};
    Mat4 view = Mat4::lookAt(g_camPos, g_camTarget, {0, 1, 0});
    Mat4 proj = Mat4::perspective(fov, W / (float)H, 0.1f, 9000.0f);
    Mat4 vp = proj * view;

    // ---- wheel-sampled visual grounding (render only; physics untouched) --
    // Seat the RENDER transform on four wheel contact samples of trackY() so
    // the body follows crests and kicker faces instead of pivoting on its
    // center point (which buried the nose and floated the tail). The blend
    // weight fades with height above the surface: full physics transform by
    // ~2.5 m up, so airborne behavior is exactly the physics transform.
    static Vec3 g_rendPos{0, 0, 0};
    static float g_rendPitch = 0, g_rendRoll = 0;
    static bool g_rendInit = false;
    Vec3 tPos = g_car.pos; float tPitch = g_car.pitch, tRoll = g_car.roll;
    Vec3 gH = headingAt(g_car.pos.z), gR = rightAt(g_car.pos.z);
    float carLat = (g_car.pos.x - centerC(g_car.pos.z)) * gR.x;
    if (std::fabs(carLat) <= RIBBON_EDGE + 0.7f) {
        Vec3 ctrP = surfPoint(0.0f, g_car.pos.z);
        float surfC = trackY(ctrP.x, ctrP.z);
        float height = (g_car.pos.y - 0.55f) - surfC;   // bottom clearance at center
        float w = clampf(1.0f - std::max(height, 0.0f) / 2.5f, 0.0f, 1.0f);
        if (w > 0.0f) {
            // wheel world offsets in the track frame: pos +- R*0.95 +- H*1.35
            static const float GL[4] = {-0.95f, 0.95f, -0.95f, 0.95f};   // along R (0,1 = front pair)
            static const float GF[4] = {1.35f, 1.35f, -1.35f, -1.35f};   // along H
            float gh[4];
            for (int i = 0; i < 4; i++) {
                Vec3 wp = g_car.pos + gR * GL[i] + gH * GF[i];
                gh[i] = trackY(wp.x, wp.z);
            }
            float avg = (gh[0] + gh[1] + gh[2] + gh[3]) * 0.25f;
            float frontAvg = (gh[0] + gh[1]) * 0.5f, backAvg = (gh[2] + gh[3]) * 0.5f;
            float leftAvg = (gh[0] + gh[2]) * 0.5f, rightAvg = (gh[1] + gh[3]) * 0.5f;
            float sPitch = std::atan2(backAvg - frontAvg, 2.7f);       // same convention as the physics settle pitch
            float sRoll = std::atan2(rightAvg - leftAvg, 1.9f)         // surface tilt across the track
                        + (g_car.grounded ? g_car.roll : 0.0f);       // keep the steering lean while grounded
            tPos = {g_car.pos.x, lerpf(g_car.pos.y, avg + 0.55f, w), g_car.pos.z};
            tPitch = lerpf(g_car.pitch, sPitch, w);
            tRoll = lerpf(g_car.roll, sRoll, w);
        }
    }
    if (!g_rendInit || (g_rendPos - tPos).len() > 5.0f) { // first frame / new-run teleport: snap
        g_rendPos = tPos; g_rendPitch = tPitch; g_rendRoll = tRoll; g_rendInit = true;
    } else { // smooth half-way each frame: stable, no oscillation
        g_rendPos = {lerpf(g_rendPos.x, tPos.x, 0.5f), lerpf(g_rendPos.y, tPos.y, 0.5f), lerpf(g_rendPos.z, tPos.z, 0.5f)};
        g_rendPitch = lerpf(g_rendPitch, tPitch, 0.5f);
        g_rendRoll = lerpf(g_rendRoll, tRoll, 0.5f);
    }
    float carYaw = std::atan2(gH.x, gH.z); // the model now turns with the track
    Mat4 carRend = Mat4::translate(g_rendPos) * Mat4::rotY(carYaw) * Mat4::rotX(-g_rendPitch) * Mat4::rotZ(g_rendRoll);

    // ---- directional shadow map pass (before the main pass) ----------------
    // Ortho frustum +-85 m around the car; casters: track + car. Receivers
    // sample it in the lit shader (uShadowOn per draw). Menu attract included.
    {
        Vec3 lightPos = g_car.pos + g_sunDir * 320.0f;
        Mat4 lightView = Mat4::lookAt(lightPos, g_car.pos, {0, 1, 0});
        Mat4 lightProj = makeOrtho(-85.0f, 85.0f, -85.0f, 85.0f, 1.0f, 700.0f);
        g_lightVP = lightProj * lightView;
        glBindFramebuffer(GL_FRAMEBUFFER, g_shadowFBO);
        glViewport(0, 0, SHADOW_RES, SHADOW_RES);
        glClear(GL_DEPTH_BUFFER_BIT);
        glUseProgram(g_depthProg);
        glEnable(GL_DEPTH_TEST);
        auto drawCaster = [&](const Mesh& mesh, const Mat4& model) {
            Mat4 mvp = g_lightVP * model;
            glUniformMatrix4fv(g_depthLocMVP, 1, GL_FALSE, mvp.m);
            mesh.draw();
        };
        drawCaster(g_track, Mat4::identity());
        Mat4 carRotS = carRend; // shadow caster uses the same grounded transform as the visible car
        drawCaster(g_carBody, carRotS);
        static const float SWX[4] = {-0.95f, 0.95f, -0.95f, 0.95f};
        static const float SWZ[4] = {1.35f, 1.35f, -1.35f, -1.35f};
        for (int i = 0; i < 4; i++) {
            Mat4 wm = carRotS * Mat4::translate({SWX[i], -0.18f, SWZ[i]}) * Mat4::rotX(g_car.wheelSpin) * Mat4::rotY(1.5708f);
            drawCaster(g_wheel, wm);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, W, H);
    }

    // sky (follows camera, depth-equal trick via xyww + depth func)
    glDisable(GL_DEPTH_TEST);
    glUseProgram(g_skyProg);
    {
        Mat4 mvp = proj * Mat4::lookAt({0, 0, 0}, g_camTarget - g_camPos, {0, 1, 0}) * Mat4::translate(g_camPos);
        glUniformMatrix4fv(g_skyLoc.mvp, 1, GL_FALSE, mvp.m);
        glUniform3f(g_skyLoc.sunDir, g_sunDir.x, g_sunDir.y, g_sunDir.z);
        glBindVertexArray(g_sky.vao);
        glDrawElements(GL_TRIANGLES, g_sky.indexCount, GL_UNSIGNED_INT, nullptr);
        glBindVertexArray(0);
    }
    glEnable(GL_DEPTH_TEST);
    glClear(GL_DEPTH_BUFFER_BIT);

    Mat4 I = Mat4::identity();
    // mountains ride with the car in z so the horizon never ends
    Mat4 mtnM = Mat4::translate({g_car.pos.x * 0.92f, 0, g_car.pos.z * 0.92f});
    setLitUniforms(vp, mtnM, {0.52f, 0.58f, 0.68f}, 0.0f, 0.0f, 0);
    g_mtnFar.draw();
    Mat4 mtnM2 = Mat4::translate({g_car.pos.x * 0.80f, -18.0f, g_car.pos.z * 0.80f});
    setLitUniforms(vp, mtnM2, {0.42f, 0.50f, 0.62f}, 0.0f, 0.0f, 0);
    g_mtnNear.draw();
    Mat4 mtnM3 = Mat4::translate({g_car.pos.x * 0.62f, -30.0f, g_car.pos.z * 0.62f});
    setLitUniforms(vp, mtnM3, {0.38f, 0.46f, 0.58f}, 0.0f, 0.0f, 0);
    g_mtnFoot.draw();

    // cloud sea far below: the ribbon floats in the sky, never over a void
    {
        static Mesh sea; static bool seaBuilt = false;
        if (!seaBuilt) {
            std::vector<float> v; std::vector<unsigned int> idx = {0, 1, 2, 0, 2, 3};
            pushVert(v, {-1, 0, -1}, {0, 1, 0}, {0.92f, 0.95f, 1.0f}, 0, 0);
            pushVert(v, {1, 0, -1}, {0, 1, 0}, {0.92f, 0.95f, 1.0f}, 0, 0);
            pushVert(v, {1, 0, 1}, {0, 1, 0}, {0.92f, 0.95f, 1.0f}, 0, 0);
            pushVert(v, {-1, 0, 1}, {0, 1, 0}, {0.92f, 0.95f, 1.0f}, 0, 0);
            sea.build(v, idx); seaBuilt = true;
        }
        Mat4 sm2 = Mat4::translate({g_car.pos.x, g_car.pos.y - 95.0f, g_car.pos.z}) * Mat4::scale(4200.0f, 1.0f, 4200.0f);
        setLitUniforms(vp, sm2, {0.60f, 0.66f, 0.76f}, 0.0f, 0.0f, 0);
        sea.draw();
    }
    // ribbon (shadow receiver) — white base so the Hot Wheels orange texture
    // reads true (the old slate tint was for the grey asphalt paint).
    setLitUniforms(vp, I, {1.0f, 1.0f, 1.0f}, 9.0f, 0.9f, g_trackTex, 1.0f);
    g_track.draw();

    // boost pads: one merged mesh, bright mint pulse so the pad reads as a
    // machine, not track paint
    if (g_boostMesh.indexCount > 0) {
        float pulse = 0.5f + 0.5f * std::sin((float)now * 0.006f);
        Vec3 bc{lerpf(0.55f, 0.90f, pulse), 1.0f, lerpf(0.85f, 1.0f, pulse)};
        setLitUniforms(vp, I, bc, 30.0f, 0.0f, 0, 1.0f);
        g_boostMesh.draw();
    }

    // car (caster + receiver; the real shadow map replaces the old blob shadow)
    Mat4 carRot = carRend;
    setLitUniforms(vp, carRot, {1, 1, 1}, 60.0f, 0.0f, 0, 1.0f);
    g_carBody.draw();
    // wheels
    static const float WX[4] = {-0.95f, 0.95f, -0.95f, 0.95f};
    static const float WZ[4] = {1.35f, 1.35f, -1.35f, -1.35f};
    for (int i = 0; i < 4; i++) {
        Mat4 wm = carRot * Mat4::translate({WX[i], -0.18f, WZ[i]}) * Mat4::rotX(g_car.wheelSpin) * Mat4::rotY(1.5708f);
        setLitUniforms(vp, wm, {1, 1, 1}, 10.0f, 0.0f, 0, 1.0f);
        g_wheel.draw();
    }
    // clouds: soft white billboards, fog melts them into the sky
    glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    for (const Cloud& cl : g_clouds) {
        Vec3 p = cl.pos; p.z += g_car.pos.z * 0.94f; p.x += g_car.pos.x * 0.94f;
        if (p.z < g_car.pos.z - 300) continue;
        Vec3 toCam = (g_camPos - p).norm();
        float yaw = std::atan2(toCam.x, toCam.z);
        Mat4 cm = Mat4::translate(p) * Mat4::rotY(yaw) * Mat4::scale(cl.scale, cl.scale * 0.24f, 1.0f);
        setLitUniforms(vp, cm, {1.05f, 1.06f, 1.08f}, 0.0f, 0.0f, g_blobTex);
        glUniform1f(g_litLoc.blob, 2.0f);
        g_cloudQuad.draw();
        glUniform1f(g_litLoc.blob, 0.0f);
    }
    glDepthMask(GL_TRUE); glDisable(GL_BLEND);
}

// ============================================================================
// Exports for the page
// ============================================================================
extern "C" {
EMSCRIPTEN_KEEPALIVE void re_start(int mode) {
    g_mode = mode; g_running = true;
    resetRun();
    js_started(mode);
}
EMSCRIPTEN_KEEPALIVE void re_set_input(float steer, float pitch, int stab) {
    // STEERING SIGN (George's phone verdict, Dec 23 2026: "I turn left when I
    // try to turn right — it's inverted"). The camera looks along +Z with Y up
    // in a right-handed world, so screen-right is world -X. The page sends
    // steer=+1 for RIGHT (drag right / ArrowRight); negating here, at the one
    // input boundary, makes +steer = screen-right for ground drive, air
    // steering, air roll and the ground lean all at once. Locked in by
    // tests/steer-test.js, which fails on the un-flipped build.
    g_steer = clampf(-steer, -1, 1); g_pitchIn = clampf(pitch, -1, 1); g_stabilize = stab != 0;
}
EMSCRIPTEN_KEEPALIVE void re_end_run() {
    // The only way a run ends now (walls catch everything): the page's
    // END RUN button. Goes through the exact existing run-over path.
    if (!g_running) return;
    g_running = false;
    js_runover(g_car.dist, g_mode);
}
EMSCRIPTEN_KEEPALIVE void re_reset_car() {
    // RESET CAR (page button / R key): George reported getting stuck, so a
    // run can always unstick itself — drop the car back over the centerline
    // at the same z, keeping half its speed (22 m/s minimum), attitude level.
    if (!g_running) return;
    Car& c = g_car;
    float cx = centerC(c.pos.z);
    Vec3 H = headingAt(c.pos.z);
    float sp = std::max(c.vel.len() * 0.5f, 22.0f);
    c.pos = {cx, trackY(cx, c.pos.z) + 2.0f, c.pos.z};
    c.vel = {H.x * sp, 0.0f, H.z * sp};
    c.pitch = c.roll = c.pitchAccum = c.rollAccum = 0.0f;
    c.grounded = false; c.airTime = 0;
    callout("RESET");
}
EMSCRIPTEN_KEEPALIVE void re_debug_set_vel(float x, float y, float z) {
    g_car.vel = {x, y, z}; // test-only: tests fling the car out to prove the catch; the page never calls this
}
EMSCRIPTEN_KEEPALIVE float re_get_dist() { return g_car.dist; }
EMSCRIPTEN_KEEPALIVE float re_get_clip_max() { return g_clipMax; }
EMSCRIPTEN_KEEPALIVE float re_get_x() { return g_car.pos.x; }
EMSCRIPTEN_KEEPALIVE float re_get_y() { return g_car.pos.y; }
EMSCRIPTEN_KEEPALIVE float re_get_lat() { // lateral offset from the centerline
    Vec3 R = rightAt(g_car.pos.z);
    return (g_car.pos.x - centerC(g_car.pos.z)) * R.x;
}
EMSCRIPTEN_KEEPALIVE float re_get_heading() { // track heading angle at the car
    Vec3 H = headingAt(g_car.pos.z);
    return std::atan2(H.x, H.z);
}
EMSCRIPTEN_KEEPALIVE int re_get_boosts() { return g_boosts; }
EMSCRIPTEN_KEEPALIVE float re_get_max_x_low() { return g_maxXLow; }
EMSCRIPTEN_KEEPALIVE float re_get_outside_depth() { return g_outsideDepth; }
EMSCRIPTEN_KEEPALIVE float re_get_speed() { return g_car.vel.len(); }
EMSCRIPTEN_KEEPALIVE int re_get_running() { return g_running ? 1 : 0; }
}

int main() {
    EmscriptenWebGLContextAttributes attr;
    emscripten_webgl_init_context_attributes(&attr);
    attr.majorVersion = 2; attr.minorVersion = 0;
    attr.antialias = true;
    attr.preserveDrawingBuffer = true; // lets verification read real frames; cost is negligible at this scene size
    EMSCRIPTEN_WEBGL_CONTEXT_HANDLE ctx = emscripten_webgl_create_context("#canvas", &attr);
    emscripten_webgl_make_context_current(ctx);

    g_litProg = makeProgram(LIT_VS, LIT_FS);
    g_skyProg = makeProgram(SKY_VS, SKY_FS);
    g_depthProg = makeProgram(DEPTH_VS, DEPTH_FS);
    // shadow map: one 2048x2048 depth texture + FBO, no color attachment
    glGenTextures(1, &g_shadowTex);
    glBindTexture(GL_TEXTURE_2D, g_shadowTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, SHADOW_RES, SHADOW_RES, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glGenFramebuffers(1, &g_shadowFBO);
    glBindFramebuffer(GL_FRAMEBUFFER, g_shadowFBO);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, g_shadowTex, 0);
    { GLenum none = GL_NONE; glDrawBuffers(1, &none); glReadBuffer(GL_NONE); }
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        std::fprintf(stderr, "shadow FBO incomplete\n");
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    cacheUniformLocations();
    g_trackTex = makeTrackTexture();
    // Anisotropic filtering for the track texture: the ribbon is seen at
    // grazing angles everywhere, so this is where the sharpness lives.
    // WebGL2 exposes it as EXT_texture_filter_anisotropic (tokens 0x84FE/0x84FF).
    if (emscripten_webgl_enable_extension(ctx, "EXT_texture_filter_anisotropic")) {
        GLfloat maxAniso = 0;
        glGetFloatv(0x84FF /*GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT*/, &maxAniso);
        if (maxAniso > 1.0f) {
            glBindTexture(GL_TEXTURE_2D, g_trackTex);
            glTexParameterf(GL_TEXTURE_2D, 0x84FE /*GL_TEXTURE_MAX_ANISOTROPY_EXT*/, std::min(8.0f, maxAniso));
        }
    }
    g_blobTex = makeBlobTexture();
    g_sky = makeSky();
    g_mtnFar = makeMountainRing(3400.0f, 900.0f, 7.3f, {0.45f, 0.52f, 0.64f}, {0.62f, 0.68f, 0.78f});
    g_mtnNear = makeMountainRing(2100.0f, 560.0f, 3.9f, {0.36f, 0.44f, 0.56f}, {0.55f, 0.62f, 0.72f});
    g_mtnFoot = makeMountainRing(1300.0f, 230.0f, 5.7f, {0.30f, 0.40f, 0.50f}, {0.47f, 0.55f, 0.65f});
    buildCarMeshes();
    g_mode = 0;
    resetRun();
    g_running = false; // attract mode until the player picks a ramp
    emscripten_set_main_loop(frame, 0, 1);
    return 0;
}
