// math.h — small math library for the Ramped engine (ours, no external deps)
#pragma once
#include <cmath>
#include <algorithm>

struct Vec3 {
    float x = 0, y = 0, z = 0;
    Vec3() = default;
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    float dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    Vec3 cross(const Vec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    float len() const { return std::sqrt(dot(*this)); }
    Vec3 norm() const { float l = len(); return l > 1e-8f ? (*this) * (1.0f / l) : Vec3{0, 0, 0}; }
};

struct Mat4 {
    float m[16] = {}; // column-major, OpenGL style
    static Mat4 identity() { Mat4 r; r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f; return r; }
    static Mat4 perspective(float fovYRad, float aspect, float nearZ, float farZ) {
        Mat4 r; float f = 1.0f / std::tan(fovYRad * 0.5f);
        r.m[0] = f / aspect; r.m[5] = f;
        r.m[10] = (farZ + nearZ) / (nearZ - farZ); r.m[11] = -1.0f;
        r.m[14] = (2.0f * farZ * nearZ) / (nearZ - farZ);
        return r;
    }
    static Mat4 lookAt(const Vec3& eye, const Vec3& at, const Vec3& up) {
        Vec3 f = (at - eye).norm();
        Vec3 s = f.cross(up).norm();
        Vec3 u = s.cross(f);
        Mat4 r = identity();
        r.m[0] = s.x;  r.m[4] = s.y;  r.m[8] = s.z;
        r.m[1] = u.x;  r.m[5] = u.y;  r.m[9] = u.z;
        r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z;
        r.m[12] = -s.dot(eye); r.m[13] = -u.dot(eye); r.m[14] = f.dot(eye);
        return r;
    }
    static Mat4 translate(const Vec3& p) {
        Mat4 r = identity(); r.m[12] = p.x; r.m[13] = p.y; r.m[14] = p.z; return r;
    }
    static Mat4 scale(float sx, float sy, float sz) {
        Mat4 r = identity(); r.m[0] = sx; r.m[5] = sy; r.m[10] = sz; return r;
    }
    static Mat4 rotX(float a) {
        Mat4 r = identity(); float c = std::cos(a), s = std::sin(a);
        r.m[5] = c; r.m[6] = s; r.m[9] = -s; r.m[10] = c; return r;
    }
    static Mat4 rotY(float a) {
        Mat4 r = identity(); float c = std::cos(a), s = std::sin(a);
        r.m[0] = c; r.m[2] = -s; r.m[8] = s; r.m[10] = c; return r;
    }
    static Mat4 rotZ(float a) {
        Mat4 r = identity(); float c = std::cos(a), s = std::sin(a);
        r.m[0] = c; r.m[1] = s; r.m[4] = -s; r.m[5] = c; return r;
    }
    Mat4 operator*(const Mat4& o) const {
        Mat4 r;
        for (int c = 0; c < 4; c++)
            for (int w = 0; w < 4; w++) {
                float s = 0;
                for (int k = 0; k < 4; k++) s += m[k * 4 + w] * o.m[c * 4 + k];
                r.m[c * 4 + w] = s;
            }
        return r;
    }
    Vec3 xformPoint(const Vec3& p) const {
        return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
                m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
                m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
    }
    Vec3 xformDir(const Vec3& p) const {
        return {m[0] * p.x + m[4] * p.y + m[8] * p.z,
                m[1] * p.x + m[5] * p.y + m[9] * p.z,
                m[2] * p.x + m[6] * p.y + m[10] * p.z};
    }
};

// Deterministic hash noise (same spirit as the original's seeded tools)
inline float hash1(float n) { float s = std::sin(n * 127.1f) * 43758.5453f; return s - std::floor(s); }
inline float clampf(float v, float a, float b) { return std::max(a, std::min(b, v)); }
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline float smoothstepf(float a, float b, float x) {
    float t = clampf((x - a) / (b - a), 0.0f, 1.0f); return t * t * (3.0f - 2.0f * t);
}
