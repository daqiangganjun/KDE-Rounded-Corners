import ctypes as c
import json
import re
import sys
from pathlib import Path
from random import Random
from statistics import median, quantiles

if len(sys.argv) != 3 or not __debug__:
    sys.exit("Usage: python3 bench.py <effect/src/shaders> <kwin/src/opengl>")
effect, kwin = map(Path, sys.argv[1:])


def resolve(name):
    source = (
        kwin if name in ("saturation.glsl", "colormanagement.glsl") else effect
    ) / name
    return re.sub(
        r'^#include "([a-zA-Z0-9_]+[.]glsl)"$',
        lambda m: resolve(m[1]).rstrip("\n"),
        source.read_text(),
        flags=re.M,
    )


P = c.c_void_p
I = c.c_int
U = c.c_uint
egl = c.CDLL("libEGL.so.1")
gl = c.CDLL("libGL.so.1")


def setup(lib, name, ret, *args):
    fn = getattr(lib, name)
    fn.restype = ret
    fn.argtypes = args
    return fn


d = setup(egl, "eglGetPlatformDisplay", P, U, P, P)(0x31DD, None, None)
assert d and setup(egl, "eglInitialize", U, P, P, P)(d, None, None)
assert setup(egl, "eglBindAPI", U, U)(0x30A2)
ctx = setup(egl, "eglCreateContext", P, P, P, P, P)(d, None, None, None)
assert ctx and setup(egl, "eglMakeCurrent", U, P, P, P, P)(d, None, None, ctx)
renderer = setup(gl, "glGetString", c.c_char_p, U)(0x1F01).decode()
assert "llvmpipe" not in renderer

print(renderer, gl.glGetString(0x1F02).decode(), flush=True)


def shader(kind, src):
    h = gl.glCreateShader(kind)
    p = c.c_char_p(src.encode())
    gl.glShaderSource(h, 1, c.byref(p), None)
    gl.glCompileShader(h)
    ok = I()
    gl.glGetShaderiv(h, 0x8B81, c.byref(ok))
    if not ok.value:
        b = c.create_string_buffer(4096)
        gl.glGetShaderInfoLog(h, 4096, None, b)
        raise RuntimeError(b.value)
    return h


vert = resolve("shapecorners_edges.vert")
frag = resolve("shapecorners_qt6_core.frag")
basev = """#version 140
in vec4 position;
in vec4 texcoord;
out vec2 texcoord0;
uniform mat4 modelViewProjectionMatrix;
void main(){texcoord0=texcoord.st;gl_Position=modelViewProjectionMatrix*position;}
"""


def program(v, f):
    h = gl.glCreateProgram()
    gl.glAttachShader(h, shader(0x8B31, v))
    gl.glAttachShader(h, shader(0x8B30, f))
    gl.glBindAttribLocation(h, 0, b"position")
    gl.glBindAttribLocation(h, 1, b"texcoord")
    gl.glLinkProgram(h)
    ok = I()
    gl.glGetProgramiv(h, 0x8B82, c.byref(ok))
    if not ok.value:
        b = c.create_string_buffer(4096)
        gl.glGetProgramInfoLog(h, 4096, None, b)
        raise RuntimeError(b.value)
    return h


base = program(basev, frag)
candidate = program(
    vert, frag.replace("#version 140", "#version 140\n#define SAMPLE_WINDOW_EDGES 1")
)


def ident():
    return (c.c_float * 16)(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)


def create(fn):
    h = U()
    fn(1, c.byref(h))
    return h.value


vao = create(gl.glGenVertexArrays)
gl.glBindVertexArray(vao)
buf = create(gl.glGenBuffers)
gl.glBindBuffer(0x8892, buf)
pts = [
    (-1, -1, 0, 1),
    (1, -1, 1, 1),
    (1, 1, 1, 0),
    (-1, -1, 0, 1),
    (1, 1, 1, 0),
    (-1, 1, 0, 0),
]
verts = (c.c_float * 24)(*[x for p in pts for x in p])
gl.glBufferData(0x8892, c.sizeof(verts), verts, 0x88E4)
for i in [0, 1]:
    gl.glEnableVertexAttribArray(i)
    gl.glVertexAttribPointer(i, 2, 0x1406, 0, 16, P(8 * i))
# 每边保留 40 像素的阴影绘制区域。
w, h = 1280, 880
pad = 40


def tx():
    t = create(gl.glGenTextures)
    gl.glBindTexture(3553, t)
    gl.glTexStorage2D(3553, 1, 0x8058, w, h)
    for k in (0x2800, 0x2801):
        gl.glTexParameteri(3553, k, 0x2601)
    for k in (0x2802, 0x2803):
        gl.glTexParameteri(3553, k, 0x812F)
    return t


output = tx()
gl.glBindFramebuffer(0x8D40, create(gl.glGenFramebuffers))
gl.glFramebufferTexture2D(0x8D40, 0x8CE0, 3553, output, 0)
assert gl.glCheckFramebufferStatus(0x8D40) == 0x8CD5
gl.glViewport(0, 0, w, h)
for prog in [base, candidate]:
    gl.glUseProgram(prog)

    def uni(k, *args):
        loc = gl.glGetUniformLocation(prog, k.encode())
        assert loc >= 0, k
        if len(args) == 16:
            gl.glUniformMatrix4fv(loc, 1, 0, ident())
        elif len(args) == 1 and type(args[0]) == int:
            gl.glUniform1i(loc, args[0])
        else:
            getattr(gl, "glUniform%df" % len(args))(loc, *map(c.c_float, args))

    uni("modelViewProjectionMatrix", *ident())
    uni("colorimetryTransform", *ident())
    uni("windowSize", w - 2 * pad, h - 2 * pad)
    uni("windowExpandedSize", w, h)
    uni("windowTopLeft", pad, pad)
    uni("saturation", 1.0)
    uni("modulation", 1, 1, 1, 1)
    uni("sourceTransferFunctionParams", 0, 100)
    uni("destinationTransferFunctionParams", 0, 100)
    uni("maxDestinationLuminance", 100.0)
    uni("maxTonemappingLuminance", 100.0)
    uni("displayScale", 1.0)
    uni("radius", 10.0)
    uni("shadowSize", 40.0)
    uni("shadowColor", 0, 0, 0, 0.5)
    uni("usesNativeShadows", 0)
    uni("sampler", 0)
assert gl.glGetError() == 0
mid = [(w // 2, pad), (w // 2, h - 1 - pad), (pad, h // 2), (w - 1 - pad, h // 2)]


def make(alphas):
    t = tx()
    b = bytearray(b"\0\0\0\x11" * (w * h))
    row = bytes([66, 100, 150, 255]) * (w - 2 * pad)
    for j in range(pad, h - pad):
        b[(j * w + pad) * 4 : ((j + 1) * w - pad) * 4] = row
    for (x, y), a in zip(mid, alphas):
        b[(y * w + x) * 4 : (y * w + x) * 4 + 4] = bytes([0, 0, 0, a])
    gl.glTexSubImage2D(3553, 0, 0, 0, w, h, 0x1908, 0x1401, bytes(b))
    return t


def use(t, mode):
    gl.glBindTexture(3553, t)
    gl.glUseProgram(base if mode == "base" else candidate)
    if mode != "base":
        gl.glUniform1i(
            gl.glGetUniformLocation(candidate, b"skipTransparentEdges"),
            int(mode == "on"),
        )


def read(t, mode):
    use(t, mode)
    gl.glDrawArrays(4, 0, 6)
    pixel = (c.c_ubyte * 4)()
    gl.glReadPixels(w // 2, pad - 2, 1, 1, 0x1908, 0x1401, pixel)
    return pixel[3]


for a in [0, 1, 4, 5, 6, 255]:
    out = []
    for j in range(4):
        vals = [0] * 4
        vals[j] = a
        t = make(vals)
        x, y, z = [read(t, m) for m in ("base", "off", "on")]
        assert x == y and x != 17 and z == (17 if a < 5 else x), (a, j, x, y, z)
        out.append(z)
    print("Input", a, "base/off", x, y, "enabled by side", out, flush=True)
assert gl.glGetError() == 0
textures = {
    "first": make([255] * 4),
    "fourth": make([0, 0, 0, 255]),
    "skip": make([4] * 4),
}
# 四点分布固定，每轮打乱绘制顺序。每个计时区间包含八次绘制。
q = create(gl.glGenQueries)


def draw(t, m):
    use(t, m)
    gl.glBeginQuery(0x88BF, q)
    for i in range(8):
        gl.glDrawArrays(4, 0, 6)
    gl.glEndQuery(0x88BF)
    result = c.c_uint64()
    gl.glGetQueryObjectui64v(q, 0x8866, c.byref(result))
    # 将整批纳秒数换算为单次绘制的微秒数。
    return result.value / 8000


order = [(t, m) for t in textures for m in ("base", "off", "on")]
results = {k: [] for k in order}
rng = Random(7391)
for i in range(131):
    rng.shuffle(order)
    for k in order:
        us = draw(textures[k[0]], k[1])
        if i >= 10:
            results[k].append(us)
assert gl.glGetError() == 0
Path("new-samples.json").write_text(
    json.dumps({a + "-" + b: v for (a, b), v in results.items()})
)
for t in textures:
    for m in ("base", "off", "on"):
        xs = results[t, m]
        delta = [y - x for y, x in zip(xs, results[t, "off"])]
        print(
            t,
            m,
            "median/p95 us",
            round(median(xs), 2),
            round(quantiles(xs, n=100, method="inclusive")[94], 2),
            "paired median vs off",
            round(median(delta), 2),
        )
