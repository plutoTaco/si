"""
Regenerate the SVG figures used in the chapters (pure Python + NumPy, no plotting library).

    python make_figures.py

Writes:
  16-neural-networks/images/activation-zoo.svg      16 activations and their derivatives
  16-neural-networks/images/smooth-relus.svg        ReLU vs GELU, SiLU, Mish, Softplus near zero
  16-neural-networks/images/signal-propagation.svg  activation scale through 50 layers (from script 20)
  00-math/images/eigenvectors.svg                   what a matrix does to eigenvectors vs other vectors
  00-math/images/svd-geometry.svg                   rotate, stretch, rotate
  00-math/images/power-iteration.svg                power iteration converging
  00-math/images/eigen-dynamics.svg                 spectral radius and learning-rate stability
  00-math/images/pca.svg                            principal axes of correlated data
"""
import contextlib
import html
import importlib.util
import io
import math
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("acts", pathlib.Path(__file__).parent / "20_activation_functions.py")
acts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acts)

TEXT, MUTED, GRID, AXIS = "#111827", "#4b5563", "#e5e7eb", "#9ca3af"
BLUE, ORANGE, GREEN, PURPLE, RED, GRAY, TEAL = "#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626", "#6b7280", "#0d9488"
FONT = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"


class SVG:
    def __init__(self, w, h):
        self.w, self.h, self.parts, self.defs, self.markers, self.nclip = w, h, [], [], set(), 0
        self.add(f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>')

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=13, anchor="start", weight="normal", color=TEXT, italic=False):
        style = ' font-style="italic"' if italic else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{color}" '
                 f'text-anchor="{anchor}" font-weight="{weight}"{style}>{html.escape(s)}</text>')

    def marker(self, color):
        mid = "arrow-" + color.lstrip("#")
        if mid not in self.markers:
            self.markers.add(mid)
            self.defs.append(f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                             f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>')
        return mid

    def line(self, x1, y1, x2, y2, color, width=1.0, dash=None, arrow=False, opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#{self.marker(color)})"' if arrow else ""
        self.add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" '
                 f'stroke-width="{width}" stroke-opacity="{opacity}"{d}{m}/>')

    def clip(self, x, y, w, h):
        self.nclip += 1
        cid = f"clip{self.nclip}"
        self.defs.append(f'<clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}"/></clipPath>')
        return cid

    def save(self, path):
        path = ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        body = "\n".join(self.parts)
        defs = "<defs>" + "".join(self.defs) + "</defs>"
        path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                        f'viewBox="0 0 {self.w} {self.h}">\n{defs}\n{body}\n</svg>\n', encoding="utf-8")
        print("wrote", path.relative_to(ROOT))


class Axes:
    def __init__(self, svg, x, y, w, h, xlim, ylim, logy=False, equal=False):
        self.s, self.x, self.y, self.w, self.h = svg, x, y, w, h
        self.xlim, self.logy = xlim, logy
        self.ylim = (math.log10(ylim[0]), math.log10(ylim[1])) if logy else ylim
        self.cid = svg.clip(x, y, w, h)

    def X(self, v):
        return self.x + (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def Y(self, v):
        if self.logy:
            v = math.log10(max(v, 1e-300))
        return self.y + self.h - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def frame(self, xticks=(), yticks=(), xlabel=None, ylabel=None, zero=True, fmt=None, title=None):
        s = self.s
        s.add(f'<rect x="{self.x}" y="{self.y}" width="{self.w}" height="{self.h}" fill="#ffffff" stroke="{AXIS}" stroke-width="1"/>')
        for t in xticks:
            s.line(self.X(t), self.y, self.X(t), self.y + self.h, GRID)
            s.text(self.X(t), self.y + self.h + 14, self._fmt(t), 10.5, "middle", color=MUTED)
        for t in yticks:
            s.line(self.x, self.Y(t), self.x + self.w, self.Y(t), GRID)
            s.text(self.x - 5, self.Y(t) + 3.5, (fmt or self._fmt)(t), 10.5, "end", color=MUTED)
        if zero and not self.logy:
            if self.ylim[0] < 0 < self.ylim[1]:
                s.line(self.x, self.Y(0), self.x + self.w, self.Y(0), AXIS, 1.2)
            if self.xlim[0] < 0 < self.xlim[1]:
                s.line(self.X(0), self.y, self.X(0), self.y + self.h, AXIS, 1.2)
        if xlabel:
            s.text(self.x + self.w / 2, self.y + self.h + 30, xlabel, 12, "middle", color=MUTED)
        if ylabel:
            cx, cy = self.x - 38, self.y + self.h / 2
            s.add(f'<text x="{cx}" y="{cy}" font-family="{FONT}" font-size="12" fill="{MUTED}" text-anchor="middle" '
                  f'transform="rotate(-90 {cx} {cy})">{html.escape(ylabel)}</text>')
        if title:
            s.text(self.x + self.w / 2, self.y - 9, title, 13.5, "middle", "600")

    @staticmethod
    def _fmt(t):
        if isinstance(t, float) and (abs(t) >= 1000 or (0 < abs(t) < 0.01)):
            return f"1e{int(round(math.log10(abs(t))))}"
        return f"{t:g}"

    def plot(self, xs, ys, color, width=2.0, dash=None, opacity=1.0):
        pts = " ".join(f"{self.X(a):.1f},{self.Y(b):.1f}" for a, b in zip(xs, ys) if np.isfinite(b))
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.s.add(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" '
                   f'stroke-opacity="{opacity}" stroke-linejoin="round" clip-path="url(#{self.cid})"{d}/>')

    def arrow(self, x0, y0, x1, y1, color, width=2.0, opacity=1.0, dash=None):
        self.s.line(self.X(x0), self.Y(y0), self.X(x1), self.Y(y1), color, width, dash, True, opacity)

    def dot(self, x, y, color, r=3.0, opacity=1.0):
        self.s.add(f'<circle cx="{self.X(x):.2f}" cy="{self.Y(y):.2f}" r="{r}" fill="{color}" fill-opacity="{opacity}"/>')

    def label(self, x, y, s, color=TEXT, size=12, anchor="start", dx=0, dy=0, weight="normal"):
        self.s.text(self.X(x) + dx, self.Y(y) + dy, s, size, anchor, weight, color)


def legend(svg, x, y, items, dash_for=None):
    for i, (name, color, dash) in enumerate(items):
        yy = y + i * 18
        svg.line(x, yy, x + 26, yy, color, 2.4, dash)
        svg.text(x + 32, yy + 4, name, 12)


# --------------------------------------------------------------------------
# Neural-network figures
# --------------------------------------------------------------------------
def fig_activation_zoo():
    Z = acts.ZOO
    leaky = (lambda x: np.where(x > 0, x, 0.1 * x), lambda x: np.where(x > 0, 1.0, 0.1))
    panels = [
        ("Sigmoid", Z["sigmoid"]), ("Tanh", Z["tanh"]), ("Hard-sigmoid", Z["hard_sigmoid"]), ("Softplus", Z["softplus"]),
        ("ReLU", Z["relu"]), ("Leaky ReLU (α = 0.1)", leaky), ("ELU", Z["elu"]), ("SELU", Z["selu"]),
        ("GELU", Z["gelu"]), ("SiLU / Swish", Z["silu (swish)"]), ("Mish", Z["mish"]), ("Hard-swish", Z["hard_swish"]),
        ("Squared ReLU", Z["squared_relu"]), ("xIELU (α = 0.8)", Z["xielu"]), ("Snake (a = 1)", Z["snake (a=1)"]),
        ("Sine (SIREN)", Z["sine"]),
    ]
    cols, pw, ph, gx, gy, left, top = 4, 205, 130, 62, 62, 52, 92
    svg = SVG(left + cols * pw + (cols - 1) * gx + 24, top + 4 * ph + 3 * gy + 40)
    svg.text(svg.w / 2, 30, "Activation functions used in industry", 19, "middle", "700")
    svg.line(svg.w / 2 - 230, 56, svg.w / 2 - 200, 56, BLUE, 2.6)
    svg.text(svg.w / 2 - 194, 60, "f(x)", 13)
    svg.line(svg.w / 2 - 140, 56, svg.w / 2 - 110, 56, ORANGE, 2.2, "6 4")
    svg.text(svg.w / 2 - 104, 60, "derivative f′(x)", 13)
    svg.text(svg.w / 2 + 40, 60, "every panel: x from −4 to 4, y from −1.5 to 3", 13, color=MUTED)
    xs = np.linspace(-4, 4, 321)
    for i, (name, (f, df, *_)) in enumerate(panels):
        r, c = divmod(i, cols)
        ax = Axes(svg, left + c * (pw + gx), top + r * (ph + gy), pw, ph, (-4, 4), (-1.5, 3))
        ax.frame(xticks=[-4, -2, 0, 2, 4], yticks=[-1, 0, 1, 2], title=name)
        ax.plot(xs, df(xs), ORANGE, 2.0, "6 4")
        ax.plot(xs, f(xs), BLUE, 2.6)
    svg.save("16-neural-networks/images/activation-zoo.svg")


def fig_smooth_relus():
    svg = SVG(780, 500)
    ax = Axes(svg, 70, 60, 660, 360, (-4.5, 1.5), (-0.4, 1.5))
    ax.frame(xticks=[-4, -3, -2, -1, 0, 1], yticks=[-0.4, -0.2, 0, 0.5, 1, 1.5], xlabel="x")
    svg.text(svg.w / 2, 32, "ReLU and its smooth successors, zoomed in near zero", 17, "middle", "700")
    xs = np.linspace(-4.5, 1.5, 481)
    curves = [("ReLU  max(0, x)", acts.ZOO["relu"][0], GRAY, "5 4"),
              ("Softplus  log(1 + eˣ)", acts.softplus, PURPLE, None),
              ("GELU  x·Φ(x)", acts.gelu, BLUE, None),
              ("SiLU / Swish  x·σ(x)", acts.silu, ORANGE, None),
              ("Mish  x·tanh(softplus(x))", acts.mish, GREEN, None)]
    for name, f, color, dash in curves:
        ax.plot(xs, f(xs), color, 2.6 if dash is None else 2.2, dash)
    for name, f, color in [("GELU", acts.gelu, BLUE), ("SiLU", acts.silu, ORANGE), ("Mish", acts.mish, GREEN)]:
        i = np.argmin(f(xs))
        ax.dot(xs[i], f(xs)[i], color, 4.5)
    legend(svg, 95, 82, [(n, c, d) for n, _, c, d in curves])
    svg.text(svg.w / 2, 462, "Dots mark each minimum: GELU −0.17 at x = −0.75, SiLU −0.28 at x = −1.28, Mish −0.31 at x = −1.19.",
             12.5, "middle", color=MUTED)
    svg.text(svg.w / 2, 482, "Unlike ReLU, the smooth versions are differentiable at 0 and let small negative values through.",
             12.5, "middle", color=MUTED)
    svg.save("16-neural-networks/images/smooth-relus.svg")


def fig_signal_propagation():
    with contextlib.redirect_stdout(io.StringIO()):
        res = acts.part2_depth()
    svg = SVG(1120, 545)
    svg.text(560, 30, "A 50-layer network with no normalization and no residuals: forward signal and backward gradient",
             17, "middle", "700")
    fmt = lambda t: f"{t:g}" if 0.01 <= t <= 100 else f"1e{int(round(math.log10(t)))}"
    series = [(("selu", "LeCun"), "SELU, LeCun init", GREEN, None),
              (("relu", "He"), "ReLU, He init", BLUE, None),
              (("tanh", "Xavier"), "tanh, Xavier init", PURPLE, None),
              (("sigmoid", "Xavier"), "sigmoid, Xavier init", TEAL, "2 3"),
              (("relu", "Xavier"), "ReLU, Xavier init", BLUE, "6 4"),
              (("gelu_tanh", "He"), "GELU, He init", ORANGE, "6 4"),
              (("silu", "c"), "SiLU, unit-variance gain 2.81", RED, None)]
    layers = np.arange(1, 51)
    a1 = Axes(svg, 80, 70, 400, 320, (1, 50), (1e-6, 1e4), logy=True)
    a1.frame(xticks=[1, 10, 20, 30, 40, 50], yticks=[1e-6, 1e-4, 1e-2, 1, 100, 1e4], xlabel="layer",
             ylabel="std of activations (log)", title="Forward: activation scale", fmt=fmt)
    a2 = Axes(svg, 580, 70, 400, 320, (1, 50), (1e-32, 1e4), logy=True)
    a2.frame(xticks=[1, 10, 20, 30, 40, 50], yticks=[1e-32, 1e-24, 1e-16, 1e-8, 1], xlabel="layer",
             ylabel="‖∂L/∂W‖ ÷ last layer's (log)", title="Backward: weight-gradient size", fmt=fmt)
    for key, name, color, dash in series:
        stds, gnorms = res[key]
        a1.plot(layers, stds, color, 2.4, dash)
        a2.plot(layers, np.array(gnorms) / gnorms[-1], color, 2.4, dash)
    for i, (_, name, color, dash) in enumerate(series):
        col, row = divmod(i, 4)
        x0, y0 = 120 + col * 330, 440 + row * 18
        svg.line(x0, y0, x0 + 26, y0, color, 2.4, dash)
        svg.text(x0 + 32, y0 + 4, name, 12)
    svg.text(1000, 445, "Sigmoid's activations look fine,", 12, "middle", color=MUTED)
    svg.text(1000, 463, "but its gradients vanish (right).", 12, "middle", color=MUTED)
    svg.text(560, 530, "ReLU + He keeps its scale; SELU self-normalizes; GELU and SiLU have no stable gain (they act like x/2 near 0 "
             "and like ReLU for large x), so they need normalization and residuals.", 11.5, "middle", color=MUTED)
    svg.save("16-neural-networks/images/signal-propagation.svg")


# --------------------------------------------------------------------------
# Eigenvector figures
# --------------------------------------------------------------------------
def unit_circle(n=361):
    t = np.linspace(0, 2 * math.pi, n)
    return np.c_[np.cos(t), np.sin(t)]


def fig_eigenvectors():
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    svg = SVG(980, 500)
    svg.text(490, 30, "Eigenvectors keep their direction; everything else turns", 18, "middle", "700")
    lim = (-3.4, 3.4)
    axL = Axes(svg, 60, 70, 360, 360, lim, lim)
    axR = Axes(svg, 580, 70, 360, 360, lim, lim)
    axL.frame(xticks=[-3, -2, -1, 0, 1, 2, 3], yticks=[-3, -2, -1, 0, 1, 2, 3], title="Before: unit vectors x")
    axR.frame(xticks=[-3, -2, -1, 0, 1, 2, 3], yticks=[-3, -2, -1, 0, 1, 2, 3], title="After: A x,  A = [[2, 1], [1, 2]]")
    svg.line(445, 250, 555, 250, TEXT, 2.2, None, True)
    svg.text(500, 240, "multiply by A", 13, "middle", "600")
    C = unit_circle()
    axL.plot(C[:, 0], C[:, 1], GRAY, 1.5)
    AC = C @ A.T
    axR.plot(AC[:, 0], AC[:, 1], GRAY, 1.5)
    for k in range(16):
        t = k * math.pi / 8
        v = np.array([math.cos(t), math.sin(t)])
        axL.arrow(0, 0, *v, GRAY, 1.2, 0.45)
        axR.arrow(0, 0, *(A @ v), GRAY, 1.2, 0.45)
    s = 1 / math.sqrt(2)
    v1, v2, x = np.array([s, s]), np.array([-s, s]), np.array([1.0, 0.0])
    for ax in (axL, axR):
        ax.plot([-3.4, 3.4], [-3.4, 3.4], BLUE, 1.2, "5 4", 0.7)
        ax.plot([3.4, -3.4], [-3.4, 3.4], ORANGE, 1.2, "5 4", 0.7)
    axL.arrow(0, 0, *v1, BLUE, 3); axL.arrow(0, 0, *v2, ORANGE, 3); axL.arrow(0, 0, *x, RED, 3)
    axR.arrow(0, 0, *(A @ v1), BLUE, 3); axR.arrow(0, 0, *(A @ v2), ORANGE, 3); axR.arrow(0, 0, *(A @ x), RED, 3)
    axL.label(*v1, "v₁", BLUE, 14, "start", 6, -4, "600"); axL.label(*v2, "v₂", ORANGE, 14, "end", -6, -4, "600")
    axL.label(*x, "x", RED, 14, "start", 6, 14, "600")
    axR.label(*(A @ v1), "A v₁ = 3 v₁", BLUE, 13, "start", 6, 0, "600")
    axR.label(*(A @ v2), "A v₂ = 1 · v₂", ORANGE, 13, "end", -8, -6, "600")
    axR.label(*(A @ x), "A x = (2, 1)", RED, 13, "start", 8, 20, "600")
    axR.label(*(A @ x), "turned 26.6°", RED, 13, "start", 8, 37, "600")
    svg.text(490, 480, "Dashed lines are the eigenvector directions: A only stretches along them (by λ₁ = 3 and λ₂ = 1).",
             12.5, "middle", color=MUTED)
    svg.save("00-math/images/eigenvectors.svg")


def fig_svd_geometry():
    M = np.array([[1.3, 0.8], [-0.4, 0.9]])
    U, s, Vt = np.linalg.svd(M)
    if np.linalg.det(U) < 0:                        # make U and V proper rotations (det M > 0)
        U[:, 1] *= -1; Vt[1] *= -1
    assert np.allclose(U @ np.diag(s) @ Vt, M) and np.linalg.det(U) > 0 and np.linalg.det(Vt) > 0
    svg = SVG(1100, 380)
    svg.text(550, 30, "The SVD: every matrix is rotate → stretch → rotate   (M = U Σ Vᵀ)", 18, "middle", "700")
    lim = (-1.9, 1.9)
    C = unit_circle()
    stages = [("1. Unit circle", np.eye(2), "right singular vectors v₁, v₂"),
              ("2. After Vᵀ (rotate)", Vt, "v₁, v₂ land on the axes"),
              ("3. After Σ (stretch)", np.diag(s) @ Vt, f"σ₁ = {s[0]:.2f}, σ₂ = {s[1]:.2f}"),
              ("4. After U (rotate) = M", M, "σ₁u₁, σ₂u₂: the ellipse's axes")]
    for i, (title, T, note) in enumerate(stages):
        ax = Axes(svg, 40 + i * 268, 70, 240, 240, lim, lim)
        ax.frame(xticks=[-1, 0, 1], yticks=[-1, 0, 1], title=title)
        P = C @ T.T
        ax.plot(P[:, 0], P[:, 1], GRAY, 1.8)
        a, b = T @ Vt[0], T @ Vt[1]                 # images of v1 and v2
        ax.arrow(0, 0, *a, BLUE, 3); ax.arrow(0, 0, *b, ORANGE, 3)
        svg.text(40 + i * 268 + 120, 338, note, 12, "middle", color=MUTED)
        if i < 3:
            svg.line(40 + i * 268 + 244, 190, 40 + i * 268 + 264, 190, TEXT, 1.6, None, True)
    svg.save("00-math/images/svd-geometry.svg")


def fig_power_iteration():
    th = math.radians(30)
    Q = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    A = Q @ np.diag([5.0, 3.0]) @ Q.T
    v1 = Q[:, 0]
    x = np.array([math.cos(math.radians(150)), math.sin(math.radians(150))])
    iters = [x]
    for _ in range(40):
        x = A @ x; x = x / np.linalg.norm(x); iters.append(x)
    svg = SVG(980, 470)
    svg.text(490, 30, "Power iteration: multiply by A, normalize, repeat", 18, "middle", "700")
    ax = Axes(svg, 60, 70, 320, 320, (-1.3, 1.3), (-1.3, 1.3))
    ax.frame(xticks=[-1, 0, 1], yticks=[-1, 0, 1], title="Iterates on the unit circle")
    C = unit_circle()
    ax.plot(C[:, 0], C[:, 1], GRAY, 1.2)
    ax.plot([-1.3 * v1[0], 1.3 * v1[0]], [-1.3 * v1[1], 1.3 * v1[1]], BLUE, 1.5, "6 4")
    for k in range(7):
        op = 0.25 + 0.75 * k / 6
        ax.arrow(0, 0, *iters[k], ORANGE if k else RED, 2.4, op)
    for k, name in [(0, "x₀"), (1, "x₁"), (2, "x₂")]:
        ax.label(*(iters[k] * 1.13), name, TEXT, 12.5, "middle", 0, 4, "600")
    ax.label(*(iters[6] * 1.1), "x₃ … x₆", TEXT, 12.5, "end", -4, 12, "600")
    ax.label(*(v1 * 1.05), "top eigenvector v₁", BLUE, 12, "start", 4, 18, "600")
    ang = [math.degrees(math.acos(min(1.0, abs(v @ v1)))) for v in iters]
    ax2 = Axes(svg, 500, 70, 420, 320, (0, 30), (1e-6, 100), logy=True)
    ax2.frame(xticks=[0, 5, 10, 15, 20, 25, 30], yticks=[1e-6, 1e-4, 1e-2, 1, 100], xlabel="iteration k",
              ylabel="angle to v₁ (degrees, log)", title="Error shrinks by λ₂/λ₁ = 3/5 each step",
              fmt=lambda t: f"{t:g}" if 0.01 <= t <= 100 else f"1e{int(round(math.log10(t)))}")
    ks = np.arange(31)
    ax2.plot(ks, ang[:31], ORANGE, 2.6)
    ax2.plot(ks, ang[1] / 0.6 * 0.6 ** ks, GRAY, 1.6, "5 4")
    ax2.label(17, 0.05, "theory: ∝ (3/5)ᵏ", GRAY, 12.5, "start", 0, 0, "600")
    ax2.label(4, 0.3, "measured", ORANGE, 12.5, "end", -6, 0, "600")
    svg.text(490, 455, "A = Q diag(5, 3) Qᵀ. Each multiplication grows the v₁ component 5/3 times faster than the other.",
             12.5, "middle", color=MUTED)
    svg.save("00-math/images/power-iteration.svg")


def fig_eigen_dynamics():
    svg = SVG(1120, 420)
    svg.text(560, 30, "Eigenvalues decide stability: recurrences and gradient descent", 18, "middle", "700")
    fmt = lambda t: f"{t:g}" if 0.01 <= t <= 100 else f"1e{int(round(math.log10(t)))}"
    a1 = Axes(svg, 70, 70, 290, 270, (0, 50), (1e-3, 1e3), logy=True)
    a1.frame(xticks=[0, 10, 20, 30, 40, 50], yticks=[1e-3, 1e-2, 0.1, 1, 10, 100, 1e3], xlabel="time step t",
             ylabel="‖hₜ‖ (log)", title="hₜ = W hₜ₋₁ with spectral radius ρ", fmt=fmt)
    t = np.arange(51)
    for rho, color in [(1.1, RED), (1.0, GRAY), (0.9, BLUE)]:
        a1.plot(t, rho ** t, color, 2.6)
        a1.label(50, rho ** 50, f"ρ = {rho}", color, 12, "end", -4, -8 if rho != 0.9 else 16, "600")
    a2 = Axes(svg, 440, 70, 290, 270, (0, 2.6), (0, 1.8))
    a2.frame(xticks=[0, 0.5, 1, 1.5, 2, 2.5], yticks=[0, 0.5, 1, 1.5], xlabel="learning rate × λ",
             ylabel="|1 − ηλ| per step", title="Gradient descent on one eigen-direction")
    svg.add(f'<rect x="{a2.X(0):.1f}" y="{a2.y}" width="{a2.X(2) - a2.X(0):.1f}" height="{a2.h}" fill="{GREEN}" fill-opacity="0.08"/>')
    xs = np.linspace(0, 2.6, 300)
    a2.plot(xs, np.abs(1 - xs), PURPLE, 2.6)
    a2.plot([0, 2.6], [1, 1], GRAY, 1.4, "5 4")
    a2.label(1.0, 1.55, "stable: η < 2/λ", GREEN, 12.5, "middle", 0, 0, "600")
    a2.label(2.3, 1.55, "diverges", RED, 12.5, "middle", 0, 0, "600")
    a3 = Axes(svg, 810, 70, 290, 270, (0, 40), (1e-6, 1e2), logy=True)
    a3.frame(xticks=[0, 10, 20, 30, 40], yticks=[1e-6, 1e-4, 1e-2, 1, 100], xlabel="step",
             ylabel="|error| (log)", title="Error along the top eigenvector", fmt=fmt)
    k = np.arange(41)
    for m, color in [(0.5, BLUE), (1.0, GREEN), (1.9, ORANGE), (2.1, RED)]:
        a3.plot(k, np.abs(1 - m) ** k + (1e-300 if m == 1.0 else 0), color, 2.4)
    for m, color, y in [(0.5, BLUE, 2e-6), (1.9, ORANGE, 2e-1), (2.1, RED, 2e2)]:
        a3.label(40, y, f"η = {m}/λmax", color, 12, "end", -4, 0, "600")
    a3.label(3, 2e-6, "η = 1/λmax: 1 step", GREEN, 12, "start", 0, 0, "600")
    svg.text(560, 400, "Left: |λ| < 1 vanishes, |λ| > 1 explodes (RNNs, deep linear stacks). Middle and right: η·λmax must stay below 2.",
             12.5, "middle", color=MUTED)
    svg.save("00-math/images/eigen-dynamics.svg")


def fig_pca():
    r = np.random.default_rng(4)
    th = math.radians(28)
    Q = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    X = r.standard_normal((400, 2)) * np.sqrt([4.0, 0.35]) @ Q.T + np.array([0.3, 0.2])
    mu = X.mean(0)
    lam, W = np.linalg.eigh(np.cov(X.T))
    lam, W = lam[::-1], W[:, ::-1]
    if W[0, 0] < 0: W[:, 0] *= -1
    if W[1, 1] < 0: W[:, 1] *= -1
    svg = SVG(760, 520)
    svg.text(380, 30, "PCA: the eigenvectors of the covariance matrix are the principal axes", 17, "middle", "700")
    ax = Axes(svg, 70, 60, 620, 400, (-6.2, 6.8), (-4.2, 4.2))
    ax.frame(xticks=[-6, -4, -2, 0, 2, 4, 6], yticks=[-4, -2, 0, 2, 4])
    for p in X:
        ax.dot(p[0], p[1], GRAY, 2.4, 0.45)
    for i, color in enumerate([BLUE, ORANGE]):
        end = mu + 2 * math.sqrt(lam[i]) * W[:, i]
        ax.arrow(*mu, *end, color, 3.4)
        ax.label(*end, f"PC{i + 1}: λ = {lam[i]:.2f} ({lam[i] / lam.sum():.0%} of variance)", color, 13,
                 "end", -8 if i == 0 else -6, -14 if i == 0 else -8, "600")
    svg.text(380, 500, "Arrows are 2√λ long. Projecting onto PC1 alone keeps most of the variance and loses only λ₂.",
             12.5, "middle", color=MUTED)
    svg.save("00-math/images/pca.svg")


if __name__ == "__main__":
    fig_activation_zoo()
    fig_smooth_relus()
    fig_signal_propagation()
    fig_eigenvectors()
    fig_svd_geometry()
    fig_power_iteration()
    fig_eigen_dynamics()
    fig_pca()
