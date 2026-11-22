"""Native PowerPoint figures.

Every mark is a PowerPoint shape, line or text box (Arial), drawn from the result tables with python-pptx, so a figure
can be edited in PowerPoint (move a label, change a colour, regroup a panel) and exported from PowerPoint as vector
PDF. The slide has the size of the printed figure (millimetres); all coordinates below are in millimetres from the
top-left corner, all font sizes and line widths in points.

Style: recessive hairline grid and axes, thin data lines, markers with a white ring, text in ink colours (never in the
series colour), one fixed colour and marker per model in every figure.
"""
import re

from PIL import ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

MM = 36000                 # EMU per millimetre
PT = 25.4 / 72             # millimetres per point
FONT = "Arial"
_TTF = {False: "/mnt/c/Windows/Fonts/arial.ttf", True: "/mnt/c/Windows/Fonts/arialbd.ttf"}
_FONTS = {}

# ink and chrome
INK, INK2, MUTED, GRID, AXIS, WHITE = "0b0b0b", "52514e", "898781", "e4e3df", "8f8d87", "ffffff"
# categorical hues (validated: orange, blue and aqua separate all-pairs for colour-vision deficiency; the fourth
# series is a neutral dark grey)
ORANGE, BLUE, AQUA, GREY, VIOLET = "eb6834", "2a78d6", "1baf7a", "52514e", "6250d6"
# fixed model -> (colour, marker, label)
MODELS = {"lgbm_plus": (ORANGE, "square", "LightGBM-plus"), "gnn": (BLUE, "circle", "ObsGNN"),
          "strats": (AQUA, "diamond", "STraTS"), "grud": (GREY, "triangle", "GRU-D")}
# sequential ramps (light -> dark), one hue each
ORANGE_RAMP = ["fef1ea", "fbd9c9", "f7bda3", "f29f7c", "ee8257", "eb6834", "cf5524", "a9431b", "823312"]
BLUE_RAMP = ["eaf2fd", "cde2fb", "b7d3f6", "9ec5f4", "86b6ef", "6da7ec", "5598e7", "3987e5", "2a78d6", "256abf",
             "1c5cab", "184f95", "104281"]
TINT = {ORANGE: "f7c6b0", BLUE: "b3d0f2", AQUA: "a9e2cd", GREY: "c9c8c4", VIOLET: "c8c1f1"}
DASH = {"dash": MSO_LINE_DASH_STYLE.DASH, "sysdash": MSO_LINE_DASH_STYLE.SQUARE_DOT, "dot": MSO_LINE_DASH_STYLE.ROUND_DOT,
        "longdash": MSO_LINE_DASH_STYLE.LONG_DASH}
SHAPES = {"circle": MSO_SHAPE.OVAL, "square": MSO_SHAPE.RECTANGLE, "diamond": MSO_SHAPE.DIAMOND,
          "triangle": MSO_SHAPE.ISOSCELES_TRIANGLE}
_AREA = {"circle": 1.0, "square": 0.88, "diamond": 1.2, "triangle": 1.15}   # size factors for equal visual weight


def rgb(h):
    return RGBColor.from_string(h.lstrip("#").upper())


def emu(mm):
    return Emu(int(round(mm * MM)))


def text_width(s, size, bold=False):
    """Width in millimetres of a single line of Arial text (markup removed)."""
    key = bold
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(_TTF[bold], 200)
    plain = re.sub(r"[_^]\{([^}]*)\}", r"\1", s)
    return _FONTS[key].getlength(plain) / 200 * size * PT


def _runs(s):
    """Split 'a_{b}c^{d}' into (text, baseline) runs; baseline in 1/1000 %: 0, -25000 (subscript), 30000 (superscript)."""
    out, pos = [], 0
    for m in re.finditer(r"([_^])\{([^}]*)\}", s):
        if m.start() > pos:
            out.append((s[pos:m.start()], 0))
        out.append((m.group(2), -25000 if m.group(1) == "_" else 30000))
        pos = m.end()
    if pos < len(s):
        out.append((s[pos:], 0))
    return out or [("", 0)]


class Fig:
    def __init__(self, width, height):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = emu(width), emu(height)
        self.slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.w, self.h = width, height
        self.shapes = self.slide.shapes

    def save(self, path):
        self.prs.save(str(path))

    def group(self):
        return self.slide.shapes.add_group_shape().shapes

    # ------------------------------------------------------------------ primitives
    def _ln(self, shp, color, lw, dash=None, round_=True):
        if color is None:
            shp.line.fill.background()
            return
        shp.line.color.rgb = rgb(color)
        shp.line.width = Pt(lw)
        if dash:
            shp.line.dash_style = DASH[dash]
        ln = shp.line._get_or_add_ln()
        if round_:
            ln.set("cap", "rnd")
            if ln.find(qn("a:round")) is None:
                ln.append(ln.makeelement(qn("a:round"), {}))

    def line(self, x1, y1, x2, y2, color=AXIS, lw=0.5, dash=None, shapes=None, arrow=False, cap_round=True):
        c = (shapes or self.shapes).add_connector(MSO_CONNECTOR.STRAIGHT, emu(x1), emu(y1), emu(x2), emu(y2))
        st = c._element.find(qn("p:style"))          # the theme style adds a shadow to connectors: drop it
        if st is not None:
            c._element.remove(st)
        self._ln(c, color, lw, dash, cap_round)
        if arrow:
            ln = c.line._get_or_add_ln()
            ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
        return c

    def polyline(self, pts, color, lw=1.2, dash=None, shapes=None, fill=None, close=False, arrow=False):
        pts = [(int(round(x * MM)), int(round(y * MM))) for x, y in pts]
        if len({p[0] for p in pts}) == 1:       # degenerate extents confuse the renderer: nudge by one EMU
            pts[-1] = (pts[-1][0] + 1, pts[-1][1])
        if len({p[1] for p in pts}) == 1:
            pts[-1] = (pts[-1][0], pts[-1][1] + 1)
        fb = (shapes or self.shapes).build_freeform(pts[0][0], pts[0][1], scale=1.0)
        fb.add_line_segments(pts[1:], close=close)
        shp = fb.convert_to_shape()
        shp.shadow.inherit = False
        if fill:
            shp.fill.solid()
            shp.fill.fore_color.rgb = rgb(fill)
        else:
            shp.fill.background()
        self._ln(shp, color, lw, dash)
        if arrow:
            ln = shp.line._get_or_add_ln()
            ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
        return shp

    def rect(self, x, y, w, h, fill=None, line=None, lw=0.5, radius=0.0, shapes=None, dash=None):
        kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
        shp = (shapes or self.shapes).add_shape(kind, emu(x), emu(y), emu(w), emu(h))
        if radius:
            shp.adjustments[0] = min(0.5, radius / min(w, h))
        shp.shadow.inherit = False
        if fill:
            shp.fill.solid()
            shp.fill.fore_color.rgb = rgb(fill)
        else:
            shp.fill.background()
        self._ln(shp, line, lw, dash, round_=False)
        return shp

    def ellipse(self, x, y, w, h, fill=None, line=None, lw=0.5, shapes=None, dash=None):
        """Ellipse centred on (x, y)."""
        shp = (shapes or self.shapes).add_shape(MSO_SHAPE.OVAL, emu(x - w / 2), emu(y - h / 2), emu(w), emu(h))
        shp.shadow.inherit = False
        if fill:
            shp.fill.solid()
            shp.fill.fore_color.rgb = rgb(fill)
        else:
            shp.fill.background()
        self._ln(shp, line, lw, dash, round_=False)
        return shp

    def bezier(self, p0, p1, p2, color, lw=0.75, dash=None, shapes=None, arrow=False, n=24):
        """Quadratic Bezier curve from p0 to p2 with control point p1, drawn as a polyline."""
        pts = []
        for i in range(n + 1):
            t = i / n
            pts.append(((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0],
                        (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]))
        return self.polyline(pts, color, lw, dash, shapes=shapes, arrow=arrow)

    def marker(self, x, y, shape="circle", color=INK, size=4.6, hollow=False, shapes=None, ring=0.6):
        """Marker centred on (x, y); size is the diameter in points. Filled markers carry a white ring."""
        d = size * PT * _AREA.get(shape, 1.0)
        dy = -d * 0.08 if shape == "triangle" else 0.0        # optical centring of the triangle
        shp = (shapes or self.shapes).add_shape(SHAPES[shape], emu(x - d / 2), emu(y - d / 2 + dy), emu(d), emu(d))
        shp.shadow.inherit = False
        shp.fill.solid()
        if hollow:
            shp.fill.fore_color.rgb = rgb(WHITE)
            self._ln(shp, color, 0.9, round_=False)
        else:
            shp.fill.fore_color.rgb = rgb(color)
            self._ln(shp, WHITE if ring else None, ring, round_=False)
        return shp

    def text(self, x, y, s, size=6.5, color=INK2, bold=False, ha="c", va="m", rot=0, italic=False, shapes=None,
             width=None, wrap=False, spacing=None):
        """Text anchored at (x, y). ha: l/c/r, va: t/m/b. Rotated text (rot in degrees, counter-clockwise) is
        centred on (x, y). Markup: _{subscript}, ^{superscript}; '\\n' starts a new line."""
        lines = s.split("\n")
        lh = size * 1.2 * PT * (spacing or 1.0)
        tw = width or (max(text_width(l, size, bold) for l in lines) + 0.6)
        th = lh * len(lines)
        if rot:
            left, top = x - tw / 2, y - th / 2
        else:
            left = x - {"l": 0, "c": tw / 2, "r": tw}[ha]
            top = y - {"t": 0, "m": th / 2, "b": th}[va]
        tb = (shapes or self.shapes).add_textbox(emu(left), emu(top), emu(tw), emu(th))
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.word_wrap = bool(wrap)
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}["m" if rot else va]
        for k, l in enumerate(lines):
            p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}["c" if rot else ha]
            if spacing:
                p.line_spacing = spacing
            for t, base in _runs(l):
                r = p.add_run()
                r.text = t
                f = r.font
                f.size, f.name, f.bold, f.italic = Pt(size), FONT, bold, italic
                f.color.rgb = rgb(color)
                if base:
                    r._r.get_or_add_rPr().set("baseline", str(base))
        if rot:
            tb.rotation = -rot
        return tb

    def label(self, x, y, letter, title=None, size=9, shapes=None):
        """Panel letter (bold) with an optional panel title."""
        self.text(x, y, letter, size=size, color=INK, bold=True, ha="l", va="t", shapes=shapes)
        if title:
            self.text(x + text_width(letter, size, True) + 1.6, y + (size - 7.5) * PT * 0.9, title, size=7.5, color=INK,
                      bold=True, ha="l", va="t", shapes=shapes)

    def legend(self, x, y, items, size=6.5, dy=3.4, shapes=None, key=6.0, cols=1, colw=None, gap=5.0):
        """items: (label, dict(color, marker, hollow, dash, line, swatch)). Keys start at (x, y). cols=1: one column
        downwards; cols>1 with colw: a grid; colw=None with cols>1: one row, spaced by the width of the labels."""
        cx, cy = x, y
        for k, (lab, st) in enumerate(items):
            if cols > 1 and colw:
                cx, cy = x + (k % cols) * colw, y + (k // cols) * dy
            elif cols == 1:
                cx, cy = x, y + k * dy
            if st.get("swatch"):
                self.rect(cx + 0.8, cy - 1.1, key - 1.6, 2.2, fill=st["swatch"], shapes=shapes)
            else:
                if st.get("line", True):
                    self.line(cx, cy, cx + key, cy, st["color"], st.get("lw", 1.2), st.get("dash"), shapes=shapes)
                if st.get("marker"):
                    self.marker(cx + key / 2, cy, st["marker"], st["color"], st.get("size", 4.4), st.get("hollow", False),
                                shapes=shapes)
            self.text(cx + key + 1.2, cy, lab, size=size, color=INK2, ha="l", va="m", shapes=shapes)
            if cols > 1 and not colw:
                cx += key + 1.2 + text_width(lab, size) + gap
        return cx


class Axes:
    """A plot area with its own coordinate system. x is categorical (positions 0..n-1) or numeric; y numeric."""

    def __init__(self, fig, x, y, w, h, ylim, xlim=None, n=None, xlog=False, ylog=False, group=True, pad=0.5):
        self.f, self.x0, self.y0, self.w, self.h = fig, x, y, w, h
        self.ylim, self.ylog, self.xlog = ylim, ylog, xlog
        self.xlim = xlim if xlim is not None else (-pad, n - 1 + pad)
        self.s = fig.group() if group else fig.shapes

    def _t(self, v, lim, log):
        import math
        if log:
            return (math.log10(v) - math.log10(lim[0])) / (math.log10(lim[1]) - math.log10(lim[0]))
        return (v - lim[0]) / (lim[1] - lim[0])

    def X(self, v):
        return self.x0 + self._t(v, self.xlim, self.xlog) * self.w

    def Y(self, v):
        return self.y0 + self.h - self._t(v, self.ylim, self.ylog) * self.h

    # ------------------------------------------------------------------ chrome
    def grid_y(self, ticks, color=GRID, lw=0.4):
        for t in ticks:
            self.f.line(self.x0, self.Y(t), self.x0 + self.w, self.Y(t), color, lw, shapes=self.s, cap_round=False)

    def grid_x(self, ticks, color=GRID, lw=0.4):
        for t in ticks:
            self.f.line(self.X(t), self.y0, self.X(t), self.y0 + self.h, color, lw, shapes=self.s, cap_round=False)

    def spines(self, left=True, bottom=True, color=AXIS, lw=0.5):
        if left:
            self.f.line(self.x0, self.y0, self.x0, self.y0 + self.h, color, lw, shapes=self.s, cap_round=False)
        if bottom:
            self.f.line(self.x0, self.y0 + self.h, self.x0 + self.w, self.y0 + self.h, color, lw, shapes=self.s,
                        cap_round=False)

    def yticks(self, ticks, fmt="{:.2f}", size=6.5, tick=0.8, labels=True, color=AXIS):
        for t in ticks:
            y = self.Y(t)
            if tick:
                self.f.line(self.x0 - tick, y, self.x0, y, color, 0.5, shapes=self.s, cap_round=False)
            if labels:
                lab = fmt(t) if callable(fmt) else fmt.format(t)
                self.f.text(self.x0 - tick - 0.7, y, lab.replace("-", "−"), size=size, ha="r", va="m", shapes=self.s)

    def xticks(self, ticks, labels, size=6.5, tick=0.8, color=AXIS, dy=0.0):
        for t, lab in zip(ticks, labels):
            x = self.X(t)
            if tick:
                self.f.line(x, self.y0 + self.h, x, self.y0 + self.h + tick, color, 0.5, shapes=self.s, cap_round=False)
            self.f.text(x, self.y0 + self.h + tick + 0.6 + dy, lab, size=size, ha="c", va="t", shapes=self.s)

    def xlabel(self, s, size=7, dy=6.2):
        self.f.text(self.x0 + self.w / 2, self.y0 + self.h + dy, s, size=size, color=INK, ha="c", va="t", shapes=self.s)

    def ylabel(self, s, size=7, dx=9.0):
        self.f.text(self.x0 - dx, self.y0 + self.h / 2, s, size=size, color=INK, rot=90, shapes=self.s)

    def title(self, letter, s=None, dy=5.2, dx=None):
        self.f.label(self.x0 - (9.0 if dx is None else dx), self.y0 - dy, letter, s, shapes=self.s)

    # ------------------------------------------------------------------ marks
    def hline(self, y, color=INK2, lw=0.6, dash=None):
        self.f.line(self.x0, self.Y(y), self.x0 + self.w, self.Y(y), color, lw, dash, shapes=self.s, cap_round=False)

    def errorbars(self, xs, lo, hi, color, lw=0.7):
        for x, a, b in zip(xs, lo, hi):
            self.f.line(self.X(x), self.Y(a), self.X(x), self.Y(b), color, lw, shapes=self.s)

    def herrorbars(self, ys, lo, hi, color, lw=0.7):
        for y, a, b in zip(ys, lo, hi):
            self.f.line(self.X(a), self.Y(y), self.X(b), self.Y(y), color, lw, shapes=self.s)

    def plot(self, xs, ys, color, lw=1.2, dash=None):
        return self.f.polyline([(self.X(x), self.Y(y)) for x, y in zip(xs, ys)], color, lw, dash, shapes=self.s)

    def markers(self, xs, ys, shape, color, size=4.6, hollow=False):
        for x, y in zip(xs, ys):
            self.f.marker(self.X(x), self.Y(y), shape, color, size, hollow, shapes=self.s)

    def series(self, xs, ys, color, shape, lo=None, hi=None, dash=None, hollow=False, lw=1.2, size=4.6, line=True):
        """Error bars, line and markers in drawing order."""
        if lo is not None:
            self.errorbars(xs, lo, hi, color)
        if line:
            self.plot(xs, ys, color, lw, dash)
        self.markers(xs, ys, shape, color, size, hollow)

    def bar(self, x, y0, y1, width, fill, gap=0.0):
        """Vertical bar centred on x (data units) from y0 to y1; width in mm; gap trims the top (surface gap)."""
        top, bot = self.Y(max(y0, y1)), self.Y(min(y0, y1))
        if bot - top - gap <= 0:
            return None
        return self.f.rect(self.X(x) - width / 2, top + gap, width, bot - top - gap, fill=fill, shapes=self.s)

    def text(self, x, y, s, **kw):
        return self.f.text(self.X(x), self.Y(y), s, shapes=self.s, **kw)
