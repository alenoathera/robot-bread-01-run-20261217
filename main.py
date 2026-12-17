#!/usr/bin/env python3
"""Procedural 2x-supersampled illustration of a proud tiny robot baker
holding up an oversized, hilariously lopsided loaf of sourdough bread.

Uses only the Python standard library.
"""

import math
import os
import random
import struct
import zlib

OUTPUT_SIZE = 1024
SCALE = 2
WIDTH = OUTPUT_SIZE * SCALE
HEIGHT = OUTPUT_SIZE * SCALE


def clamp_u8(val: float) -> int:
    if val <= 0.0:
        return 0
    if val >= 255.0:
        return 255
    return int(val + 0.5)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c0[0] + (c1[0] - c0[0]) * t + 0.5),
        int(c0[1] + (c1[1] - c0[1]) * t + 0.5),
        int(c0[2] + (c1[2] - c0[2]) * t + 0.5),
    )


def catmull_rom(
    pts: list[tuple[float, float]],
    closed: bool = True,
    steps_per_seg: int = 16,
) -> list[tuple[float, float]]:
    """Sample a smooth Catmull-Rom spline through control points."""
    n = len(pts)
    if n < 3:
        return list(pts)
    out: list[tuple[float, float]] = []
    seg_count = n if closed else n - 1
    for i in range(seg_count):
        if closed:
            p0 = pts[(i - 1) % n]
            p1 = pts[i % n]
            p2 = pts[(i + 1) % n]
            p3 = pts[(i + 2) % n]
        else:
            p0 = pts[max(0, i - 1)]
            p1 = pts[i]
            p2 = pts[min(n - 1, i + 1)]
            p3 = pts[min(n - 1, i + 2)]
        for s in range(steps_per_seg):
            t = s / steps_per_seg
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    if not closed:
        out.append(pts[-1])
    return out


def rounded_rect_points(
    cx: float,
    cy: float,
    w: float,
    h: float,
    r: float,
    angle_deg: float = 0.0,
    arc_steps: int = 8,
) -> list[tuple[float, float]]:
    """Build polygon points for a rotated rounded rectangle centered at (cx, cy)."""
    hw = w * 0.5
    hh = h * 0.5
    r = min(r, hw, hh)
    corners = [
        (hw - r, hh - r, 0.0, math.pi * 0.5),
        (-hw + r, hh - r, math.pi * 0.5, math.pi),
        (-hw + r, -hh + r, math.pi, math.pi * 1.5),
        (hw - r, -hh + r, math.pi * 1.5, math.pi * 2.0),
    ]
    rad = math.radians(angle_deg)
    ca = math.cos(rad)
    sa = math.sin(rad)
    pts: list[tuple[float, float]] = []
    for ox, oy, a0, a1 in corners:
        for i in range(arc_steps + 1):
            a = a0 + (a1 - a0) * (i / arc_steps)
            lx = ox + r * math.cos(a)
            ly = oy + r * math.sin(a)
            pts.append((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
    return pts


def rotate_pts(
    pts: list[tuple[float, float]],
    cx: float,
    cy: float,
    angle_deg: float,
) -> list[tuple[float, float]]:
    rad = math.radians(angle_deg)
    ca = math.cos(rad)
    sa = math.sin(rad)
    return [
        (cx + (x - cx) * ca - (y - cy) * sa, cy + (x - cx) * sa + (y - cy) * ca)
        for x, y in pts
    ]


class Canvas:
    """Fast 2x-supersampled RGB rasterizer using separate channel bytearrays."""

    def __init__(self) -> None:
        self.w = WIDTH
        self.h = HEIGHT
        self.s = SCALE
        n = self.w * self.h
        self.r = bytearray(n)
        self.g = bytearray(n)
        self.b = bytearray(n)

    def _blend_pixel(self, idx: int, cr: int, cg: int, cb: int, a: float) -> None:
        if a <= 0.0:
            return
        if a >= 0.999:
            self.r[idx] = cr
            self.g[idx] = cg
            self.b[idx] = cb
            return
        ia = 1.0 - a
        self.r[idx] = int(self.r[idx] * ia + cr * a + 0.5)
        self.g[idx] = int(self.g[idx] * ia + cg * a + 0.5)
        self.b[idx] = int(self.b[idx] * ia + cb * a + 0.5)

    def _fill_span(self, y: int, x0: int, x1: int, color: tuple[int, int, int], alpha: float) -> None:
        if y < 0 or y >= self.h:
            return
        x0 = max(0, x0)
        x1 = min(self.w, x1)
        if x1 <= x0:
            return
        cr, cg, cb = color
        row_off = y * self.w
        i0 = row_off + x0
        i1 = row_off + x1
        n = x1 - x0
        if alpha >= 0.999:
            self.r[i0:i1] = bytes((cr,)) * n
            self.g[i0:i1] = bytes((cg,)) * n
            self.b[i0:i1] = bytes((cb,)) * n
        else:
            ia = 1.0 - alpha
            ca_r = cr * alpha + 0.5
            ca_g = cg * alpha + 0.5
            ca_b = cb * alpha + 0.5
            r_buf = self.r
            g_buf = self.g
            b_buf = self.b
            for idx in range(i0, i1):
                r_buf[idx] = int(r_buf[idx] * ia + ca_r)
                g_buf[idx] = int(g_buf[idx] * ia + ca_g)
                b_buf[idx] = int(b_buf[idx] * ia + ca_b)

    def _fill_clipped_span(
        self,
        y: int,
        x0: int,
        x1: int,
        color: tuple[int, int, int],
        alpha: float,
        clip_spans: dict[int, list[tuple[int, int]]] | None,
    ) -> None:
        if clip_spans is None:
            self._fill_span(y, x0, x1, color, alpha)
            return
        spans = clip_spans.get(y)
        if not spans:
            return
        for cx0, cx1 in spans:
            sx0 = x0 if x0 > cx0 else cx0
            sx1 = x1 if x1 < cx1 else cx1
            if sx1 > sx0:
                self._fill_span(y, sx0, sx1, color, alpha)

    def fill_vgrad(
        self,
        y0: float,
        y1: float,
        c_top: tuple[int, int, int],
        c_bot: tuple[int, int, int],
    ) -> None:
        iy0 = max(0, int(round(y0 * self.s)))
        iy1 = min(self.h, int(round(y1 * self.s)))
        span = max(1, iy1 - iy0 - 1)
        w = self.w
        for y in range(iy0, iy1):
            t = (y - iy0) / span
            cr, cg, cb = lerp_color(c_top, c_bot, t)
            i0 = y * w
            i1 = i0 + w
            self.r[i0:i1] = bytes((cr,)) * w
            self.g[i0:i1] = bytes((cg,)) * w
            self.b[i0:i1] = bytes((cb,)) * w

    def compute_poly_spans(self, pts: list[tuple[float, float]]) -> dict[int, list[tuple[int, int]]]:
        """Scanline-convert a polygon in virtual coordinates into internal pixel spans."""
        s = self.s
        spts = [(x * s, y * s) for x, y in pts]
        n = len(spts)
        if n < 3:
            return {}
        ys = [p[1] for p in spts]
        ymin = max(0, int(math.floor(min(ys))))
        ymax = min(self.h - 1, int(math.ceil(max(ys))))
        spans: dict[int, list[tuple[int, int]]] = {}
        edges = [(spts[i], spts[(i + 1) % n]) for i in range(n)]
        for y in range(ymin, ymax + 1):
            yf = y + 0.5
            xs: list[float] = []
            for (x0, y0), (x1, y1) in edges:
                if (y0 <= yf < y1) or (y1 <= yf < y0):
                    t = (yf - y0) / (y1 - y0)
                    xs.append(x0 + t * (x1 - x0))
            if len(xs) >= 2:
                xs.sort()
                row_spans: list[tuple[int, int]] = []
                for i in range(0, len(xs) - 1, 2):
                    lx = max(0, int(math.floor(xs[i] + 0.5)))
                    rx = min(self.w, int(math.ceil(xs[i + 1] - 0.5)))
                    if rx > lx:
                        row_spans.append((lx, rx))
                if row_spans:
                    spans[y] = row_spans
        return spans

    def fill_spans(
        self,
        spans: dict[int, list[tuple[int, int]]],
        color: tuple[int, int, int],
        alpha: float = 1.0,
    ) -> None:
        for y, row_spans in spans.items():
            for x0, x1 in row_spans:
                self._fill_span(y, x0, x1, color, alpha)

    def fill_poly(
        self,
        pts: list[tuple[float, float]],
        color: tuple[int, int, int],
        alpha: float = 1.0,
        clip_spans: dict[int, list[tuple[int, int]]] | None = None,
    ) -> dict[int, list[tuple[int, int]]]:
        spans = self.compute_poly_spans(pts)
        for y, row_spans in spans.items():
            for x0, x1 in row_spans:
                self._fill_clipped_span(y, x0, x1, color, alpha, clip_spans)
        return spans

    def fill_ellipse(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        color: tuple[int, int, int],
        angle_deg: float = 0.0,
        alpha: float = 1.0,
        feather: float = 0.8,
        clip_spans: dict[int, list[tuple[int, int]]] | None = None,
    ) -> None:
        """Analytic anti-aliased rotated ellipse."""
        if rx <= 0.0 or ry <= 0.0 or alpha <= 0.0:
            return
        scx = cx * self.s
        scy = cy * self.s
        srx = rx * self.s
        sry = ry * self.s
        sf = feather * self.s

        rad = math.radians(angle_deg)
        c = math.cos(rad)
        s = math.sin(rad)
        inv_rx2 = 1.0 / (srx * srx)
        inv_ry2 = 1.0 / (sry * sry)

        A = c * c * inv_rx2 + s * s * inv_ry2
        C_coef = s * s * inv_rx2 + c * c * inv_ry2
        B_coef = 2.0 * c * s * (inv_rx2 - inv_ry2)

        extent_x = math.hypot(srx * c, sry * s) + sf + 2.0
        extent_y = math.hypot(srx * s, sry * c) + sf + 2.0
        y0 = max(0, int(math.floor(scy - extent_y)))
        y1 = min(self.h - 1, int(math.ceil(scy + extent_y)))

        r_in = max(0.0, 1.0 - sf / min(srx, sry))
        r_in2 = r_in * r_in
        r_out = 1.0 + sf / min(srx, sry)
        r_out2 = r_out * r_out
        cr, cg, cb = color
        w = self.w

        for y in range(y0, y1 + 1):
            dy = y + 0.5 - scy
            B = B_coef * dy
            C = C_coef * dy * dy
            disc_out = B * B - 4.0 * A * (C - r_out2)
            if disc_out <= 0.0:
                continue
            sd_out = math.sqrt(disc_out)
            x_out_l = scx + (-B - sd_out) / (2.0 * A)
            x_out_r = scx + (-B + sd_out) / (2.0 * A)

            disc_in = B * B - 4.0 * A * (C - r_in2)
            if disc_in > 0.0:
                sd_in = math.sqrt(disc_in)
                x_in_l = int(math.ceil(scx + (-B - sd_in) / (2.0 * A)))
                x_in_r = int(math.floor(scx + (-B + sd_in) / (2.0 * A)))
            else:
                x_in_l = int(math.ceil(x_out_r))
                x_in_r = x_in_l

            row_spans = clip_spans.get(y) if clip_spans is not None else [(0, w)]
            if not row_spans:
                continue

            if x_in_r > x_in_l:
                self._fill_clipped_span(y, x_in_l, x_in_r, color, alpha, clip_spans)

            xl_start = max(0, int(math.floor(x_out_l)))
            xr_end = min(w - 1, int(math.ceil(x_out_r)))

            # Left and right edge anti-aliasing
            ranges = (
                [(xl_start, min(xr_end + 1, x_in_l)), (max(xl_start, x_in_r), xr_end + 1)]
                if x_in_r > x_in_l
                else [(xl_start, xr_end + 1)]
            )
            for rx0, rx1 in ranges:
                for x in range(rx0, rx1):
                    in_clip = False
                    for cx0, cx1 in row_spans:
                        if cx0 <= x < cx1:
                            in_clip = True
                            break
                    if not in_clip:
                        continue
                    dx = x + 0.5 - scx
                    u = dx * c + dy * s
                    v = -dx * s + dy * c
                    d = math.sqrt(u * u * inv_rx2 + v * v * inv_ry2)
                    if d <= r_in:
                        cov = 1.0
                    elif d >= r_out:
                        cov = 0.0
                    else:
                        cov = (r_out - d) / (r_out - r_in)
                    if cov > 0.0:
                        self._blend_pixel(y * w + x, cr, cg, cb, cov * alpha)

    def fill_soft_ellipse(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        color: tuple[int, int, int],
        alpha: float = 0.5,
        angle_deg: float = 0.0,
        power: float = 2.0,
        clip_spans: dict[int, list[tuple[int, int]]] | None = None,
    ) -> None:
        """Radial falloff ellipse for glows, soft shadows, blushes, and flour dust."""
        if rx <= 0.0 or ry <= 0.0 or alpha <= 0.0:
            return
        scx = cx * self.s
        scy = cy * self.s
        srx = rx * self.s
        sry = ry * self.s
        rad = math.radians(angle_deg)
        c = math.cos(rad)
        s = math.sin(rad)
        inv_rx2 = 1.0 / (srx * srx)
        inv_ry2 = 1.0 / (sry * sry)

        A = c * c * inv_rx2 + s * s * inv_ry2
        C_coef = s * s * inv_rx2 + c * c * inv_ry2
        B_coef = 2.0 * c * s * (inv_rx2 - inv_ry2)

        extent_y = math.hypot(srx * s, sry * c) + 1.0
        y0 = max(0, int(math.floor(scy - extent_y)))
        y1 = min(self.h - 1, int(math.ceil(scy + extent_y)))

        cr, cg, cb = color
        w = self.w
        r_buf = self.r
        g_buf = self.g
        b_buf = self.b

        for y in range(y0, y1 + 1):
            row_spans = clip_spans.get(y) if clip_spans is not None else [(0, w)]
            if not row_spans:
                continue
            dy = y + 0.5 - scy
            B = B_coef * dy
            C = C_coef * dy * dy
            disc = B * B - 4.0 * A * (C - 1.0)
            if disc <= 0.0:
                continue
            sd = math.sqrt(disc)
            xl = max(0, int(math.floor(scx + (-B - sd) / (2.0 * A))))
            xr = min(w, int(math.ceil(scx + (-B + sd) / (2.0 * A))))
            row_off = y * w
            for cx0, cx1 in row_spans:
                sx0 = xl if xl > cx0 else cx0
                sx1 = xr if xr < cx1 else cx1
                for x in range(sx0, sx1):
                    dx = x + 0.5 - scx
                    u = dx * c + dy * s
                    v = -dx * s + dy * c
                    d2 = u * u * inv_rx2 + v * v * inv_ry2
                    if d2 < 1.0:
                        t = 1.0 - d2
                        a = alpha * (t if power == 1.0 else (t * t if power == 2.0 else (t ** power)))
                        if a > 0.002:
                            idx = row_off + x
                            ia = 1.0 - a
                            r_buf[idx] = int(r_buf[idx] * ia + cr * a + 0.5)
                            g_buf[idx] = int(g_buf[idx] * ia + cg * a + 0.5)
                            b_buf[idx] = int(b_buf[idx] * ia + cb * a + 0.5)

    def fill_capsule(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        radius: float,
        color: tuple[int, int, int],
        alpha: float = 1.0,
        feather: float = 0.75,
        clip_spans: dict[int, list[tuple[int, int]]] | None = None,
    ) -> None:
        """Draw an anti-aliased line segment with semicircular endcaps."""
        sx0, sy0 = x0 * self.s, y0 * self.s
        sx1, sy1 = x1 * self.s, y1 * self.s
        sr = radius * self.s
        sf = feather * self.s
        r_out = sr + sf
        r_in = max(0.0, sr - sf)

        vx = sx1 - sx0
        vy = sy1 - sy0
        len2 = vx * vx + vy * vy
        if len2 < 1e-6:
            self.fill_ellipse(x0, y0, radius, radius, color, alpha=alpha, feather=feather, clip_spans=clip_spans)
            return

        bx0 = max(0, int(math.floor(min(sx0, sx1) - r_out - 1)))
        bx1 = min(self.w - 1, int(math.ceil(max(sx0, sx1) + r_out + 1)))
        by0 = max(0, int(math.floor(min(sy0, sy1) - r_out - 1)))
        by1 = min(self.h - 1, int(math.ceil(max(sy0, sy1) + r_out + 1)))

        inv_len2 = 1.0 / len2
        r_out2 = r_out * r_out
        cr, cg, cb = color
        w = self.w

        for y in range(by0, by1 + 1):
            row_spans = clip_spans.get(y) if clip_spans is not None else [(0, w)]
            if not row_spans:
                continue
            py = y + 0.5
            row_off = y * w
            for cx0, cx1 in row_spans:
                rx0 = bx0 if bx0 > cx0 else cx0
                rx1 = (bx1 + 1) if (bx1 + 1) < cx1 else cx1
                for x in range(rx0, rx1):
                    px = x + 0.5
                    t = ((px - sx0) * vx + (py - sy0) * vy) * inv_len2
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                    dx = px - (sx0 + t * vx)
                    dy = py - (sy0 + t * vy)
                    d2 = dx * dx + dy * dy
                    if d2 >= r_out2:
                        continue
                    d = math.sqrt(d2)
                    if d <= r_in:
                        cov = 1.0
                    else:
                        cov = (r_out - d) / (r_out - r_in)
                    self._blend_pixel(row_off + x, cr, cg, cb, cov * alpha)

    def stroke_curve(
        self,
        pts: list[tuple[float, float]],
        width: float,
        color: tuple[int, int, int],
        alpha: float = 1.0,
        clip_spans: dict[int, list[tuple[int, int]]] | None = None,
    ) -> None:
        rad = width * 0.5
        for i in range(len(pts) - 1):
            self.fill_capsule(
                pts[i][0],
                pts[i][1],
                pts[i + 1][0],
                pts[i + 1][1],
                rad,
                color,
                alpha=alpha,
                clip_spans=clip_spans,
            )

    def stroke_tapered_curve(
        self,
        pts: list[tuple[float, float]],
        w_start: float,
        w_mid: float,
        w_end: float,
        color: tuple[int, int, int],
        alpha: float = 1.0,
        clip_spans: dict[int, list[tuple[int, int]]] | None = None,
    ) -> None:
        n = len(pts)
        if n < 2:
            return
        for i in range(n - 1):
            t = (i + 0.5) / (n - 1)
            if t < 0.5:
                w = lerp(w_start, w_mid, t * 2.0)
            else:
                w = lerp(w_mid, w_end, (t - 0.5) * 2.0)
            self.fill_capsule(
                pts[i][0],
                pts[i][1],
                pts[i + 1][0],
                pts[i + 1][1],
                w * 0.5,
                color,
                alpha=alpha,
                clip_spans=clip_spans,
            )

    def draw_sparkle(
        self,
        cx: float,
        cy: float,
        r_outer: float,
        r_inner: float,
        color: tuple[int, int, int],
        angle_deg: float = 0.0,
        alpha: float = 1.0,
    ) -> None:
        pts: list[tuple[float, float]] = []
        base = math.radians(angle_deg)
        for i in range(8):
            a = base + i * math.pi * 0.25
            r = r_outer if i % 2 == 0 else r_inner
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        self.fill_poly(pts, color, alpha=alpha)

    def to_png_bytes(self) -> bytes:
        """Box-downsample 2x2 to 1024x1024 and encode an RGB PNG using stdlib zlib."""
        ow = OUTPUT_SIZE
        oh = OUTPUT_SIZE
        iw = self.w
        r_buf = self.r
        g_buf = self.g
        b_buf = self.b

        raw = bytearray()
        row_bytes = bytearray(1 + ow * 3)
        row_bytes[0] = 0

        for y in range(oh):
            y0 = y * 2 * iw
            y1 = y0 + iw
            r0 = r_buf[y0 : y0 + iw]
            r1 = r_buf[y1 : y1 + iw]
            g0 = g_buf[y0 : y0 + iw]
            g1 = g_buf[y1 : y1 + iw]
            b0 = b_buf[y0 : y0 + iw]
            b1 = b_buf[y1 : y1 + iw]

            row_bytes[1::3] = bytes(
                (a + b + c + d + 2) >> 2 for a, b, c, d in zip(r0[0::2], r0[1::2], r1[0::2], r1[1::2])
            )
            row_bytes[2::3] = bytes(
                (a + b + c + d + 2) >> 2 for a, b, c, d in zip(g0[0::2], g0[1::2], g1[0::2], g1[1::2])
            )
            row_bytes[3::3] = bytes(
                (a + b + c + d + 2) >> 2 for a, b, c, d in zip(b0[0::2], b0[1::2], b1[0::2], b1[1::2])
            )
            raw.extend(row_bytes)

        compressed = zlib.compress(bytes(raw), level=6)

        def chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", ow, oh, 8, 2, 0, 0, 0)
        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", compressed)
            + chunk(b"IEND", b"")
        )


def draw_background(cv: Canvas) -> None:
    # Rich warm apricot-amber kitchen wall so white chef hat, flour, and sparkles pop
    cv.fill_vgrad(0.0, 818.0, (248, 214, 162), (222, 168, 108))

    # Subtle sunlit window-light trapezoid streaming from upper left
    sun_beam = [
        (-40.0, -10.0),
        (340.0, -10.0),
        (960.0, 818.0),
        (230.0, 818.0),
    ]
    cv.fill_poly(sun_beam, (255, 244, 216), alpha=0.22)

    # Soft window-pane light projection high on the left wall
    pane_a = rounded_rect_points(136.0, 200.0, 90.0, 145.0, 16.0, angle_deg=-8.0)
    pane_b = rounded_rect_points(244.0, 214.0, 90.0, 145.0, 16.0, angle_deg=-8.0)
    cv.fill_poly(pane_a, (255, 249, 230), alpha=0.24)
    cv.fill_poly(pane_b, (255, 249, 230), alpha=0.18)

    # Soft warm radial spotlight behind the hero to make silhouette pop
    cv.fill_soft_ellipse(512.0, 470.0, 420.0, 390.0, (255, 242, 212), alpha=0.40, power=2.0)

    # Warm 3D honey-oak countertop surface + front lip + lower cabinet face
    cv.fill_vgrad(818.0, 862.0, (230, 172, 108), (212, 148, 86))
    cv.fill_vgrad(862.0, 882.0, (192, 126, 66), (168, 104, 48))
    cv.fill_vgrad(882.0, 1024.0, (148, 88, 42), (114, 64, 28))
    # Subtle counter top edge highlights
    cv.fill_vgrad(817.0, 821.0, (242, 194, 134), (230, 172, 108))
    cv.fill_vgrad(860.0, 864.0, (245, 196, 136), (192, 126, 66))

    # Contact shadows beneath robot's braced 3/4 stance
    cv.fill_soft_ellipse(534.0, 844.0, 158.0, 22.0, (104, 52, 20), alpha=0.48, power=2.0)
    cv.fill_soft_ellipse(462.0, 836.0, 48.0, 11.0, (78, 34, 10), alpha=0.44, power=1.8)
    cv.fill_soft_ellipse(602.0, 850.0, 50.0, 12.0, (78, 34, 10), alpha=0.48, power=1.8)


def draw_flour_handprint(
    cv: Canvas,
    cx: float,
    cy: float,
    angle_deg: float,
    clip_spans: dict[int, list[tuple[int, int]]],
) -> None:
    """Paint a crisp, unmistakable 3-fingered robot flour handprint on the belly."""
    flour = (254, 251, 246)
    soft_flour = (244, 239, 228)

    # Dusty outer halo
    cv.fill_soft_ellipse(cx, cy, 24.0, 20.0, soft_flour, alpha=0.58, angle_deg=angle_deg, power=1.3, clip_spans=clip_spans)
    # Palm print
    cv.fill_ellipse(cx, cy, 15.5, 13.0, flour, angle_deg=angle_deg, alpha=0.90, feather=2.4, clip_spans=clip_spans)

    # Three chubby robot fingers + thumb radiating cleanly
    fingers = [
        (-15.0, -17.0, 5.8, 10.2, angle_deg - 26.0),
        (-1.5, -21.5, 5.8, 11.0, angle_deg - 3.0),
        (12.5, -17.5, 5.5, 10.0, angle_deg + 18.0),
        (-20.5, -1.5, 5.2, 8.8, angle_deg - 60.0),
    ]
    rad = math.radians(angle_deg)
    ca = math.cos(rad)
    sa = math.sin(rad)
    for lx, ly, rx, ry, fa in fingers:
        fx = cx + lx * ca - ly * sa
        fy = cy + lx * sa + ly * ca
        cv.fill_soft_ellipse(fx, fy, rx + 3.0, ry + 3.0, soft_flour, alpha=0.45, angle_deg=fa, power=1.5, clip_spans=clip_spans)
        cv.fill_ellipse(fx, fy, rx, ry, flour, angle_deg=fa, alpha=0.92, feather=1.6, clip_spans=clip_spans)


def draw_robot(cv: Canvas) -> None:
    # Palette
    teal_base = (40, 166, 158)
    teal_dark = (22, 110, 108)
    teal_light = (108, 222, 212)
    joint_dark = (50, 68, 76)
    joint_rim = (92, 118, 128)
    copper = (218, 136, 70)
    copper_hi = (245, 182, 118)
    ivory = (255, 246, 228)
    ivory_shadow = (232, 212, 180)
    ink = (28, 40, 50)
    cheek_coral = (255, 112, 104)
    flour = (254, 251, 245)

    # --- 1. Short, sturdy braced legs & 3/4 feet (proud backward lean!) ---
    # Back-left leg (braced on tabletop)
    cv.fill_capsule(490.0, 740.0, 464.0, 814.0, 17.5, teal_dark)
    cv.fill_capsule(487.0, 740.0, 461.0, 814.0, 13.5, teal_base)
    cv.fill_ellipse(463.0, 808.0, 15.0, 10.0, joint_dark, angle_deg=-6.0)
    left_foot = catmull_rom(
        [(418.0, 832.0), (424.0, 808.0), (466.0, 804.0), (496.0, 816.0), (496.0, 834.0), (454.0, 836.0)],
        closed=True,
    )
    lf_spans = cv.fill_poly(left_foot, teal_base)
    cv.fill_soft_ellipse(476.0, 825.0, 26.0, 15.0, teal_dark, alpha=0.60, clip_spans=lf_spans)
    cv.fill_soft_ellipse(440.0, 812.0, 20.0, 9.0, teal_light, alpha=0.55, clip_spans=lf_spans)
    cv.fill_capsule(422.0, 833.0, 492.0, 833.0, 5.2, joint_dark)

    # Front-right leg (planted forward-right to brace the giant weight!)
    cv.fill_capsule(558.0, 740.0, 598.0, 824.0, 18.0, teal_dark)
    cv.fill_capsule(555.0, 740.0, 595.0, 824.0, 14.0, teal_base)
    cv.fill_ellipse(597.0, 818.0, 15.5, 10.5, joint_dark, angle_deg=10.0)
    right_foot = catmull_rom(
        [(562.0, 846.0), (566.0, 824.0), (600.0, 814.0), (642.0, 822.0), (646.0, 845.0), (606.0, 848.0)],
        closed=True,
    )
    rf_spans = cv.fill_poly(right_foot, teal_base)
    cv.fill_soft_ellipse(618.0, 838.0, 28.0, 16.0, teal_dark, alpha=0.65, clip_spans=rf_spans)
    cv.fill_soft_ellipse(586.0, 822.0, 20.0, 9.0, teal_light, alpha=0.45, clip_spans=rf_spans)
    cv.fill_capsule(566.0, 845.0, 642.0, 845.0, 5.5, joint_dark)

    # --- 2. Arms reaching up to hoist the giant loaf ---
    # Left arm (back-left shoulder -> bent elbow -> gripping loaf underside)
    cv.fill_capsule(424.0, 610.0, 358.0, 502.0, 16.5, teal_base)
    cv.fill_capsule(358.0, 502.0, 388.0, 372.0, 15.5, teal_base)
    cv.fill_capsule(429.0, 614.0, 363.0, 504.0, 8.5, teal_dark, alpha=0.45)
    cv.fill_capsule(351.0, 498.0, 381.0, 374.0, 6.0, teal_light, alpha=0.45)
    cv.fill_ellipse(386.0, 382.0, 17.0, 7.0, joint_dark, angle_deg=10.0)
    cv.fill_ellipse(358.0, 502.0, 18.0, 18.0, joint_dark)
    cv.fill_ellipse(356.0, 500.0, 11.0, 11.0, copper)
    cv.fill_ellipse(353.0, 497.0, 4.5, 4.5, copper_hi)
    cv.fill_soft_ellipse(372.0, 438.0, 17.0, 32.0, flour, alpha=0.62, angle_deg=12.0, power=1.6)

    # Right arm (chest shoulder -> bent elbow -> gripping loaf underside)
    cv.fill_capsule(570.0, 612.0, 648.0, 496.0, 16.5, teal_base)
    cv.fill_capsule(648.0, 496.0, 622.0, 362.0, 15.5, teal_base)
    cv.fill_capsule(654.0, 498.0, 629.0, 364.0, 8.0, teal_dark, alpha=0.45)
    cv.fill_capsule(640.0, 492.0, 614.0, 366.0, 5.5, teal_light, alpha=0.40)
    cv.fill_ellipse(622.0, 372.0, 17.0, 7.0, joint_dark, angle_deg=-10.0)
    cv.fill_ellipse(648.0, 496.0, 18.0, 18.0, joint_dark)
    cv.fill_ellipse(646.0, 494.0, 11.0, 11.0, copper)
    cv.fill_ellipse(643.0, 491.0, 4.5, 4.5, copper_hi)
    cv.fill_soft_ellipse(636.0, 428.0, 17.0, 32.0, flour, alpha=0.55, angle_deg=-12.0, power=1.6)

    # Shoulder caps
    cv.fill_ellipse(424.0, 610.0, 21.0, 21.0, joint_dark)
    cv.fill_ellipse(422.0, 608.0, 13.5, 13.5, copper)
    cv.fill_ellipse(572.0, 612.0, 21.0, 21.0, joint_dark)
    cv.fill_ellipse(570.0, 610.0, 13.5, 13.5, copper)

    # --- 3. Chubby Torso (chest puffed out forward-right, clear backward lean) ---
    torso_ctrl = [
        (434.0, 594.0),  # left shoulder leaned back-left
        (494.0, 582.0),  # neck base leaned back-left
        (560.0, 596.0),  # right shoulder
        (604.0, 662.0),  # puffed-out chest/belly forward-right!
        (602.0, 732.0),  # lower right belly pushed forward
        (534.0, 756.0),  # bottom center shifted right
        (456.0, 736.0),  # lower left hip
        (420.0, 664.0),  # back/left curve
    ]
    torso_pts = catmull_rom(torso_ctrl, closed=True, steps_per_seg=16)
    torso_spans = cv.fill_poly(torso_pts, teal_base)

    # Torso shading clipped inside silhouette
    cv.fill_soft_ellipse(576.0, 722.0, 95.0, 86.0, teal_dark, alpha=0.72, power=1.8, clip_spans=torso_spans)
    cv.fill_soft_ellipse(448.0, 632.0, 68.0, 62.0, teal_light, alpha=0.58, power=2.0, clip_spans=torso_spans)
    cv.fill_soft_ellipse(552.0, 650.0, 48.0, 38.0, (144, 235, 224), alpha=0.28, power=2.0, clip_spans=torso_spans)

    # Subtle rounded chest collar / bib trim
    collar_pts = catmull_rom(
        [(448.0, 598.0), (500.0, 618.0), (550.0, 602.0)],
        closed=False,
        steps_per_seg=14,
    )
    cv.stroke_curve(collar_pts, 4.0, teal_dark, alpha=0.55, clip_spans=torso_spans)

    # Small copper chest gauge/button on upper right
    cv.fill_ellipse(554.0, 640.0, 10.5, 10.5, joint_dark)
    cv.fill_ellipse(554.0, 640.0, 7.5, 7.5, copper)
    cv.fill_ellipse(551.5, 637.5, 2.8, 2.8, copper_hi)

    # Flour smudges on shoulders + crisp FLOUR HANDPRINT on puffed belly!
    cv.fill_soft_ellipse(438.0, 610.0, 26.0, 18.0, flour, alpha=0.60, power=1.8, clip_spans=torso_spans)
    cv.fill_soft_ellipse(556.0, 612.0, 24.0, 16.0, flour, alpha=0.45, power=1.8, clip_spans=torso_spans)
    draw_flour_handprint(cv, 504.0, 692.0, angle_deg=-12.0, clip_spans=torso_spans)

    # --- 4. Neck (angled up-right for chin-up pride!) ---
    cv.fill_capsule(492.0, 590.0, 488.0, 560.0, 19.5, joint_dark)
    cv.fill_capsule(488.0, 574.0, 491.0, 573.0, 21.5, joint_rim, alpha=0.65)

    # --- 5. Robot Head (chin tilted UP toward the giant loaf!) ---
    head_cx, head_cy = 488.0, 502.0
    head_ang = -14.0
    head_pts = rounded_rect_points(head_cx, head_cy, 158.0, 130.0, 56.0, angle_deg=head_ang)

    # Side dial/bolt knobs (mechanical robot ears)
    for side in (-1.0, 1.0):
        ex = head_cx + side * 81.0 * math.cos(math.radians(head_ang))
        ey = head_cy + side * 81.0 * math.sin(math.radians(head_ang))
        cv.fill_ellipse(ex, ey, 11.0, 15.0, joint_dark, angle_deg=head_ang)
        cv.fill_ellipse(ex, ey, 7.0, 10.0, copper, angle_deg=head_ang)

    head_spans = cv.fill_poly(head_pts, teal_base)
    cv.fill_soft_ellipse(head_cx + 38.0, head_cy + 44.0, 82.0, 62.0, teal_dark, alpha=0.68, angle_deg=head_ang, clip_spans=head_spans)
    cv.fill_soft_ellipse(head_cx - 38.0, head_cy - 38.0, 66.0, 46.0, teal_light, alpha=0.62, angle_deg=head_ang, clip_spans=head_spans)

    # Flour dusting on top-right & top-left of head dome
    cv.fill_soft_ellipse(head_cx - 24.0, head_cy - 54.0, 32.0, 16.0, flour, alpha=0.72, angle_deg=head_ang, power=1.5, clip_spans=head_spans)
    cv.fill_soft_ellipse(head_cx + 36.0, head_cy - 48.0, 26.0, 14.0, flour, alpha=0.62, angle_deg=head_ang, power=1.5, clip_spans=head_spans)

    # Warm cream-ivory faceplate inset
    face_cx, face_cy = 496.0, 500.0
    rim_pts = rounded_rect_points(face_cx, face_cy, 128.0, 96.0, 42.0, angle_deg=head_ang)
    cv.fill_poly(rim_pts, teal_dark, alpha=0.6)
    face_pts = rounded_rect_points(face_cx, face_cy, 122.0, 90.0, 39.0, angle_deg=head_ang)
    face_spans = cv.fill_poly(face_pts, ivory)
    cv.fill_soft_ellipse(face_cx + 22.0, face_cy + 28.0, 64.0, 42.0, ivory_shadow, alpha=0.52, angle_deg=head_ang, clip_spans=face_spans)

    # Big expressive eyes looking UP at the loaf with earnest pride!
    eye_positions = [(468.0, 483.0), (525.0, 472.0)]
    for ex, ey in eye_positions:
        cv.fill_ellipse(ex, ey + 1.5, 16.5, 18.0, (214, 194, 164), alpha=0.55)
        cv.fill_ellipse(ex, ey, 15.5, 17.0, (255, 255, 255))
        cv.fill_ellipse(ex + 0.5, ey - 2.0, 13.8, 14.8, ink)
        cv.fill_soft_ellipse(ex + 1.0, ey + 4.5, 9.5, 6.2, (56, 138, 146), alpha=0.62)
        cv.fill_ellipse(ex - 4.0, ey - 7.5, 5.0, 5.0, (255, 255, 255))
        cv.fill_ellipse(ex + 4.5, ey + 2.0, 2.2, 2.2, (255, 255, 255))
        brow_pts = catmull_rom(
            [(ex - 13.0, ey - 21.0), (ex - 1.0, ey - 26.0), (ex + 12.0, ey - 22.0)],
            closed=False,
            steps_per_seg=8,
        )
        cv.stroke_curve(brow_pts, 3.6, teal_dark)

    # Rosy cheek lights
    for cx_c, cy_c in ((450.0, 510.0), (546.0, 495.0)):
        cv.fill_soft_ellipse(cx_c, cy_c, 16.5, 12.0, cheek_coral, alpha=0.45, power=1.8)
        cv.fill_ellipse(cx_c, cy_c, 9.5, 6.8, cheek_coral, alpha=0.88, angle_deg=head_ang)
        cv.fill_ellipse(cx_c - 2.0, cy_c - 1.5, 3.2, 2.0, (255, 198, 188), alpha=0.75)

    # Sweeter, rounder determined smile
    smile_pts = catmull_rom(
        [(488.0, 510.0), (496.0, 516.5), (505.0, 515.5), (513.0, 505.0)],
        closed=False,
        steps_per_seg=10,
    )
    cv.stroke_curve(smile_pts, 3.6, ink)
    cv.fill_ellipse(487.5, 509.5, 2.1, 2.1, ink)
    cv.fill_ellipse(513.5, 504.5, 2.1, 2.1, ink)

    # --- 6. Askew Baker's Chef Hat perched SNUGLY on the head ---
    hat_cx, hat_cy = 452.0, 434.0
    hat_ang = -31.0
    cv.fill_soft_ellipse(456.0, 444.0, 38.0, 12.0, teal_dark, alpha=0.45, angle_deg=hat_ang, clip_spans=head_spans)

    lobe_defs = [
        (-23.0, -32.0, 24.0, 22.0),
        (23.0, -32.0, 23.0, 21.0),
        (0.0, -42.0, 30.0, 26.0),
        (0.0, -22.0, 34.0, 20.0),
    ]
    rad_h = math.radians(hat_ang)
    c_h, s_h = math.cos(rad_h), math.sin(rad_h)
    for lx, ly, rrx, rry in lobe_defs:
        wx = hat_cx + lx * c_h - ly * s_h
        wy = hat_cy + lx * s_h + ly * c_h
        cv.fill_ellipse(wx, wy, rrx, rry, (240, 231, 216), angle_deg=hat_ang)
        cv.fill_soft_ellipse(wx - 4.0, wy - 5.0, rrx * 0.84, rry * 0.84, (255, 253, 249), alpha=0.92, angle_deg=hat_ang, power=1.4)

    band_pts = rounded_rect_points(hat_cx, hat_cy, 72.0, 21.0, 8.0, angle_deg=hat_ang)
    band_spans = cv.fill_poly(band_pts, (250, 244, 234))
    cv.fill_soft_ellipse(hat_cx + 10.0, hat_cy + 8.0, 36.0, 12.0, (212, 198, 176), alpha=0.65, angle_deg=hat_ang, clip_spans=band_spans)
    for px in (-13.0, 0.0, 13.0):
        p0 = (hat_cx + px * c_h - (-11.0) * s_h, hat_cy + px * s_h + (-11.0) * c_h)
        p1 = (hat_cx + (px * 1.15) * c_h - (-30.0) * s_h, hat_cy + (px * 1.15) * s_h + (-30.0) * c_h)
        cv.fill_capsule(p0[0], p0[1], p1[0], p1[1], 1.6, (210, 196, 176), alpha=0.75)


def draw_lopsided_loaf(cv: Canvas) -> None:
    """Draw the comically oversized, lopsided sourdough boule held overhead."""
    crust_mid = (212, 126, 44)
    crust_gold = (244, 176, 86)
    crust_dark = (144, 68, 20)
    crust_deep = (102, 42, 12)
    crumb_cream = (255, 234, 178)
    crumb_gold = (232, 178, 96)
    flour = (254, 250, 242)

    # Plump, cohesive round sourdough boule that slumped heavily on the left
    # and ballooned wildly high on the right!
    loaf_ctrl = [
        (252.0, 304.0),  # left slumped cheek
        (264.0, 224.0),  # slumped shoulder
        (338.0, 186.0),  # slumped upper curve
        (414.0, 168.0),  # slight collapse dip before big dome
        (486.0, 98.0),   # steep rise into giant ballooned crown
        (606.0, 58.0),   # comical giant balloon peak!
        (728.0, 94.0),   # right upper dome
        (792.0, 196.0),  # broad right crust belly
        (772.0, 304.0),  # right lower turn
        (676.0, 348.0),  # right base (supported by right hand)
        (524.0, 356.0),  # plump center belly bottom
        (376.0, 354.0),  # left base (supported by left hand)
        (276.0, 346.0),  # slumped left underside
    ]
    loaf_pts = catmull_rom(loaf_ctrl, closed=True, steps_per_seg=18)
    loaf_spans = cv.fill_poly(loaf_pts, crust_mid)

    # Volumetric golden-brown baking gradient + deep toasted base
    cv.fill_soft_ellipse(615.0, 136.0, 215.0, 128.0, crust_gold, alpha=0.88, angle_deg=-8.0, power=1.6, clip_spans=loaf_spans)
    cv.fill_soft_ellipse(342.0, 246.0, 125.0, 82.0, (228, 152, 66), alpha=0.62, power=1.8, clip_spans=loaf_spans)
    # Toasted base & slumped crease fold shadow
    cv.fill_soft_ellipse(520.0, 360.0, 310.0, 86.0, crust_dark, alpha=0.84, power=1.6, clip_spans=loaf_spans)
    cv.fill_soft_ellipse(412.0, 196.0, 44.0, 38.0, crust_dark, alpha=0.40, angle_deg=-25.0, power=1.8, clip_spans=loaf_spans)
    cv.fill_soft_ellipse(762.0, 282.0, 90.0, 85.0, crust_dark, alpha=0.58, power=1.8, clip_spans=loaf_spans)

    # Warm sunlit top rim highlight on ballooned dome
    cv.fill_soft_ellipse(580.0, 74.0, 122.0, 36.0, (255, 214, 136), alpha=0.72, angle_deg=-14.0, power=2.0, clip_spans=loaf_spans)

    # Subtle baked crust blisters/speckles inside the loaf
    rng_b = random.Random(901)
    for _ in range(36):
        bx = rng_b.uniform(270.0, 770.0)
        by = rng_b.uniform(90.0, 335.0)
        br = rng_b.uniform(3.0, 7.5)
        col = crust_dark if rng_b.random() < 0.55 else crust_gold
        cv.fill_soft_ellipse(bx, by, br * 1.3, br * 0.9, col, alpha=0.22, power=1.6, clip_spans=loaf_spans)

    # Diagonal artisanal sourdough score slashes across the ballooned & slumped crusts!
    # 1. Big dramatic diagonal burst slash on the ballooned right dome
    slash1 = catmull_rom(
        [(508.0, 146.0), (574.0, 166.0), (638.0, 198.0), (694.0, 238.0)],
        closed=False,
        steps_per_seg=12,
    )
    ear1 = [(x + 6.0, y - 9.0) for x, y in slash1[3:-3]]
    cv.stroke_tapered_curve(ear1, 4.0, 11.0, 4.0, (124, 52, 16), alpha=0.78, clip_spans=loaf_spans)
    cv.stroke_tapered_curve(slash1, 5.0, 30.0, 5.0, crust_deep, alpha=0.86, clip_spans=loaf_spans)
    cv.stroke_tapered_curve(slash1, 2.5, 21.0, 2.5, crumb_gold, alpha=0.96, clip_spans=loaf_spans)
    slash1_hi = [(x - 2.0, y + 2.0) for x, y in slash1]
    cv.stroke_tapered_curve(slash1_hi, 1.5, 13.0, 1.5, crumb_cream, alpha=0.96, clip_spans=loaf_spans)

    # 2. Second parallel diagonal slash higher right
    slash2 = catmull_rom(
        [(606.0, 108.0), (668.0, 132.0), (726.0, 170.0)],
        closed=False,
        steps_per_seg=12,
    )
    cv.stroke_tapered_curve(slash2, 4.0, 22.0, 4.0, crust_deep, alpha=0.82, clip_spans=loaf_spans)
    cv.stroke_tapered_curve(slash2, 2.0, 14.5, 2.0, crumb_cream, alpha=0.94, clip_spans=loaf_spans)

    # 3. Third diagonal slash on the lower-left slumped lobe
    slash3 = catmull_rom(
        [(296.0, 238.0), (344.0, 256.0), (390.0, 282.0)],
        closed=False,
        steps_per_seg=10,
    )
    cv.stroke_tapered_curve(slash3, 3.0, 16.0, 3.0, crust_deep, alpha=0.78, clip_spans=loaf_spans)
    cv.stroke_tapered_curve(slash3, 1.5, 9.5, 1.5, crumb_cream, alpha=0.90, clip_spans=loaf_spans)

    # Artisanal white flour dusting patches over top of the crust
    cv.fill_soft_ellipse(618.0, 94.0, 98.0, 36.0, flour, alpha=0.55, angle_deg=-8.0, power=1.5, clip_spans=loaf_spans)
    cv.fill_soft_ellipse(716.0, 136.0, 62.0, 30.0, flour, alpha=0.42, angle_deg=22.0, power=1.7, clip_spans=loaf_spans)
    cv.fill_soft_ellipse(332.0, 212.0, 66.0, 26.0, flour, alpha=0.48, angle_deg=-14.0, power=1.7, clip_spans=loaf_spans)

    # Soft hand-squish shadows on bottom of loaf where robot hands support it
    cv.fill_soft_ellipse(386.0, 352.0, 30.0, 12.0, crust_deep, alpha=0.58, clip_spans=loaf_spans)
    cv.fill_soft_ellipse(622.0, 348.0, 30.0, 12.0, crust_deep, alpha=0.58, clip_spans=loaf_spans)

    # --- Robot hands gripping the loaf underside (palms cupping the crust!) ---
    teal_base = (40, 166, 158)
    teal_dark = (22, 110, 108)
    teal_light = (108, 222, 212)

    # Left gripping hand
    cv.fill_ellipse(388.0, 362.0, 22.0, 13.0, teal_base, angle_deg=-8.0)
    for dx, dy, ang in ((-13.0, -7.0, -16.0), (0.0, -10.0, 0.0), (13.0, -7.0, 16.0)):
        cv.fill_ellipse(388.0 + dx, 362.0 + dy, 6.2, 8.2, teal_base, angle_deg=ang)
        cv.fill_ellipse(388.0 + dx - 1.0, 362.0 + dy - 1.5, 3.0, 4.0, teal_light, alpha=0.55)
    cv.fill_soft_ellipse(388.0, 358.0, 17.0, 10.0, flour, alpha=0.55)
    cv.fill_soft_ellipse(392.0, 368.0, 14.0, 7.0, teal_dark, alpha=0.35)

    # Right gripping hand
    cv.fill_ellipse(622.0, 354.0, 22.0, 13.0, teal_base, angle_deg=8.0)
    for dx, dy, ang in ((-13.0, -7.0, -16.0), (0.0, -10.0, 0.0), (13.0, -7.0, 16.0)):
        cv.fill_ellipse(622.0 + dx, 354.0 + dy, 6.2, 8.2, teal_base, angle_deg=ang)
        cv.fill_ellipse(622.0 + dx - 1.0, 354.0 + dy - 1.5, 3.0, 4.0, teal_light, alpha=0.55)
    cv.fill_soft_ellipse(622.0, 350.0, 17.0, 10.0, flour, alpha=0.52)
    cv.fill_soft_ellipse(626.0, 360.0, 14.0, 7.0, teal_dark, alpha=0.35)


def draw_atmosphere(cv: Canvas) -> None:
    """Add minimal flour puffs, counter flour dust, and celebratory sparkles."""
    flour = (255, 252, 246)
    rng = random.Random(20261217)

    # Gentle flour puffs drifting near arms & shoulders
    puffs = [
        (308.0, 482.0, 34.0, 24.0, 0.44),
        (286.0, 462.0, 22.0, 17.0, 0.36),
        (696.0, 456.0, 36.0, 26.0, 0.42),
        (720.0, 478.0, 22.0, 17.0, 0.32),
        (386.0, 766.0, 30.0, 15.0, 0.38),
        (634.0, 782.0, 32.0, 15.0, 0.34),
    ]
    for px, py, rx, ry, a in puffs:
        cv.fill_soft_ellipse(px, py, rx, ry, flour, alpha=a, power=1.8)

    # Subtle flour sprinkle on countertop around braced feet
    for _ in range(44):
        fx = rng.uniform(360.0, 670.0)
        fy = rng.uniform(822.0, 856.0)
        fr = rng.uniform(1.5, 4.0)
        cv.fill_soft_ellipse(fx, fy, fr * 1.4, fr * 0.7, flour, alpha=rng.uniform(0.40, 0.80), power=1.5)

    # Floating flour motes around loaf & robot
    for _ in range(30):
        fx = rng.uniform(190.0, 840.0)
        fy = rng.uniform(120.0, 760.0)
        fr = rng.uniform(1.6, 3.6)
        cv.fill_soft_ellipse(fx, fy, fr, fr, flour, alpha=rng.uniform(0.32, 0.70), power=1.5)

    # Crisp 4-point sparkles celebrating the giant lopsided triumph
    sparkles = [
        (228.0, 162.0, 20.0, 5.5, 12.0, 0.94),
        (824.0, 114.0, 22.0, 6.2, -10.0, 0.95),
        (744.0, 382.0, 15.0, 4.4, 18.0, 0.88),
        (300.0, 404.0, 14.0, 4.0, -14.0, 0.85),
    ]
    for sx, sy, ro, ri, ang, a in sparkles:
        cv.fill_soft_ellipse(sx, sy, ro * 1.25, ro * 1.25, (255, 250, 232), alpha=0.42, power=2.0)
        cv.draw_sparkle(sx, sy, ro, ri, (255, 253, 248), angle_deg=ang, alpha=a)


def render_image() -> bytes:
    cv = Canvas()
    draw_background(cv)
    draw_robot(cv)
    draw_lopsided_loaf(cv)
    draw_atmosphere(cv)
    return cv.to_png_bytes()


def main() -> None:
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "entry.png")
    png_bytes = render_image()
    with open(out_path, "wb") as f:
        f.write(png_bytes)


if __name__ == "__main__":
    main()
