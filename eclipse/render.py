"""Spot 10 s - Eclipse anular de Sol y Somuncura (Tourkess Travel).

Misma estructura que el spot de Argelia y Tunez: titulo, frase, fecha,
Pablo Sigismondi y cierre con logo + WhatsApp, con barridos diagonales
celeste/menta entre escenas.

Escenas 1-4 usan los clips de clips/ (no versionados, ver CLIPS); el cierre
usa la placa limpia (sin textos, ver limpiar_placa.py). draw_eclipse queda
disponible para dibujar un anillo sobre la placa si hace falta.

Uso: python3 render.py [salida.mp4]
"""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).parent
W, H, FPS, DUR = 1920, 1080, 30, 10.0
PW, PH = 1080, 1350          # coordenadas de la placa
UP = 2                        # placa ampliada para encuadres cerrados
ECL = (617.0, 312.0)          # centro del eclipse en la placa
R_SUN, R_MOON = 70.0, 60.5

YELLOW = (250, 239, 112)
MINT_TXT = (111, 211, 168)
BLUE = (30, 178, 232)
MINT = (118, 237, 188)
GAP = (6, 40, 48)
WHITE = (255, 255, 255)

F = HERE / "fonts"
PLAY4 = F / "playfair-display-latin-400-normal.woff"
PLAY6 = F / "playfair-display-latin-600-normal.woff"
MONT5 = F / "montserrat-latin-500-normal.woff"


# ---------------------------------------------------------------- utilidades
def clamp01(x):
    return max(0.0, min(1.0, x))


def prog(t, a, d):
    return clamp01((t - a) / d)


def ease_out(t):
    return 1 - (1 - t) ** 3


def ease_io(t):
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def lerp(a, b, t):
    return a + (b - a) * t


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- texto
def text_layer(txt, font_path, size, color, track=0.0):
    font = ImageFont.truetype(str(font_path), size)
    sp = size * track
    widths = [font.getlength(c) for c in txt]
    tw = int(sum(widths) + sp * (len(txt) - 1)) + 4
    asc, desc = font.getmetrics()
    pad = 30
    img = Image.new("RGBA", (tw + 2 * pad, asc + desc + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    x = pad
    for c, w in zip(txt, widths):
        d.text((x, pad), c, font=font, fill=color + (255,))
        x += w + sp
    # sombra suave como en el spot de referencia
    a = np.array(img)[..., 3]
    sh = Image.fromarray(a).filter(ImageFilter.GaussianBlur(size * 0.12))
    sh = np.array(sh).astype(np.float32) * 0.55
    shadow = np.zeros_like(np.array(img))
    shadow[..., 3] = sh.clip(0, 255).astype(np.uint8)
    out = Image.fromarray(shadow)
    out = out.transform(out.size, Image.AFFINE, (1, 0, -2, 0, 1, -3))
    out.alpha_composite(img)
    return out


def put_text(canvas, layer, cy, opacity, rise=0.0):
    if opacity <= 0.001:
        return
    x = (W - layer.width) // 2
    y = int(round(cy - layer.height / 2 + rise))
    if opacity < 1:
        a = np.array(layer)
        a[..., 3] = (a[..., 3].astype(np.float32) * opacity).astype(np.uint8)
        layer = Image.fromarray(a)
    canvas.alpha_composite(layer, (x, y))


def text_in(t, start, dur=0.55):
    p = ease_out(prog(t, start, dur))
    return p, (1 - p) * 16


# ---------------------------------------------------------------- fondo
PLATE = Image.open(HERE / "assets" / "placa_limpia.png").convert("RGB")
PLATE = PLATE.resize((PW * UP, PH * UP), Image.LANCZOS).filter(
    ImageFilter.UnsharpMask(radius=2, percent=60, threshold=2))


def camera(cx, cy, w):
    """Devuelve (x0, y0, k) para un encuadre de ancho w (en px de placa)."""
    h = w * H / W
    x0 = min(max(cx - w / 2, 0), PW - w)
    y0 = min(max(cy - h / 2, 0), PH - h)
    return x0, y0, W / w


def shot(cam):
    x0, y0, k = cam
    w, h = W / k, H / k
    box = (x0 * UP, y0 * UP, (x0 + w) * UP, (y0 + h) * UP)
    img = PLATE.transform((W, H), Image.EXTENT, box, resample=Image.BICUBIC)
    return np.array(img).astype(np.float32)


def draw_eclipse(arr, cam, moon_off, ring_boost=0.0):
    """Sol + corona + luna, dibujados en coordenadas de salida."""
    x0, y0, k = cam
    ex, ey = (ECL[0] - x0) * k, (ECL[1] - y0) * k
    rs, rm = R_SUN * k, R_MOON * k
    reach = rs * 7
    xa, xb = int(max(0, ex - reach)), int(min(W, ex + reach))
    ya, yb = int(max(0, ey - reach)), int(min(H, ey + reach))
    if xa >= xb or ya >= yb:
        return
    ys, xs = np.mgrid[ya:yb, xa:xb].astype(np.float32)
    r = np.hypot(xs - ex, ys - ey)
    mx, my = ex + moon_off[0] * k, ey + moon_off[1] * k
    rmn = np.hypot(xs - mx, ys - my)
    reg = arr[ya:yb, xa:xb]

    # corona / resplandor (aditivo)
    out = np.clip(r - rs, 0, None) / rs
    glow = 0.95 * np.exp(-out / 0.22) + 0.45 * np.exp(-(out / 1.4) ** 2) + 0.16 * np.exp(-out / 3.5)
    glow *= (1 + ring_boost) * smooth(rs * 0.6, rs * 1.02, r + (r < rs) * 0)
    gcol = np.array([255, 160, 60], np.float32)
    reg += glow[..., None] * gcol * 0.75

    # disco solar con oscurecimiento de borde
    disc = smooth(rs + 1.0, rs - 1.0, r)
    mu = np.sqrt(np.clip(1 - (r / rs) ** 2, 0, 1))
    core = np.array([255, 248, 205], np.float32)
    limb = np.array([255, 196, 80], np.float32)
    scol = limb + (core - limb) * (mu ** 0.5)[..., None]
    reg[:] = reg * (1 - disc[..., None]) + scol * disc[..., None]

    # luna
    moon = smooth(rm + 1.0, rm - 1.0, rmn)
    rim = np.exp(-np.abs(rmn - rm) / (0.04 * rm)) * 0.25 * moon
    mcol = np.array([22, 13, 10], np.float32)
    reg[:] = reg * (1 - moon[..., None]) + mcol * moon[..., None]
    reg += rim[..., None] * np.array([255, 150, 70], np.float32)
    # brillo del anillo (bloom sobre el borde visible del sol)
    ring = disc * (1 - moon)
    bloom = np.exp(-np.clip(rmn - rm, 0, None) / (0.12 * rs)) * smooth(rm * 0.9, rm, rmn)
    reg += (bloom * (0.55 + ring_boost))[..., None] * np.array([255, 200, 110], np.float32) * (1 - moon[..., None])


def blur_arr(arr, r):
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r))
    return np.array(img).astype(np.float32)


def vignette():
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.hypot((xs - W / 2) / (W / 2), (ys - H / 2) / (H / 2))
    return (1 - 0.35 * np.clip(d - 0.45, 0, 1) ** 1.5)[..., None]


VIG = vignette()


def scrim(cy, half, strength):
    """Banda oscura horizontal suave detras de los textos."""
    ys = np.arange(H, dtype=np.float32)
    m = np.exp(-((ys - cy) / half) ** 2) * strength
    return (1 - m)[:, None, None]


# ---------------------------------------------------------------- escenas
T1, T2, T3, T4 = 2.10, 4.00, 5.90, 7.60   # cortes (centro del barrido)
WIPE = 0.46

TXT = {}


def build_text():
    TXT["title"] = text_layer("ECLIPSE ANULAR", PLAY4, 140, WHITE, 0.07)
    TXT["sub"] = text_layer("de Sol y Somuncurá", MONT5, 40, WHITE, 0.10)
    TXT["s2a"] = text_layer("Desde la playa de Sierra Grande, Río Negro,", MONT5, 38, WHITE, 0.06)
    TXT["s2b"] = text_layer("el anillo de fuego sobre el mar", PLAY6, 86, YELLOW, 0.0)
    TXT["s3a"] = text_layer("Salida grupal", MONT5, 38, WHITE, 0.08)
    TXT["s3b"] = text_layer("4 de febrero 2027", PLAY6, 92, YELLOW, 0.0)
    TXT["s3c"] = text_layer("7 noches · Costa patagónica y Meseta de Somuncurá", MONT5, 36, WHITE, 0.06)
    TXT["s4a"] = text_layer("Viví el eclipse en grupo, acompañados por", MONT5, 38, WHITE, 0.06)
    TXT["s4b"] = text_layer("Pablo Sigismondi", PLAY6, 96, YELLOW, 0.0)
    TXT["c1"] = text_layer("Consultá con Favio por WhatsApp", MONT5, 40, MINT_TXT, 0.10)
    TXT["c2"] = text_layer("+54 9 3512 07-4454", PLAY4, 84, WHITE, 0.02)
    TXT["c3"] = text_layer("Eclipse anular · Salida grupal 4 feb 2027", MONT5, 30, YELLOW, 0.06)
    logo = Image.open(HERE.parent / "motion" / "assets" / "logo_tourkess.png").convert("RGBA")
    lw = 620
    TXT["logo"] = logo.resize((lw, round(logo.height * lw / logo.width)), Image.LANCZOS)


# ---------------------------------------------------------------- clips
# (archivo, inicio en s, velocidad, filtro de encuadre a 1920x1080)
CLIPS = {
    "tele": ("telescopio_parcial.mp4", 2.0, 8.5, "scale=1920:1080"),
    "playa": ("playa_patagonica.mp4", 56.0, 1.0, "scale=1920:1080"),
    "anillo": ("anillo_publico_vertical.mp4", 13.0, 1.0, "crop=1080:608:0:600,scale=1920:1080"),
    "gente": ("anillo_publico_vertical.mp4", 0.5, 1.0, "crop=1080:608:0:640,scale=1920:1080"),
}
CLIP_FRAMES = 80


def extract_clips():
    for key, (name, ss, speed, vf) in CLIPS.items():
        d = HERE / f"frames_clip_{key}"
        if d.exists() and len(list(d.glob("*.png"))) >= CLIP_FRAMES:
            continue
        d.mkdir(exist_ok=True)
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-ss", str(ss), "-i", str(HERE / "clips" / name),
            "-vf", f"setpts=PTS/{speed},fps={FPS},{vf}", "-frames:v", str(CLIP_FRAMES),
            str(d / "%03d.png")], check=True)


def clip(key, t_local, zoom=1.0, dy=0.0):
    i = int(np.clip(round(t_local * FPS), 0, CLIP_FRAMES - 1)) + 1
    img = Image.open(HERE / f"frames_clip_{key}" / f"{i:03d}.png").convert("RGB")
    if zoom != 1.0 or dy:
        w, h = W / zoom, H / zoom
        x0, y0 = (W - w) / 2, (H - h) / 2 - dy / zoom
        img = img.transform((W, H), Image.EXTENT, (x0, y0, x0 + w, y0 + h), resample=Image.BICUBIC)
    return np.array(img).astype(np.float32)


def finish(arr):
    return Image.fromarray(np.clip(arr * VIG, 0, 255).astype(np.uint8)).convert("RGBA")


def sun_track(arr, target=(W / 2, 235)):
    """Recentra el sol del telescopio (el original se desplaza en cuadro)."""
    lum = arr.mean(-1)
    ys, xs = np.nonzero(lum > 120)
    if len(xs) == 0:
        return arr
    # centro del disco completo: bbox del area iluminada
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    r = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2
    cy = ys.max() - r          # la mordida esta arriba: usar el borde inferior
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    k = 0.62
    w, h = W / k, H / k
    x0, y0 = cx - target[0] / k, cy - target[1] / k
    img = img.transform((W, H), Image.EXTENT, (x0, y0, x0 + w, y0 + h),
                        resample=Image.BICUBIC, fillcolor=(0, 0, 0))
    return np.array(img).astype(np.float32)


def block(img, t, start, lines):
    """Bloque de textos centrado; lines = [(clave, cy, retardo)]."""
    for key, cy, d in lines:
        o, dy = text_in(t, start + d, 0.6)
        put_text(img, TXT[key], cy, o, dy)


def scene1(t):
    # time-lapse por telescopio: la luna va cubriendo el sol
    arr = sun_track(clip("tele", t))
    img = finish(arr)
    block(img, t, 0.3, [("title", 575, 0.0), ("sub", 700, 0.35)])
    return img


def scene2(t):
    s = T1 - WIPE / 2
    arr = clip("playa", t - s, zoom=lerp(1.04, 1.10, prog(t, s, T2 - s + WIPE))) * scrim(530, 190, 0.6)
    img = finish(arr)
    block(img, t, T1 + 0.05, [("s2a", 478, 0.0), ("s2b", 575, 0.2)])
    return img


def scene3(t):
    s = T2 - WIPE / 2
    arr = clip("anillo", t - s, zoom=lerp(1.0, 1.05, prog(t, s, T3 - s + WIPE))) * scrim(560, 260, 0.42)
    img = finish(arr)
    block(img, t, T2 + 0.05, [("s3a", 465, 0.0), ("s3b", 560, 0.15), ("s3c", 660, 0.3)])
    return img


def scene4(t):
    s = T3 - WIPE / 2
    arr = clip("gente", t - s, zoom=lerp(1.0, 1.05, prog(t, s, T4 - s + WIPE))) * scrim(540, 200, 0.62)
    img = finish(arr)
    block(img, t, T3 + 0.05, [("s4a", 488, 0.0), ("s4b", 585, 0.2)])
    return img


def scene5(t):
    p = ease_io(prog(t, T4 - WIPE, DUR - T4 + WIPE))
    cam = camera(540, 640, lerp(1080, 1010, p))
    arr = shot(cam) * 0.42
    img = Image.fromarray(np.clip(arr * VIG, 0, 255).astype(np.uint8)).convert("RGBA")
    o, dy = text_in(t, T4 + 0.25, 0.8)
    logo = TXT["logo"]
    if o > 0:
        a = np.array(logo)
        a[..., 3] = (a[..., 3].astype(np.float32) * o).astype(np.uint8)
        img.alpha_composite(Image.fromarray(a), ((W - logo.width) // 2, int(150 + dy)))
    o, dy = text_in(t, T4 + 0.7)
    put_text(img, TXT["c1"], 600, o, dy)
    o, dy = text_in(t, T4 + 0.85)
    put_text(img, TXT["c2"], 700, o, dy)
    o, dy = text_in(t, T4 + 1.0)
    put_text(img, TXT["c3"], 790, o, dy)
    return img


SCENES = [(0.0, T1, scene1), (T1, T2, scene2), (T2, T3, scene3), (T3, T4, scene4), (T4, DUR, scene5)]

# barrido diagonal: nuevo | celeste | hueco | menta | viejo
SLOPE = 0.76
YS, XS = np.mgrid[0:H, 0:W].astype(np.float32)
U0 = XS - SLOPE * YS


def wipe(old, new, p):
    c = lerp(-SLOPE * H - 140, W + 20, p)
    u = U0 - c
    o = np.array(old.convert("RGB"), np.float32)
    n = np.array(new.convert("RGB"), np.float32)
    a = 1.2
    m_new = smooth(a, -a, u)
    m_blue = smooth(-a, a, u) * smooth(36 + a, 36 - a, u)
    m_gap = smooth(36 - a, 36 + a, u) * smooth(52 + a, 52 - a, u)
    m_mint = smooth(52 - a, 52 + a, u) * smooth(98 + a, 98 - a, u)
    m_old = smooth(98 - a, 98 + a, u)
    out = (n * m_new[..., None] + np.array(BLUE, np.float32) * m_blue[..., None]
           + np.array(GAP, np.float32) * m_gap[..., None]
           + np.array(MINT, np.float32) * m_mint[..., None] + o * m_old[..., None])
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def frame(t):
    for i, (a, b, fn) in enumerate(SCENES):
        if a <= t < b or i == len(SCENES) - 1:
            break
    img = fn(t)
    # barrido de entrada a la escena i (si estamos cerca del corte)
    if i > 0 and t < a + WIPE / 2:
        prev = SCENES[i - 1][2](t)
        img = wipe(prev, img, ease_io(clamp01((t - (a - WIPE / 2)) / WIPE)))
    elif i < len(SCENES) - 1 and t >= b - WIPE / 2:
        nxt = SCENES[i + 1][2](t)
        img = wipe(img, nxt, ease_io(clamp01((t - (b - WIPE / 2)) / WIPE)))
    img = img.convert("RGB")
    # fundido desde negro y a negro
    f = min(ease_out(prog(t, 0, 0.45)), 1 - ease_io(prog(t, DUR - 0.5, 0.5)))
    if f < 1:
        img = Image.fromarray((np.array(img, np.float32) * f).astype(np.uint8))
    return img


def main(out):
    build_text()
    extract_clips()
    frames = HERE / "frames_horizontal"
    frames.mkdir(exist_ok=True)
    n = int(DUR * FPS)
    only = [int(x) for x in sys.argv[2:]]
    for f in (only or range(n)):
        frame(f / FPS).save(frames / f"{f:04d}.png")
    if only:
        return
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-framerate", str(FPS), "-i", str(frames / "%04d.png"),
        "-i", str(HERE / "assets" / "musica_spot.m4a"),
        "-map", "0:v", "-map", "1:a", "-t", str(DUR),
        "-af", f"afade=t=out:st={DUR - 1.2}:d=1.2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out),
    ], check=True)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "export" / "eclipse_somuncura_horizontal.mp4")
