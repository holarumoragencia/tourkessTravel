"""Spot "Argelia y Túnez · De otro planeta" (Tourkess Travel), ~11 s.

Sigue la línea del spot de Patagonia (10 s):
  - Fundido desde negro al inicio.
  - Barrido diagonal con dos franjas cian / verde agua entre bloques.
  - Textos que entran con fundido + desenfoque.
  - Título serif de alto contraste espaciado (Playfair Display),
    fecha / frases / nombre en Domine Bold amarillo, bajadas en Montserrat espaciada.
  - Cierre oscurecido con logo, "Consultá con Favio por WhatsApp" en verde
    agua, teléfono grande y pie amarillo.

Uso: python3 render.py <dir_fotos> <dir_videos> <logo.png> <musica.mp4> <fonts_dir> <salida.mp4>
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1920, 1080, 30

FOTOS, VIDEOS, LOGO, MUSICA, FONTS, OUT = sys.argv[1:7]
FOTOS, VIDEOS, FONTS = Path(FOTOS), Path(VIDEOS), Path(FONTS)

V_CALLES = "523184b4-5433964-hd_1920_1080_25fps.mp4"
V_ARCOS = "afc6f76a-11995276_3840_2160_25fps.mp4"
V_SOMBRILLAS = "5025648c-10481166-hd_1920_1080_30fps.mp4"
V_PABLO = "535bdabf-WhatsApp_Video_2026-06-22_at_11.39.33_1.mp4"
V_SOMBRAS = "c8a562ce-WhatsApp_Video_2026-12-07_at_11.12.19.mp4"
V_CAMELLO = "7579dcb1-12068163-hd_1920_1080_30fps.mp4"

# Fondo detrás de Pablo (vertical)
PABLO_BG = "17.webp"

# Bloques: (id_texto, tipo, fuente, duración, parámetros)
#   foto: zoom (inicio, fin) y punto focal (x, y) en fracción de la imagen
BLOCKS = [
    ("titulo", "foto", "16.jpg", 1.8, {"z": (1.0, 1.12), "f": (0.55, 0.45)}),
    ("frase1", "foto", "20.jpg", 1.6, {"z": (1.0, 1.10), "f": (0.5, 0.35)}),
    ("frase2", "video", V_CAMELLO, 1.6, {"ss": 2.0}),
    ("fecha", "foto", "18.jpg", 1.5, {"z": (1.0, 1.10), "f": (0.45, 0.5)}),
    ("pablo", "pablo", V_PABLO, 1.9, {"ss": 152.5}),
    ("cierre", "foto", "19.webp", 2.9, {"z": (1.0, 1.10), "f": (0.6, 0.6)}),
]
WIPE = 0.32  # duración del barrido diagonal

starts, _t = [], 0.0
for _b in BLOCKS:
    starts.append(_t)
    _t += _b[3]
TOTAL = _t

CREAM = (250, 247, 238)
YELLOW = (252, 240, 112)
MINT = (110, 232, 180)

PLAYFAIR = "PlayfairDisplay%5Bwght%5D.ttf"
DOMINE = "Domine%5Bwght%5D.ttf"
SANS = "Montserrat%5Bwght%5D.ttf"


def font(name, size, wght):
    f = ImageFont.truetype(str(FONTS / name), size)
    f.set_variation_by_axes([wght])
    return f


def ease(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


def ease_io(x):
    x = max(0.0, min(1.0, x))
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


# ---------- fuentes de imagen ----------

def ff_frames(path, ss, dur, vf, extra_inputs=(), size=(W, H)):
    fw_, fh_ = size
    cmd = ["ffmpeg", "-v", "error", "-ss", str(ss), "-t", str(dur + 0.3), "-i", str(path)]
    for e in extra_inputs:
        cmd += ["-loop", "1", "-i", str(e)]
    cmd += ["-filter_complex", f"{vf},fps={FPS}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    last = None
    try:
        for _ in range(round(dur * FPS) + 2):
            buf = p.stdout.read(fw_ * fh_ * 3)
            if len(buf) == fw_ * fh_ * 3:
                last = np.frombuffer(buf, np.uint8).reshape(fh_, fw_, 3).astype(np.float32)
            yield last
    finally:
        p.kill()


PABLO_W = round(H * 9 / 16) // 2 * 2
PABLO_X = W - PABLO_W - 170


def photo_frames(name, dur, z, focus):
    """Ken Burns: zoom in lento y continuo hacia un punto focal."""
    src = Image.open(FOTOS / name).convert("RGB")
    iw, ih = src.size
    sc = max(W / iw, H / ih) * 1.25
    base = src.resize((round(iw * sc), round(ih * sc)), Image.LANCZOS)
    bw, bh = base.size
    n = round(dur * FPS) + 2
    for k in range(n):
        p = k / max(1, n - 1)
        zz = z[0] + (z[1] - z[0]) * p
        cw, ch = W * 1.25 / zz, H * 1.25 / zz
        # el centro se mueve del centro de la imagen hacia el punto focal
        cx = bw * (0.5 + (focus[0] - 0.5) * p * 0.6)
        cy = bh * (0.5 + (focus[1] - 0.5) * p * 0.6)
        cx = min(max(cx, cw / 2), bw - cw / 2)
        cy = min(max(cy, ch / 2), bh - ch / 2)
        box = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
        yield np.asarray(base.resize((W, H), Image.BICUBIC, box=box), dtype=np.float32)


def pablo_frames(src, dur, ss):
    """Pablo vertical a la derecha sobre la foto de fondo con zoom lento."""
    vf = f"[0:v]scale={PABLO_W}:{H}:flags=lanczos"
    fg = ff_frames(VIDEOS / src, ss, dur, vf, size=(PABLO_W, H))
    bg = photo_frames(PABLO_BG, dur, (1.0, 1.08), (0.5, 0.55))
    # sombra suave alrededor del recuadro
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).rectangle((PABLO_X, 0, PABLO_X + PABLO_W, H), fill=200)
    sh = (np.asarray(m.filter(ImageFilter.GaussianBlur(40)), np.float32) / 255.0)[..., None]
    for b, f in zip(bg, fg):
        b = b * 0.85 * (1 - sh * 0.8)
        if f is not None:
            b[:, PABLO_X:PABLO_X + PABLO_W] = f
        yield b


def block_frames(kind, src, dur, prm):
    if kind == "foto":
        return photo_frames(src, dur, prm["z"], prm["f"])
    if kind == "pablo":
        return pablo_frames(src, dur, prm["ss"])
    vf = f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}"
    return ff_frames(VIDEOS / src, prm["ss"], dur, vf)


# ---------- textos ----------

def layer(items, cx=W / 2):
    """items: [(texto, font, color, tracking_px, y_centro)] -> RGBA PIL con sombra suave."""
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for tx, f, col, tr, yc in items:
        widths = [d.textlength(ch, font=f) for ch in tx]
        x = cx - (sum(widths) + tr * (len(tx) - 1)) / 2
        asc, desc = f.getmetrics()
        y = yc - (asc + desc) / 2
        for ch, w in zip(tx, widths):
            d.text((x, y), ch, font=f, fill=col + (255,))
            x += w + tr
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh.putalpha(lay.split()[3].filter(ImageFilter.GaussianBlur(20)).point(lambda v: int(v * 0.85)))
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    out.alpha_composite(sh)
    out.alpha_composite(lay)
    return out


def build_texts():
    title = font(PLAYFAIR, 156, 500)
    sub = font(SANS, 48, 500)
    phrase = font(DOMINE, 88, 700)
    small = font(SANS, 46, 500)
    date = font(DOMINE, 116, 700)
    name = font(DOMINE, 96, 700)
    cy = H / 2
    T = {
        "titulo": layer([
            ("ARGELIA Y TÚNEZ", title, CREAM, 16, cy - 25),
            ("De otro planeta", sub, CREAM, 6, cy + 100)]),
        "frase1": layer([
            ("Lejos del turismo masivo,", small, CREAM, 5, cy - 80),
            ("una Argelia por descubrir", phrase, YELLOW, 1, cy + 20)]),
        "frase2": layer([
            ("Donde el Sahara revela", small, CREAM, 5, cy - 80),
            ("sus secretos mejor guardados", phrase, YELLOW, 1, cy + 20)]),
        "fecha": layer([
            ("Salida grupal", small, CREAM, 5, cy - 110),
            ("11 de marzo 2027", date, YELLOW, 1, cy),
            ("14 noches · Argelia y Túnez", small, CREAM, 5, cy + 112)]),
        "pablo": layer([
            ("Viví una experiencia cultural", small, CREAM, 4, cy - 125),
            ("extraordinaria junto a", small, CREAM, 4, cy - 62),
            ("Pablo Sigismondi", name, YELLOW, 1, cy + 40)], cx=PABLO_X / 2),
    }
    lg = Image.open(LOGO).convert("RGBA")
    lw = 600
    lg = lg.resize((lw, round(lg.height * lw / lg.width)), Image.LANCZOS)
    logo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    logo.alpha_composite(lg, ((W - lw) // 2, 160))
    cierre = [
        logo,
        layer([("Consultá con Favio por WhatsApp", small, MINT, 4, 565)]),
        layer([("+54 9 3512 07-4454", font(PLAYFAIR, 140, 500), CREAM, 4, 690)]),
        layer([("Argelia y Túnez · Salida grupal 11 mar 2027", small, YELLOW, 4, 835)]),
    ]
    return T, cierre


def prep(img):
    arr = np.asarray(img, dtype=np.float32) / 255.0
    blur = np.asarray(img.filter(ImageFilter.GaussianBlur(10)), dtype=np.float32) / 255.0
    return arr, blur


def comp_text(frame, pair, a):
    """Entrada con fundido + desenfoque que se enfoca."""
    if a <= 0:
        return frame
    arr, blur = pair
    k = ease(a)
    L = blur * (1 - k) + arr * k
    al = L[..., 3:4] * k
    return frame * (1 - al) + L[..., :3] * 255 * al


# ---------- transición ----------

# Oscurecido general + viñeta central suave para que los textos se lean sobre fondos claros
_gy, _gx = np.mgrid[0:H, 0:W].astype(np.float32)
_r = np.sqrt(((_gx - W / 2) / (W * 0.42)) ** 2 + ((_gy - H / 2) / (H * 0.30)) ** 2)
GRADE = (0.80 - 0.16 * np.exp(-_r ** 2))[..., None].astype(np.float32)

_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
DIAG = _xx + (H - _yy) * 0.9  # avanza de abajo-izquierda a arriba-derecha
DIAG /= DIAG.max()
C_MINT = np.array([120, 240, 190], np.float32)
C_CYAN = np.array([30, 185, 235], np.float32)


def wipe_edge(p):
    return -0.08 + 1.16 * ease_io(p)


def wipe(prev, nxt, p):
    edge = wipe_edge(p)
    out = np.where((DIAG < edge)[..., None], nxt, prev)
    for off, wdt, col in ((0.0, 0.018, C_MINT), (0.026, 0.014, C_CYAN)):
        band = ((DIAG < edge - off) & (DIAG > edge - off - wdt))[..., None]
        out = np.where(band, col, out)
    return out


def main():
    T, cierre = build_texts()
    T = {k: prep(v) for k, v in T.items()}
    cierre = [prep(c) for c in cierre]

    enc = subprocess.Popen([
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", MUSICA,
        "-filter_complex",
        f"[1:a]apad,atrim=0:{TOTAL:.2f},afade=t=out:st={TOTAL - 1.5:.2f}:d=1.5[a]",
        "-map", "0:v", "-map", "[a]",
        "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)

    gens, last = {}, {}

    def frame_of(i):
        if i not in gens:
            kind, src, dur, prm = BLOCKS[i][1:]
            gens[i] = block_frames(kind, src, dur + WIPE, prm)
        fr = next(gens[i], None)
        if fr is not None:
            last[i] = fr
        return last[i]

    for fi in range(round(TOTAL * FPS)):
        t = fi / FPS
        i = max(k for k, s in enumerate(starts) if s <= t + 1e-6)
        lt = t - starts[i]
        dur = BLOCKS[i][3]
        tid = BLOCKS[i][0]
        img = frame_of(i) * GRADE

        if tid == "cierre":
            img = img * (1 - 0.55 * ease(lt / 0.4))
            for j, c in enumerate(cierre):
                img = comp_text(img, c, (lt - 0.15 - 0.22 * j) / 0.45)
        else:
            img = comp_text(img, T[tid], (lt - 0.12) / 0.4)

        # barrido al bloque siguiente en el final de este (el texto sale con la imagen)
        if i + 1 < len(BLOCKS) and lt > dur - WIPE:
            nxt = frame_of(i + 1)
            img = wipe(img, nxt, (lt - (dur - WIPE)) / WIPE)

        if i == 0:
            img = img * ease(t / 0.5)
        if t > TOTAL - 0.5:
            img = img * (1 - ease((t - (TOTAL - 0.5)) / 0.5))
        enc.stdin.write(np.clip(img, 0, 255).astype(np.uint8).tobytes())
        for k in [k for k in gens if k < i]:
            gens.pop(k).close()
    enc.stdin.close()
    enc.wait()
    print(f"OK {OUT} {TOTAL:.2f}s")


if __name__ == "__main__":
    main()
