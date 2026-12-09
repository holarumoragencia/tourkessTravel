"""Spot "Argelia y Túnez · De otro planeta" (Tourkess Travel).

Formato y ritmo tomados del spot de Patagonia: tomas con fundido cruzado,
textos serif centrados que aparecen con un leve ascenso y cierre con logo y
WhatsApp.

Uso: python3 render.py <dir_fotos> <dir_videos> <logo.png> <musica.mp4> <fonts_dir> <salida.mp4>
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1920, 1080, 30
XF = 0.6  # duración del fundido cruzado entre tomas

FOTOS, VIDEOS, LOGO, MUSICA, FONTS, OUT = sys.argv[1:7]
FOTOS, VIDEOS, FONTS = Path(FOTOS), Path(VIDEOS), Path(FONTS)

V_CALLES = "523184b4-5433964-hd_1920_1080_25fps.mp4"
V_ARCOS = "afc6f76a-11995276_3840_2160_25fps.mp4"
V_SOMBRILLAS = "5025648c-10481166-hd_1920_1080_30fps.mp4"
V_PABLO = "535bdabf-WhatsApp_Video_2026-06-22_at_11.39.33_1.mp4"
V_SOMBRAS = "c8a562ce-WhatsApp_Video_2026-12-07_at_11.12.19.mp4"

# (tipo, fuente, duración, parámetros)
SHOTS = [
    ("foto", "11.jpg", 3.4, {"z": (1.0, 1.10), "pan": (0.0, -0.02)}),
    ("foto", "12.jpg", 3.0, {"z": (1.12, 1.02), "pan": (0.0, 0.0)}),
    ("video", V_SOMBRAS, 2.0, {"ss": 2.0}),
    ("video", V_CALLES, 2.2, {"ss": 6.0}),
    ("video", V_ARCOS, 2.2, {"ss": 13.0}),
    ("foto", "10.jpg", 2.6, {"z": (1.0, 1.08), "pan": (0.0, 0.0)}),
    ("foto", "14.jpg", 2.8, {"z": (1.10, 1.0), "pan": (0.0, 0.02)}),
    ("pablo", V_PABLO, 3.0, {"ss": 152.5}),
    ("foto", "13.jpg", 2.8, {"z": (1.0, 1.08), "pan": (0.0, 0.0)}),
    ("foto", "4.jpg", 2.2, {"z": (1.06, 1.0), "pan": (0.0, 0.0)}),
    ("cierre", V_SOMBRILLAS, 4.6, {"ss": 1.5}),
]

starts = []
t = 0.0
for i, s in enumerate(SHOTS):
    starts.append(t)
    t += s[2] - (XF if i < len(SHOTS) - 1 else 0)
TOTAL = t

GOLD = (246, 226, 120)
CREAM = (248, 244, 234)


def font(name, size, wght):
    f = ImageFont.truetype(str(FONTS / name), size)
    try:
        f.set_variation_by_axes([wght])
    except Exception:
        pass
    return f


SERIF = "PlayfairDisplay%5Bwght%5D.ttf"
SERIF_I = "PlayfairDisplay-Italic%5Bwght%5D.ttf"
SANS = "Montserrat%5Bwght%5D.ttf"


def ease(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


# ---------- fuentes de imagen ----------

def cover(img, w, h):
    iw, ih = img.size
    s = max(w / iw, h / ih)
    img = img.resize((round(iw * s), round(ih * s)), Image.LANCZOS)
    x, y = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((x, y, x + w, y + h))


def photo_frames(name, dur, z, pan):
    src = Image.open(FOTOS / name).convert("RGB")
    # base al doble para que el zoom no se vea escalonado
    base = cover(src, int(W * 1.2), int(H * 1.2))
    n = round(dur * FPS)
    for k in range(n):
        p = k / max(1, n - 1)
        zz = z[0] + (z[1] - z[0]) * p
        cw, ch = W * 1.2 / zz, H * 1.2 / zz
        cx = base.width / 2 + pan[0] * base.width * p
        cy = base.height / 2 + pan[1] * base.height * p
        cx = min(max(cx, cw / 2), base.width - cw / 2)
        cy = min(max(cy, ch / 2), base.height - ch / 2)
        box = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
        yield np.asarray(base.resize((W, H), Image.BICUBIC, box=box), dtype=np.float32)


def ff_frames(path, ss, dur, vf):
    cmd = ["ffmpeg", "-v", "error", "-ss", str(ss), "-t", str(dur + 0.2), "-i", str(path),
           "-vf", f"{vf},fps={FPS}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = round(dur * FPS)
    last = None
    for _ in range(n):
        buf = p.stdout.read(W * H * 3)
        if len(buf) == W * H * 3:
            last = np.frombuffer(buf, np.uint8).reshape(H, W, 3).astype(np.float32)
        yield last
    p.kill()


def video_frames(name, dur, ss):
    vf = f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},eq=saturation=1.05"
    return ff_frames(VIDEOS / name, ss, dur, vf)


def pablo_frames(name, dur, ss):
    # Video vertical: fondo desenfocado + figura a la derecha, texto a la izquierda.
    fw = round(H * 9 / 16) // 2 * 2
    vf = (f"split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
          f"boxblur=30:3,eq=brightness=-0.12[bg];[b]scale=-2:{H}:flags=lanczos[fg];"
          f"[bg][fg]overlay=x={W - fw - 150}:y=0")
    return ff_frames(VIDEOS / name, ss, dur, vf)


def shot_frames(i):
    kind, src, dur, prm = SHOTS[i]
    if kind == "foto":
        return photo_frames(src, dur, prm["z"], prm["pan"])
    if kind == "pablo":
        return pablo_frames(src, dur, prm["ss"])
    return video_frames(src, dur, prm["ss"])


# ---------- textos ----------

def text_layer(lines, anchor_y, align="center", x=None):
    """lines: [(texto, font, color, espaciado_debajo)]. Devuelve RGBA WxH."""
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    sizes = [d.textbbox((0, 0), tx, font=f) for tx, f, _, _ in lines]
    total = sum((b[3] - b[1]) + gap for b, (_, _, _, gap) in zip(sizes, lines))
    y = anchor_y - total / 2
    for (tx, f, col, gap), b in zip(lines, sizes):
        tw = b[2] - b[0]
        xx = (W - tw) / 2 if align == "center" else x
        d.text((xx - b[0], y - b[1]), tx, font=f, fill=col + (255,))
        y += (b[3] - b[1]) + gap
    # sombra suave para legibilidad
    a = lay.split()[3]
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh.putalpha(a.filter(ImageFilter.GaussianBlur(14)).point(lambda v: int(v * 0.75)))
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    out.alpha_composite(sh)
    out.alpha_composite(lay)
    return np.asarray(out, dtype=np.float32) / 255.0


def mk_texts():
    T = []
    f_title = font(SERIF, 150, 500)
    f_sub = font(SANS, 46, 500)
    f_line = font(SERIF, 72, 500)
    f_line_i = font(SERIF_I, 72, 500)
    f_small = font(SANS, 34, 500)
    f_date = font(SERIF, 96, 500)

    s = starts
    # 1. Título
    T.append((s[0] + 0.3, s[1] + 0.1, text_layer([
        ("ARGELIA Y TÚNEZ", f_title, CREAM, 26),
        ("DE OTRO PLANETA", f_sub, CREAM, 0)], H * 0.46)))
    # 2. Frase 1
    T.append((s[1] + 0.4, s[3] + 0.1, text_layer([
        ("Lejos del turismo masivo,", f_line, CREAM, 18),
        ("una Argelia por descubrir.", f_line_i, GOLD, 0)], H * 0.5)))
    # 3. Salida grupal + fecha
    T.append((s[3] + 0.4, s[5] + 0.1, text_layer([
        ("Salida grupal", f_small, CREAM, 22),
        ("11 de marzo 2027", f_date, GOLD, 22),
        ("14 noches · Argelia y Túnez", f_small, CREAM, 0)], H * 0.5)))
    # 4. Frase 2
    T.append((s[5] + 0.4, s[7] + 0.1, text_layer([
        ("Donde el Sahara revela", f_line, CREAM, 18),
        ("sus secretos mejor guardados.", f_line_i, GOLD, 0)], H * 0.5)))
    # 5. Frase 3 (sobre Pablo, texto a la izquierda)
    f_l3 = font(SERIF, 64, 500)
    f_l3i = font(SERIF_I, 64, 500)
    T.append((s[7] + 0.4, s[9] + 0.1, text_layer([
        ("Viví una experiencia", f_l3, CREAM, 14),
        ("cultural extraordinaria", f_l3, CREAM, 26),
        ("junto a", f_small, CREAM, 14),
        ("Pablo Sigismondi", f_l3i, GOLD, 0)], H * 0.5, align="left", x=170)))
    return T


def logo_layer():
    lg = Image.open(LOGO).convert("RGBA")
    lw = 560
    lg = lg.resize((lw, round(lg.height * lw / lg.width)), Image.LANCZOS)
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    lay.alpha_composite(lg, ((W - lw) // 2, 170))
    d = ImageDraw.Draw(lay)

    def ctext(tx, f, col, y):
        b = d.textbbox((0, 0), tx, font=f)
        d.text(((W - (b[2] - b[0])) / 2 - b[0], y - b[1]), tx, font=f, fill=col + (255,))

    ctext("Consultá con Favio por WhatsApp", font(SANS, 34, 500), (140, 214, 140), 560)
    ctext("+54 9 3512 07-4454", font(SERIF, 96, 500), CREAM, 625)
    ctext("Argelia y Túnez · Salida grupal 11 mar 2027", font(SANS, 30, 500), CREAM, 775)
    return np.asarray(lay, dtype=np.float32) / 255.0


def text_alpha(t, t0, t1):
    fin = ease((t - t0) / 0.6)
    fout = 1 - ease((t - (t1 - 0.5)) / 0.5)
    return min(fin, fout), (1 - fin) * 24  # alfa, desplazamiento vertical


def main():
    texts = mk_texts()
    logo = logo_layer()
    t_logo = starts[-1] + 0.5

    enc = subprocess.Popen([
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", MUSICA,
        "-filter_complex",
        f"[1:a]aloop=loop=3:size=441000,atrim=0:{TOTAL:.2f},afade=t=in:d=0.5,"
        f"afade=t=out:st={TOTAL - 2.2:.2f}:d=2.2[a]",
        "-map", "0:v", "-map", "[a]",
        "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)

    nframes = round(TOTAL * FPS)
    gens = {}
    cache = {}
    for fi in range(nframes):
        t = fi / FPS
        layers = []
        for i, st in enumerate(starts):
            dur = SHOTS[i][2]
            if st <= t < st + dur:
                if i not in gens:
                    gens[i] = shot_frames(i)
                fr = next(gens[i], None)
                if fr is None:
                    fr = cache.get(i)
                cache[i] = fr
                a = min(1.0, (t - st) / XF) if i > 0 else 1.0
                layers.append((fr, a))
            elif i in gens and t >= st + dur:
                gens.pop(i)
                cache.pop(i, None)
        img = layers[0][0].copy()
        for fr, a in layers[1:]:
            img = img * (1 - a) + fr * a

        # viñeta/oscurecido general suave para lectura
        img *= 0.82

        # cierre: oscurecer más y mostrar logo
        if t >= starts[-1]:
            k = ease((t - starts[-1]) / 0.8)
            img *= 1 - 0.45 * k
        for t0, t1, lay in texts:
            if t0 <= t <= t1:
                a, dy = text_alpha(t, t0, t1)
                L = np.roll(lay, int(dy), axis=0) if dy >= 1 else lay
                al = L[..., 3:4] * a
                img = img * (1 - al) + L[..., :3] * 255 * al
        if t >= t_logo:
            a = ease((t - t_logo) / 0.9)
            fout = 1 - ease((t - (TOTAL - 0.6)) / 0.6)
            a = a * fout
            al = logo[..., 3:4] * a
            img = img * (1 - al) + logo[..., :3] * 255 * al
        if t > TOTAL - 0.6:
            img *= 1 - ease((t - (TOTAL - 0.6)) / 0.6)

        enc.stdin.write(np.clip(img, 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close()
    enc.wait()
    print(f"OK {OUT} {TOTAL:.2f}s")


if __name__ == "__main__":
    main()
