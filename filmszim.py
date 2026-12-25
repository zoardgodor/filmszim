#!/usr/bin/env python3
"""filmszim: RAW -> fizikai alapú (statisztikus) filmszimuláció.
pip install PySide6 rawpy numpy opencv-python-headless"""
import os, sys, json, time, socket, secrets, threading, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, cv2, rawpy
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import *
from core.image_loader import load_image, RAW_EXTENSIONS, RASTER_EXTENSIONS
from core.spectral_model import SpectralModel
from core.pipeline import FilmPipeline, load_profile
from core.exporter import export_image
from core.color_management import srgb_to_linear, linear_to_srgb
from ui.image_viewer import ImageViewer

EXTS = RAW_EXTENSIONS | RASTER_EXTENSIONS
SPECTRAL = {"Liminal 640T (spektrális)": "liminal_640t", "Impossible 640T (spektrális)": "impossible_640t"}
FORMATS = {"JPEG": (".jpg", 8), "PNG": (".png", 8), "TIFF 16 bit": (".tif", 16), "TIFF 32 bit": (".tif", 32)}
SOURCE = None
HOME = Path.home() / "FilmSzim"
BUILTIN_PRESETS = Path(__file__).resolve().parent / "presets" / "filmszim"
USER_PRESETS = HOME / "presetek"

# Kitalált, NEM bemért filmek: kristály/µm², telítettség, halation, típus, WB
FILMS = {
    "Napfény 100 (negatív)": (6.0, .12, .15, "neg", (1, 1, 1)),
    "Napfény 400 (negatív)": (2.2, .15, .20, "neg", (1, 1, 1)),
    "Éjszakai 800T (nincs remjet)": (1.2, .10, 1.0, "neg", (.75, 1, 1.4)),
    "Dia 100": (7.0, .28, .08, "dia", (1, 1, 1)),
    "Fekete-fehér 400": (2.0, 0, .15, "bw", (1, 1, 1)),
    "Liminal 640T (spektrális)": (1.8, .15, .8, "neg", (.8, 1, 1.3)),
    "Impossible 640T (spektrális)": (1.6, .15, .7, "neg", (.78, 1, 1.35)),
}
# képkocka szélessége mm, lágyság, vignetta, torzítás, színhiba, fényszivárgás
CAMERAS = {
    "35 mm tükörreflexes": (36, .2, .15, 0, .0004, 0),
    "Távmérős": (36, .1, .25, -.01, .0002, 0),
    "Kompakt": (36, .5, .35, -.03, .0012, 0),
    "Eldobható": (36, 1.2, .50, -.06, .003, .25),
    "Műanyag játékgép 6×6": (56, 2.0, .80, -.08, .004, .5),
    "Középformátum 6×6": (56, .05, .12, 0, .0001, 0),
    "Félkockás": (18, .3, .25, -.01, .0008, 0),
    "110-es zsebgép": (17, .9, .4, -.03, .002, .1),
    "APS": (30, .35, .3, -.02, .001, 0),
    "Instant gép": (79, 1.0, .45, -.01, .001, .1),
    "Panoráma 35 mm": (65, .2, .3, -.02, .0005, 0),
    "Nagyformátum 4×5": (120, .03, .15, 0, 0, 0),
    "Lyukkamera": (56, 4.0, .9, 0, 0, .15),
}


def bino(args):
    n, p, seed = args
    return np.random.default_rng(seed).binomial(n, p).astype(np.uint16)


def pbino(pool, parts, n, p, seed):
    """Binomiális mintavétel sávokra bontva, több processzen."""
    ps = np.array_split(p, parts)
    ns = [n] * len(ps) if np.isscalar(n) else np.array_split(n, parts)
    return np.concatenate(list(pool.map(
        bino, [(a, b, [*seed, i]) for i, (a, b) in enumerate(zip(ns, ps))])))


def blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), float(sigma)) if sigma > .25 else a


def p_latent(E):
    """P(kristály fejleszthető): legalább 4 foton, 4 kristályméret keveréke."""
    p = 0
    for share, speed in ((.15, 14.0), (.2, 4.0), (.25, 1.2), (.4, .15)):
        lam = np.minimum(E * speed * 17.0, 60.0)
        p = p + share * (1 - np.exp(-lam) * (1 + lam + lam**2 / 2 + lam**3 / 6))
    return np.clip(.004 + .996 * p, 0, 1)


def spectral(E, stock, inversion):
    """A tesó-féle spektrális rétegexpozíció, sávonként (kevés RAM)."""
    prof = load_profile(stock)
    model = SpectralModel(prof)

    def layers(rgb):
        return model.layer_exposure(model.reconstruct(rgb), prof["layers"],
                                    inversion if stock == "impossible_640t" else 0.0)
    grey = layers(np.ones((1, 1, 3), np.float32))[0, 0]
    return np.concatenate([layers(E[i:i+128]) / grey for i in range(0, len(E), 128)]).astype(np.float32)


def expose(path, s):
    global SOURCE
    E = load_image(path).pixels
    width, soft, vig, dist, ca, leak = CAMERAS[s["cam"]]
    if "6×6" in s["cam"]:
        h, w = E.shape[:2]
        m = min(h, w)
        E = E[(h-m)//2:(h+m)//2, (w-m)//2:(w+m)//2]
    f = min(1, s["res"] / max(E.shape[:2]))
    E = cv2.resize(E, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    h, w = E.shape[:2]
    if s["auto"]:
        lum = E @ np.array([.21, .72, .07], np.float32)
        E *= .18 / float(np.exp(np.mean(np.log(lum + 1e-4))))
    SOURCE = np.uint8(np.clip(linear_to_srgb(E), 0, 1) * 255)
    E = E * np.float32(2.0 ** s["ev"])
    wb, tint = s["wb"] * .3, s["tint"] * .18
    E *= np.array([2**(wb + tint/2), 2**-tint, 2**(tint/2 - wb)], np.float32)
    ca += s["ca"] * .002
    E *= np.array(FILMS[s["film"]][4], np.float32)
    # optika
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, R = w/2, h/2, float(np.hypot(w, h))/2
    dx, dy = (x-cx)/R, (y-cy)/R
    r2 = dx*dx + dy*dy
    k = dist * s["dist"]
    out = np.empty_like(E)
    for c, scale in enumerate((1 + ca, 1, 1 - ca)):
        m = (1 + k*r2) / (1 + k) / scale
        out[..., c] = cv2.remap(E[..., c], cx + dx*m*R, cy + dy*m*R,
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    E = blur(out, soft * s["soft"] * max(h, w) / 2000)
    E *= (1 - np.clip(vig * s["vig"] * r2, 0, .95))[..., None]
    b = s["bloom"]
    if b:
        E = (1-b)*E + b*blur(E, max(h, w)*.012)
    if s["film"] in SPECTRAL:
        E = spectral(E, SPECTRAL[s["film"]], s["inversion"])
    # halation: az alapról visszaverődő fény főleg a vörös réteget éri
    hal = FILMS[s["film"]][2] * s["hal"]
    ex = np.maximum(E.mean(axis=2) - s.get("halation_threshold", .6), 0)
    glow = blur(ex, max(h, w)*.004) + .5*blur(ex, max(h, w)*.015)
    E[..., 0] += hal * glow
    E[..., 1] += hal * .22 * glow
    amount = max(leak, s["leak"])
    if amount:
        g = np.random.default_rng(s["seed"])
        lx = w * g.integers(0, 2)
        spot = np.exp(-(((x-lx)/(w*.28))**2 + ((y-h*g.random())/(h*.5))**2))
        E += (amount * .5 * spot)[..., None] * np.array([1, .35, .08], np.float32)
    return E


class Cancel(Exception):
    pass


N, PARTS = 24, 48  # fix: az eredmény nem függ a magok vagy az élő képek számától


def couplers(s):
    return 2 * FILMS[s["film"]][1] * s["dir"]


def gray(E, s, minutes, temp):
    """Egyenletes szürke folt előhívása zaj nélkül (labor-kalibráció, jelleggörbe)."""
    L = p_latent(E)
    d = L * 0
    w = .3 if FILMS[s["film"]][3] == "bw" else 1.7
    r = .5 * 2 ** ((temp - 38) / 10) * minutes / N
    for _ in range(N):
        d = d + (L - d) * (1 - np.exp(-r * np.clip(1 - couplers(s)*w*d, .05, 1)))
    return d


def scan(d, s):
    """Negatív (szemcsesűrűség) -> pozitív, 0..1 sRGB."""
    kind = FILMS[s["film"]][3]
    ref = (s["time"], s["temp"]) if s["lab"] else (3.25, 38)
    mid = float(gray(.18, s, *ref))
    k = 2.2 * s["contrast"]

    def tone(v):
        if kind == "dia":
            return .18 * 2 ** s["pev"] * 10 ** (k * 1.5 * (v - mid))
        x = 10 ** (k * 1.8 * (v - mid)) * (.18 / .82) * 2 ** s["pev"]
        return x / (1 + x)
    black = tone(float(gray(0.0, s, *ref)))
    pos = np.clip((tone(d) - black) / (1 - black), 0, 1).astype(np.float32)
    out = np.where(pos <= .0031308, pos*12.92, 1.055*pos**(1/2.4) - .055)
    if out.shape[2] == 1:
        return np.repeat(out, 3, axis=2)
    lum = (out @ np.array([.21, .72, .07], np.float32))[..., None]
    return np.clip(lum + (out - lum) * s["sat"], 0, 1).astype(np.float32)


def simulate(path, s, pool, cores, show, progress, stop):
    cv2.setNumThreads(cores)
    E = expose(path, s)
    dens, _, _, kind, _ = FILMS[s["film"]]
    if kind == "bw":
        E = (E @ np.array([.3, .55, .15], np.float32))[..., None]
    h, w, C = E.shape
    pixel_um = CAMERAS[s["cam"]][0] * 1000 / max(h, w)
    n = int(np.clip(dens * pixel_um**2 / s["grain"]**2, 2, 60000))
    cloud = 4.0 * s["grain"] / pixel_um
    seed, k = s["seed"], couplers(s)
    latent = []
    for c in range(C):
        latent.append(pbino(pool, PARTS, n, p_latent(E[..., c]), [seed, c]))
        if stop(): raise Cancel
    del E
    dev = [np.zeros((h, w), np.uint16) for _ in range(C)]
    rate = .5 * 2.0 ** ((s["temp"] - 38) / 10)
    dt = s["time"] / N
    mask = np.array([.85, .55, .34] if kind == "neg" else [1, 1, 1], np.float32)

    def dye():
        return np.dstack([blur(a.astype(np.float32) / n, cloud) for a in dev])

    def negative(d):
        x = 10 ** (-2.2 * d) * (mask if C == 3 else 1)
        if C == 1:
            x = np.repeat(x, 3, axis=2)
        return np.uint8(255 * np.clip(x, 0, 1) ** (1/2.2))

    show(negative(dye()), "előhívás: 0:00")
    for i in range(N):
        # DIR csatolók: az előhívott réteg gátlóanyagot enged ki, ami
        # szétterjed és fékezi a saját és még inkább a szomszéd rétegeket
        inh = [blur(a.astype(np.float32) / n, 25 / pixel_um) for a in dev]
        total = sum(inh)
        for c in range(C):
            load = .3*inh[c] + .7*(total - inh[c])
            p = 1 - np.exp(-rate * dt * np.clip(1 - k*load, .05, 1))
            dev[c] += pbino(pool, PARTS, latent[c] - dev[c], p, [seed, 10+i, c])
            if stop(): raise Cancel
        if (i+1) * s["steps"] // N > i * s["steps"] // N:
            x = (i+1) * dt
            show(negative(dye()), f"előhívás: {int(x)}:{int(x*60) % 60:02d}")
        progress((i+1) / (N+1))
    d = dye()
    return d, negative(d)


def curve(s):
    """Jelleggörbe: ezt vesd össze a valódi film adatlapjával."""
    stops = np.linspace(-7, 7, 600)
    d = gray(.18 * 2**stops, s, s["time"], s["temp"])
    out = scan(d[None, :, None].astype(np.float32), s)[0, :, 0]
    img = np.full((500, 700, 3), 255, np.uint8)
    for x in range(-7, 8):
        cv2.line(img, (50 + (x+7)*44, 20), (50 + (x+7)*44, 460), (220,)*3, 1)
        cv2.putText(img, str(x), (44 + (x+7)*44, 485), 0, .45, (0, 0, 0))
    for y, col in ((d, (40, 90, 220)), (out, (0, 0, 0))):
        pts = np.stack([50 + (stops+7)*44, 460 - y*440], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
    return img


def save(outdir, path, s, pos, neg):
    ext, bits = FORMATS[s["fmt"]]
    stem = f"{Path(path).stem}_film_{time.time_ns() // 1000000}"
    export_image(srgb_to_linear(pos), outdir / (stem + ext), bits)
    if s["saveneg"] and neg is not None:
        export_image(srgb_to_linear(neg / 255), outdir / (stem + "_negativ.jpg"))


def fast_render(path, s, progress):
    """A tesó eredeti HALOFILM motorja: gyors, élő negatív nélkül."""
    global SOURCE
    E = load_image(path).pixels
    f = min(1, s["res"] / max(E.shape[:2]))
    E = cv2.resize(E, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    if s["auto"]:
        E = E * (.18 / float(np.exp(np.mean(np.log(E.mean(axis=2) + 1e-4)))))
    SOURCE = np.uint8(np.clip(linear_to_srgb(E), 0, 1) * 255)
    out = FilmPipeline.from_stock(SPECTRAL[s["film"]]).render_tiled(E, dict(
        exposure_ev=s["ev"], inversion_strength=s["inversion"], halation_intensity=s["hal"],
        halation_threshold=s.get("halation_threshold", .22),
        bloom_intensity=s["bloom"], grain_intensity=.18 * s["grain"], saturation=s["sat"],
        tint=s["tint"], contrast=1.35 * s["contrast"], chromatic_aberration=s["ca"],
        temperature=3200 + 1000 * s["wb"], vignetting=.12 * s["vig"]),
        seed=s["seed"], progress=progress)
    return np.clip(linear_to_srgb(out), 0, 1).astype(np.float32)


class Job(QThread):
    frame = Signal(object, str)
    status = Signal(str, int)
    error = Signal(str)
    source = Signal(object)

    def __init__(self, files, s, cores, outdir):
        super().__init__()
        self.files, self.s, self.cores, self.outdir = files, s, cores, outdir
        self.cancel = False
        self.last = None

    def show_frame(self, img, text):
        f = min(1, 1200 / max(img.shape[:2]))
        self.frame.emit(cv2.resize(img, None, fx=f, fy=f,
                                   interpolation=cv2.INTER_AREA), text)

    def run(self):
        durations = []
        with ProcessPoolExecutor(self.cores, mp_context=mp.get_context("spawn")) as pool:
            for i, path in enumerate(self.files):
                start = time.time()

                def progress(f):
                    el = time.time() - start
                    cur = el / f * (1-f)
                    each = np.mean(durations) if durations else el / f
                    left = int(cur + each * (len(self.files)-i-1))
                    self.status.emit(
                        f"{i+1}/{len(self.files)} {Path(path).name}  |  hátra kb. "
                        f"{left//60}:{left % 60:02d}", int(100*(i+f)/len(self.files)))
                self.status.emit(f"{Path(path).name}: exponálás… (idő mérése)",
                                 int(100*i/len(self.files)))
                try:
                    if self.s["fast"] and self.s["film"] in SPECTRAL:
                        pos, neg, self.last = fast_render(path, self.s, progress), None, None
                    else:
                        d, neg = simulate(path, self.s, pool, self.cores,
                                          self.show_frame, progress, lambda: self.cancel)
                        pos = scan(d, self.s)
                        self.last = (d, self.s, path, neg)
                    save(self.outdir, path, self.s, pos, neg)
                    self.source.emit(SOURCE)
                    self.show_frame(np.uint8(pos*255 + .5), "kész")
                    durations.append(time.time() - start)
                except Cancel:
                    self.status.emit("Megszakítva", 0)
                    return
                except Exception as e:
                    self.error.emit(f"{Path(path).name}: {type(e).__name__}: {e}")
        self.status.emit("Sor vége", 100)


PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<body style="font:18px sans-serif;padding:16px"><h2>Képek küldése</h2>
<p><b>Galériából</b><br><input type=file id=g accept="image/*" multiple></p>
<p>Fájlokból (ha a galéria nem RAW-t ad át)<br><input type=file id=f multiple></p><pre id=o></pre><script>
for(const i of [g,f])i.onchange=async()=>{for(const x of i.files){o.textContent+=x.name+'… ';
try{const r=await fetch(location.pathname+'?name='+encodeURIComponent(x.name),{method:'POST',body:x});
o.textContent+=await r.text()+'\\n'}catch(e){o.textContent+='hiba\\n'}}i.value=''}</script>"""


def start_server(token, received):
    inbox = HOME / "bejovo"
    inbox.mkdir(parents=True, exist_ok=True)

    class H(BaseHTTPRequestHandler):
        def reply(self, code, text):
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(text.encode())

        def do_GET(self):
            ok = urlparse(self.path).path == "/" + token
            self.reply(200 if ok else 404, PAGE if ok else "?")

        def do_POST(self):
            u = urlparse(self.path)
            name = Path(parse_qs(u.query).get("name", [""])[0]).name
            left = int(self.headers.get("Content-Length", 0))
            if u.path != "/" + token:
                return self.reply(404, "?")
            if Path(name).suffix.lower() not in EXTS or left > 300_000_000:
                return self.reply(400, "ELUTASÍTVA: nem támogatott vagy túl nagy fájl")
            dest = inbox / f"{int(time.time()*1000)}_{name}"
            with open(dest, "wb") as out:
                while left:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    out.write(chunk)
                    left -= len(chunk)
            if left:
                dest.unlink()
                return self.reply(400, "megszakadt")
            received(str(dest))
            ext = dest.suffix.lower()
            self.reply(200, "OK, RAW" if ext in RAW_EXTENSIONS else f"OK, de ez {ext}, nem RAW")

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("0.0.0.0", 8765), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
    except OSError:
        ip = "a-géped-IP-címe"
    finally:
        s.close()
    return f"http://{ip}:8765/{token}"


class Window(QWidget):
    received = Signal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FilmSzim")
        self.resize(1200, 800)
        self.job, self.url, self.outdir = None, None, HOME / "kesz"
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        root.addLayout(left)
        self.list = QListWidget()
        left.addWidget(self.list)

        def button(text, fn):
            b = QPushButton(text)
            b.clicked.connect(fn)
            left.addWidget(b)
            return b
        button("Képek hozzáadása", self.pick)
        button("iPhone fogadás (Wi-Fi)", self.serve)
        button("Lista törlése", self.list.clear)
        button("Kimeneti mappa", self.pickout)
        panel, scroll = QWidget(), QScrollArea()
        form = QFormLayout(panel)
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(330)
        left.addWidget(scroll, 3)
        self.cam, self.film = QComboBox(), QComboBox()
        self.cam.addItems(CAMERAS)
        film_names = list(FILMS)
        impossible_film = "Impossible 640T (spektrális)"
        if impossible_film in film_names:
            film_names.remove(impossible_film)
            film_names.insert(0, impossible_film)
        self.film.addItems(film_names)
        if impossible_film in film_names:
            self.film.setCurrentText(impossible_film)
        form.addRow("Fényképezőgép", self.cam)
        form.addRow("Film", self.film)
        self.num = {}
        for key, label, lo, hi, val in [
                ("ev", "Expozíció (FÉ)", -3, 3, 0), ("time", "Előhívási idő (perc)", .5, 8, 3.25),
                ("temp", "Hőmérséklet (°C)", 25, 45, 38), ("contrast", "Kontraszt", .5, 2, 1),
                ("pev", "Nagyítás világossága", -2, 2, 0), ("dir", "DIR csatolók", 0, 2, 1),
                ("grain", "Szemcseméret", .3, 4, 1), ("hal", "Halation erőssége", 0, 3, 1),
                ("halation_threshold", "Fényudvar küszöbe", 0, 1.5, .22),
                ("bloom", "Fényragyogás / diffúzió", 0, 1.5, .35), ("vig", "Vignetta", 0, 2, 1),
                ("soft", "Lencse lágyság", 0, 3, 1), ("dist", "Torzítás", 0, 2, 1),
                ("leak", "Fényszivárgás", 0, 1, 0), ("res", "Hosszú oldal (px)", 800, 8064, 3000),
                ("steps", "Élő képek száma", 3, 24, 12), ("seed", "Véletlen mag", 0, 99999, 1),
                ("cores", "CPU magok", 1, min(os.cpu_count() or 1, 61), max(1, min(os.cpu_count() or 2, 61)-1)),
                ("wb", "Fehéregyensúly (hideg–meleg)", -2, 2, 0), ("tint", "Árnyalat (zöld–magenta)", -2, 2, 0),
                ("sat", "Telítettség", 0, 2, 1), ("ca", "Színhiba", 0, 1, 0),
                ("inversion", "Spektrális inverzió (Impossible)", 0, 1, 1)]:
            whole = key in ("res", "steps", "seed", "cores")
            box = QSpinBox() if whole else QDoubleSpinBox()
            box.setRange(lo, hi)
            if not whole:
                box.setSingleStep(.1)
            box.setValue(val)
            self.num[key] = box
            form.addRow(label, box)
            scale = 1 if whole else 100
            bar = QSlider(Qt.Horizontal)
            bar.setRange(int(lo * scale), int(hi * scale))
            bar.setValue(int(val * scale))
            bar.valueChanged.connect(lambda v, b=box, k=scale: b.setValue(v if k == 1 else v / k))
            box.valueChanged.connect(lambda v, a=bar, k=scale: a.setValue(round(v * k)))
            form.addRow(bar)
        self.auto, self.saveneg = QCheckBox("Automata fénymérés"), QCheckBox("Negatív mentése is")
        self.auto.setChecked(True)
        form.addRow(self.auto)
        form.addRow(self.saveneg)
        self.lab, self.fast = QCheckBox("Labor kompenzál (push/pull)"), QCheckBox("Gyors HaloFilm motor (spektrális filmek)")
        self.lab.setChecked(True)
        form.addRow(self.lab)
        form.addRow(self.fast)
        self.fmt = QComboBox()
        self.fmt.addItems(FORMATS)
        form.addRow("Mentés", self.fmt)
        preset_row = QHBoxLayout()
        self.preset_box = QComboBox()
        preset_row.addWidget(self.preset_box, 1)
        form.addRow("Preset", preset_row)
        preset_actions = QHBoxLayout()
        load_preset_button = QPushButton("Preset betöltése")
        load_preset_button.clicked.connect(self.load_app_preset)
        save_preset_button = QPushButton("Mentés új presetként")
        save_preset_button.clicked.connect(self.save_app_preset)
        delete_preset_button = QPushButton("Saját preset törlése")
        delete_preset_button.clicked.connect(self.delete_app_preset)
        preset_actions.addWidget(load_preset_button)
        preset_actions.addWidget(save_preset_button)
        preset_actions.addWidget(delete_preset_button)
        form.addRow(preset_actions)
        self.refresh_presets("Cool Impossible")
        button("Beállítás mentése", self.store)
        button("Beállítás betöltése", self.restore)
        button("Újranagyítás az utolsó negatívról", self.reprint)
        button("Jelleggörbe", self.plot)
        self.go = button("ELŐHÍVÁS", self.start)
        button("Megszakítás", lambda: self.job and setattr(self.job, "cancel", True))
        right = QVBoxLayout()
        root.addLayout(right, 1)
        self.view, self.src = ImageViewer(), None
        self.view.fileDropped.connect(lambda p: Path(p).suffix.lower() in EXTS and self.list.addItem(p))
        self.info, self.bar = QLabel(""), QProgressBar()
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        right.addWidget(self.view, 1)
        right.addWidget(self.info)
        right.addWidget(self.bar)
        self.received.connect(self.list.addItem)

    def pick(self):
        pattern = " ".join(f"*{e} *{e.upper()}" for e in sorted(EXTS))
        self.list.addItems(QFileDialog.getOpenFileNames(self, "Képek", "", f"Képek ({pattern})")[0])

    def pickout(self):
        d = QFileDialog.getExistingDirectory(self)
        if d:
            self.outdir = Path(d)

    def serve(self):
        try:
            self.url = self.url or start_server(secrets.token_hex(3), self.received.emit)
            self.info.setText(f"iPhone Safari (azonos Wi-Fi): {self.url}")
        except OSError as e:
            self.info.setText(f"Nem indul a szerver: {e}")

    def frame(self, img, text):
        h, w = img.shape[:2]
        q = QImage(img.tobytes(), w, h, 3*w, QImage.Format_RGB888).copy()
        done = text in ("kész", "újranagyítva") and self.src is not None
        self.view.original = self.src if done else q
        self.view.processed = q if done else QImage()
        self.view.update()
        self.setWindowTitle(f"FilmSzim – {text}")

    def set_source(self, img):
        h, w = img.shape[:2]
        self.src = QImage(img.tobytes(), w, h, 3*w, QImage.Format_RGB888).copy()

    def store(self):
        p = QFileDialog.getSaveFileName(self, "Mentés", "beallitas.json", "JSON (*.json)")[0]
        if p:
            data = {k: b.value() for k, b in self.num.items()}
            data.update(cam=self.cam.currentText(), film=self.film.currentText())
            Path(p).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def _preset_data(self):
        return {
            "settings": {key: box.value() for key, box in self.num.items()},
            "camera": self.cam.currentText(),
            "film": self.film.currentText(),
            "auto": self.auto.isChecked(),
            "saveneg": self.saveneg.isChecked(),
            "lab": self.lab.isChecked(),
            "fast": self.fast.isChecked(),
            "format": self.fmt.currentText(),
        }

    def refresh_presets(self, select_name=None):
        self.preset_box.clear()
        entries = []
        for directory, builtin in ((BUILTIN_PRESETS, True), (USER_PRESETS, False)):
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob("*.json"), key=lambda item: item.name.casefold()):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                name = data.get("name", path.stem) if isinstance(data, dict) else path.stem
                entries.append((str(name), path, builtin))
        for name, path, builtin in entries:
            self.preset_box.addItem(name + (" · beépített" if builtin else ""), (str(path), builtin))
        if select_name:
            for index in range(self.preset_box.count()):
                if self.preset_box.itemText(index).split(" · ")[0] == select_name:
                    self.preset_box.setCurrentIndex(index)
                    break

    def load_app_preset(self):
        selected = self.preset_box.currentData()
        if not selected:
            return
        try:
            data = json.loads(Path(selected[0]).read_text(encoding="utf-8"))
            settings = data["settings"]
            if not isinstance(settings, dict):
                raise ValueError("A preset settings mezője hibás.")
            for key, box in self.num.items():
                if key in settings:
                    box.setValue(settings[key])
            self.cam.setCurrentText(data.get("camera", self.cam.currentText()))
            self.film.setCurrentText(data.get("film", self.film.currentText()))
            self.auto.setChecked(bool(data.get("auto", self.auto.isChecked())))
            self.saveneg.setChecked(bool(data.get("saveneg", self.saveneg.isChecked())))
            self.lab.setChecked(bool(data.get("lab", self.lab.isChecked())))
            self.fast.setChecked(bool(data.get("fast", self.fast.isChecked())))
            self.fmt.setCurrentText(data.get("format", self.fmt.currentText()))
            self.info.setText(f"Preset betöltve: {data.get('name', Path(selected[0]).stem)}")
        except (OSError, ValueError, TypeError, KeyError) as error:
            QMessageBox.warning(self, "Preset hiba", f"Nem sikerült betölteni: {error}")

    def save_app_preset(self):
        name, accepted = QInputDialog.getText(self, "Preset mentése", "Preset neve:")
        name = name.strip()
        if not accepted or not name:
            return
        if any(char in name for char in "/\\") or name in (".", ".."):
            QMessageBox.warning(self, "Érvénytelen név", "A névben ne legyen útvonaljelölő.")
            return
        if any(path.stem.casefold() == name.casefold() for path in BUILTIN_PRESETS.glob("*.json")):
            QMessageBox.warning(self, "Beépített preset", "Válassz másik nevet a beépített preset helyett.")
            return
        USER_PRESETS.mkdir(parents=True, exist_ok=True)
        path = USER_PRESETS / f"{name}.json"
        data = {"name": name, **self._preset_data()}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.refresh_presets(name)
        self.info.setText(f"Preset elmentve: {name}")

    def delete_app_preset(self):
        selected = self.preset_box.currentData()
        if not selected:
            return
        path, builtin = Path(selected[0]), selected[1]
        if builtin:
            self.info.setText("A beépített preset nem törölhető.")
            return
        path.unlink(missing_ok=True)
        self.refresh_presets()
        self.info.setText("Saját preset törölve.")

    def restore(self):
        p = QFileDialog.getOpenFileName(self, "Betöltés", "", "JSON (*.json)")[0]
        if not p:
            return
        try:
            data = json.loads(Path(p).read_text(encoding="utf-8"))
            for k, b in self.num.items():
                if k in data:
                    b.setValue(data[k])
            self.cam.setCurrentText(data.get("cam", self.cam.currentText()))
            self.film.setCurrentText(data.get("film", self.film.currentText()))
        except (OSError, ValueError, TypeError, AttributeError) as e:
            self.info.setText(f"Hibás fájl: {e}")

    def plot(self):
        s = {k: b.value() for k, b in self.num.items()}
        s.update(film=self.film.currentText(), lab=self.lab.isChecked())
        self.src = None
        self.frame(curve(s), "jelleggörbe")
        self.info.setText("Vízszintes: FÉ a középszürkéhez képest. Kék: filmsűrűség, fekete: kész kép.")

    def reprint(self):
        if not self.job or self.job.isRunning() or not self.job.last:
            return self.info.setText("Előbb hívj elő egy képet.")
        d, s, path, neg = self.job.last
        s = dict(s, contrast=self.num["contrast"].value(), pev=self.num["pev"].value(),
                 lab=self.lab.isChecked(), sat=self.num["sat"].value(), fmt=self.fmt.currentText())
        pos = scan(d, s)
        save(self.outdir, path, s, pos, neg)
        self.frame(np.uint8(pos*255 + .5), "újranagyítva")

    def start(self):
        files = [self.list.item(i).text() for i in range(self.list.count())]
        if not files or (self.job and self.job.isRunning()):
            return
        s = {k: b.value() for k, b in self.num.items()}
        cores = s.pop("cores")
        s.update(cam=self.cam.currentText(), film=self.film.currentText(),
                 auto=self.auto.isChecked(), saveneg=self.saveneg.isChecked(),
                 lab=self.lab.isChecked(), fast=self.fast.isChecked(), fmt=self.fmt.currentText())
        self.job = Job(files, s, cores, self.outdir)
        self.job.frame.connect(self.frame)
        self.job.source.connect(self.set_source)
        self.job.status.connect(lambda t, v: (self.info.setText(t), self.bar.setValue(v)))
        self.job.error.connect(lambda m: QMessageBox.warning(self, "Hiba", m))
        self.job.finished.connect(lambda: self.go.setEnabled(True))
        self.go.setEnabled(False)
        self.job.start()

    def closeEvent(self, e):
        if self.job:
            self.job.cancel = True
            self.job.wait()
        e.accept()


if (HOME / "filmek.json").exists():  # saját filmek, lásd a FILMS formátumát
    FILMS.update(json.loads((HOME / "filmek.json").read_text(encoding="utf-8")))

if __name__ == "__main__":
    mp.freeze_support()
    app = QApplication(sys.argv)
    win = Window()
    win.show()
    sys.exit(app.exec())
