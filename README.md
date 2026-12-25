# FilmSzim + HALOFILM

A FilmSzim és a HALOFILM összegyúrva. Licenc: **AGPL-3.0** (a HALOFILM kódja miatt, lásd LICENSE).

## Indítás
- Linux: `./run.sh` (Debian/Mint: `sudo apt install python3-venv libxcb-cursor0`)
- Windows: `run.bat`

## iPhone
**iPhone fogadás (Wi-Fi)**, majd a kiírt cím Safariban. Választhatsz galériából vagy Fájlokból.
A galéria nem biztos, hogy az eredeti DNG-t adja át; az oldal kiírja, mi érkezett.
Titkosítatlan HTTP: csak megbízható hálózaton. Tűzfal: 8765-ös port.

## Motorok
- Alapértelmezett: statisztikus kristály-előhívás, élő negatívval; a két 640T filmnél spektrális expozícióval.
- Gyors HaloFilm motor: csak a 640T filmekhez, élő negatív és újranagyítás nélkül, a gépválasztást nem veszi figyelembe.

A film- és gépparaméterek nem mért adatok.

Tesztek: `pip install pytest && python -m pytest -q`

## Build (PyInstaller)
- Linux: `./build.sh` (kell hozzá a `binutils`) → `dist/filmszim/filmszim`
- Windows: `build.bat` → `dist\filmszim\filmszim.exe`

Mindig arra a rendszerre épít, amelyiken futtatod. A teljes `dist/filmszim` mappát add tovább, ne csak a futtatható fájlt.
A build külön `venv-build` környezetet használ, ezért a csomagokat újra letölti.
A lefordított programot is csak AGPL-3.0 szerint, a forráskóddal együtt add tovább.
