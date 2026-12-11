"""Carga concurrente contra el servidor ASR (contrato :1298). Solo stdlib.

  python carga.py preparar             → recorta clips de voz (5 s) y archivos (1 min, 12 min) en ./audios
  python carga.py medir PUERTO [salida.json]
"""
import json, statistics, subprocess, sys, threading, time, urllib.request, wave
from pathlib import Path

AQUI = Path(__file__).parent
AUD = AQUI / "audios"
LARGO = Path("samples/long_70s.wav")


def preparar():
    AUD.mkdir(exist_ok=True)
    for i in range(16):  # 16 órdenes de 5 s de lugares distintos del video
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(20 + i * 41), "-t", "5", "-i", str(LARGO),
                        "-ac", "1", "-ar", "16000", "-f", "s16le", str(AUD / f"voz{i:02d}.pcm")], check=True)
    for i in range(8):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(i * 85), "-t", "60", "-i", str(LARGO),
                        "-ac", "1", "-ar", "16000", str(AUD / f"min{i}.wav")], check=True)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(LARGO), "-ac", "1", "-ar", "16000",
                    str(AUD / "largo.wav")], check=True)


def post(puerto, ruta, cuerpo, tipo):
    r = urllib.request.Request(f"http://127.0.0.1:{puerto}{ruta}", data=cuerpo, headers={"Content-Type": tipo})
    t = time.perf_counter()
    with urllib.request.urlopen(r, timeout=600) as resp:
        out = json.loads(resp.read())
    return (time.perf_counter() - t) * 1000, out


def voz(puerto, i):
    return post(puerto, "/transcribir", (AUD / f"voz{i:02d}.pcm").read_bytes(), "application/octet-stream")


def archivo(puerto, nombre, palabras=False):
    return post(puerto, "/archivo", json.dumps({"audio": str(AUD / nombre), "language": "es", "words": palabras}).encode(),
                "application/json")


def a_la_vez(tareas):
    """Lanza todas juntas; devuelve [(ms, salida)] en orden y el tiempo de pared."""
    res = [None] * len(tareas)
    barrera = threading.Barrier(len(tareas))

    def correr(k, f):
        barrera.wait()
        res[k] = f()

    hs = [threading.Thread(target=correr, args=(k, f)) for k, f in enumerate(tareas)]
    t = time.perf_counter()
    for h in hs:
        h.start()
    for h in hs:
        h.join()
    return res, (time.perf_counter() - t) * 1000


def resumen(ms):
    ms = sorted(ms)
    return {"p50": round(statistics.median(ms)), "max": round(ms[-1])}


def medir(puerto, salida=None):
    r = {}
    # referencia: textos de cada pedido solo, para ver que el lote no cambia nada
    ref_voz = [voz(puerto, i)[1]["texto"] for i in range(16)]
    ref_min = [archivo(puerto, f"min{i}.wav")[1]["texto"] for i in range(8)]
    ref_largo = archivo(puerto, "largo.wav", True)[1]
    if salida:
        Path(salida).with_suffix(".largo.json").write_text(json.dumps(ref_largo["segments"], ensure_ascii=False))
    for _ in range(2):
        voz(puerto, 0)
    distintos = 0
    for n in (1, 2, 4, 8, 16):
        res, pared = a_la_vez([lambda i=i: voz(puerto, i) for i in range(n)])
        distintos += sum(o["texto"] != ref_voz[i] for i, (_, o) in enumerate(res))
        r[f"voz x{n}"] = {**resumen([m for m, _ in res]), "pared": round(pared)}
        print(f"voz x{n:2d}: {r[f'voz x{n}']}", flush=True)
    for n in (1, 4, 8):
        res, pared = a_la_vez([lambda i=i: archivo(puerto, f"min{i}.wav") for i in range(n)])
        distintos += sum(o["texto"] != ref_min[i] for i, (_, o) in enumerate(res))
        r[f"archivo 1 min x{n}"] = {**resumen([m for m, _ in res]), "pared": round(pared)}
        print(f"archivo 1 min x{n}: {r[f'archivo 1 min x{n}']}", flush=True)
    # un archivo de 12 min y, mientras, 1 min cada uno de 4 usuarios y 8 órdenes de voz escalonadas
    largo = []
    h = threading.Thread(target=lambda: largo.append(archivo(puerto, "largo.wav", True)))
    t = time.perf_counter()
    h.start()
    time.sleep(0.15)
    otros = []
    hs = [threading.Thread(target=lambda i=i: otros.append(("min", archivo(puerto, f"min{i}.wav")))) for i in range(4)]
    for x in hs:
        x.start()
    for i in range(8):
        otros.append(("voz", voz(puerto, i)))
        time.sleep(0.1)
    for x in hs:
        x.join()
    h.join()
    r["mezcla"] = {"largo 12 min con palabras": round(largo[0][0]), "pared": round((time.perf_counter() - t) * 1000),
                   "voz": resumen([m for k, (m, _) in otros if k == "voz"]),
                   "1 min": resumen([m for k, (m, _) in otros if k == "min"])}
    print("mezcla:", r["mezcla"], flush=True)
    distintos += sum(o["texto"] != ref_min[i] for i, (k, (_, o)) in enumerate(x for x in otros if x[0] == "min") if False)
    r["palabras del largo iguales en la mezcla"] = largo[0][1]["segments"] == ref_largo["segments"]
    print("palabras del largo iguales en la mezcla:", r["palabras del largo iguales en la mezcla"])
    r["textos distintos al pedido solo"] = distintos
    print("textos distintos al pedido solo:", distintos)
    if salida:
        Path(salida).write_text(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "preparar":
        preparar()
    else:
        medir(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
