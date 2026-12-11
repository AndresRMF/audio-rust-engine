"""Prueba del servidor Rust (o del de Python): /v1/tts_stream mide el primer audio; /v1/tts el total.
  python cliente.py PUERTO salida_prefijo [voz] [texto]
"""
import base64, http.client, json, sys, time
from pathlib import Path

puerto, pref = int(sys.argv[1]), sys.argv[2]
voz = sys.argv[3] if len(sys.argv) > 3 else "my_voice"
texto = sys.argv[4] if len(sys.argv) > 4 else ("Buenas tardes, señor. El motor de transcripción ya atiende varios pedidos a la vez, "
                                               "y ahora vamos a escribir uno propio para la voz.")
vdir = Path("voices") / voz
meta = json.loads((vdir / "voice.json").read_text())
body = json.dumps({"text": texto, "seed": 7, "references": [{"audio": base64.b64encode((vdir / "ref.wav").read_bytes()).decode(),
                                                            "text": meta.get("ref_text", "")}]})
for ruta in ("/v1/tts_stream", "/v1/tts"):
    c = http.client.HTTPConnection("127.0.0.1", puerto, timeout=300)
    t = time.perf_counter()
    c.request("POST", ruta, body, {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        print(ruta, r.status, r.read()[:300]); continue
    datos, primero, trozos = b"", None, 0
    while True:
        b = r.read1(65536) if ruta.endswith("stream") else r.read()
        if not b:
            break
        datos += b; trozos += 1
        if primero is None and len(datos) > 44:
            primero = (time.perf_counter() - t) * 1000
        if not ruta.endswith("stream"):
            break
    total = (time.perf_counter() - t) * 1000
    pcm = datos[44:]
    dur = len(pcm) / 2 / 24000
    out = f"{pref}{'_stream' if ruta.endswith('stream') else ''}.wav"
    import wave
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)
    print(f"{ruta}: primer audio {primero:.0f} ms, total {total:.0f} ms, {dur:.2f} s de audio ({trozos} lecturas) → {out}")
