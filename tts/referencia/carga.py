"""N pedidos de streaming a la vez (voces y frases distintas): primer audio y total de cada uno.
  python carga.py PUERTO N [prefijo_wav] [cada_ms]   (cada_ms: llegadas escalonadas; el primer audio se mide desde la llegada)
"""
import base64, http.client, json, sys, threading, time, wave
from pathlib import Path

puerto, n = int(sys.argv[1]), int(sys.argv[2])
pref = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
cada = float(sys.argv[4]) / 1000 if len(sys.argv) > 4 else 0.0
VOCES = ["my_voice", "my_voice", "my_voice", "my_voice"]
FRASES = [
    "Buenas tardes, señor. El motor de transcripción ya atiende varios pedidos a la vez.",
    "Le recuerdo que mañana a las nueve tiene la reunión con el equipo de Swapps.",
    "El resumen de hoy: tres correos importantes, un pago pendiente y ninguna alerta de las cámaras.",
    "Ya terminé de ordenar la biblioteca; dejé en la papelera los duplicados que encontré.",
    "La temperatura en la sala es de veintidós grados y la humedad está normal.",
    "Señor, la descarga del modelo terminó y el banco de pruebas está listo para empezar.",
    "Su próxima clase de japonés queda para el jueves, como lo pidió.",
    "El gasto del supermercado ya quedó registrado en la cuenta de Viviana.",
]
refs = {}
for v in set(VOCES):
    d = Path("voices") / v
    refs[v] = {"audio": base64.b64encode((d / "ref.wav").read_bytes()).decode(),
               "text": json.loads((d / "voice.json").read_text()).get("ref_text", "")}
res = [None] * n

def uno(i, t0):
    time.sleep(i * cada)
    t0 = time.perf_counter()
    body = json.dumps({"text": FRASES[i % len(FRASES)], "seed": 100 + i, "references": [refs[VOCES[i % len(VOCES)]]]})
    c = http.client.HTTPConnection("127.0.0.1", puerto, timeout=600)
    c.request("POST", "/v1/tts_stream", body, {"Content-Type": "application/json"})
    r = c.getresponse()
    datos, primero, llegadas = b"", None, []
    while True:
        b = r.read1(65536)
        if not b:
            break
        datos += b
        ahora = time.perf_counter() - t0
        if primero is None and len(datos) > 44:
            primero = ahora
        llegadas.append((ahora, max(0, len(datos) - 44) / 48000))
    total = time.perf_counter() - t0
    pcm = datos[44:]
    # reproducción en vivo desde el primer audio: cada vez que llega algo, ¿ya se había acabado lo anterior?
    reloj, sonado, corte = primero, 0.0, 0.0
    antes = 0.0
    for t, acum in llegadas:
        fin_previo = reloj + (antes - sonado)  # cuándo se acaba lo que había
        if t > fin_previo and antes > 0:
            corte += t - fin_previo
            reloj, sonado = t, antes
        antes = acum
    res[i] = (primero, total, len(pcm) / 48000, corte)
    if pref:
        with wave.open(f"{pref}_{i}.wav", "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)

t0 = time.perf_counter()
hs = [threading.Thread(target=uno, args=(i, t0)) for i in range(n)]
[h.start() for h in hs]; [h.join() for h in hs]
fin = time.perf_counter() - t0
audio = sum(r[2] for r in res)
for i, (p, t, a, c) in enumerate(res):
    print(f"  {i}: primer audio {p*1000:5.0f} ms, total {t:5.2f} s, {a:4.1f} s de audio, cortes {c*1000:4.0f} ms")
pr = sorted(r[0] for r in res)
print(f"N={n}: cortes en total {sum(r[3] for r in res)*1000:.0f} ms (peor voz {max(r[3] for r in res)*1000:.0f} ms); primer audio mediana {pr[n//2]*1000:.0f} ms, peor {pr[-1]*1000:.0f} ms; todo en {fin:.2f} s para {audio:.1f} s de audio → {audio/fin:.1f}× tiempo real")
