import io
import tempfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.main import CLASES, MAX_BYTES, MODEL_VERSION, app, inferir, session

client = TestClient(app)


def imagen_sintetica(formato="PNG", modo="RGB", tamano=(120, 80)) -> bytes:
    imagen = Image.new("RGB", tamano, (90, 160, 230))
    ImageDraw.Draw(imagen).ellipse((30, 20, 90, 60), fill=(200, 60, 40))
    buffer = io.BytesIO()
    imagen.convert(modo).save(buffer, format=formato)
    return buffer.getvalue()


def enviar(datos: bytes, nombre="foto.png", tipo="image/png"):
    return client.post("/predict", files={"file": (nombre, datos, tipo)})


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": MODEL_VERSION}
    assert MODEL_VERSION == "v1.0-onnx-fp32"


def test_interfaz_web():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Clasificador CIFAR-10" in r.text


def test_modelo_onnx_carga_y_devuelve_probabilidades():
    entrada = session.get_inputs()[0]
    assert entrada.type == "tensor(float)"
    assert entrada.shape[1:] == [32, 32, 3]

    probabilidades = inferir(np.full((1, 32, 32, 3), 127, dtype=np.float32))
    assert probabilidades.shape == (10,)
    assert (probabilidades >= 0).all()
    assert probabilidades.sum() == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize(
    "formato, modo",
    [("PNG", "RGB"), ("JPEG", "RGB"), ("WEBP", "RGB"),
     ("PNG", "RGBA"), ("PNG", "L"), ("PNG", "P"), ("PNG", "I;16"), ("JPEG", "CMYK")],
)
def test_prediccion_valida(formato, modo):
    r = enviar(imagen_sintetica(formato, modo), tipo=f"image/{formato.lower()}")
    assert r.status_code == 200, r.text
    cuerpo = r.json()
    assert set(cuerpo) == {"clase_predicha", "confianza", "top_3", "latencia_ms"}
    assert cuerpo["clase_predicha"] in CLASES
    assert 0 <= cuerpo["confianza"] <= 1
    assert cuerpo["latencia_ms"] > 0

    top_3 = cuerpo["top_3"]
    assert len(top_3) == 3
    assert top_3[0] == {"clase": cuerpo["clase_predicha"], "confianza": cuerpo["confianza"]}
    confianzas = [p["confianza"] for p in top_3]
    assert confianzas == sorted(confianzas, reverse=True)


def test_rechaza_txt():
    r = enviar(b"esto no es una imagen", "notas.txt", "text/plain")
    assert r.status_code == 415
    assert "JPEG, PNG o WEBP" in r.json()["detail"]


def test_rechaza_gif_disfrazado_de_png():
    assert enviar(imagen_sintetica("GIF")).status_code == 400


@pytest.mark.parametrize(
    "datos",
    [b"basura que no es una imagen", imagen_sintetica("PNG")[:120], imagen_sintetica("JPEG")[:700]],
    ids=["basura", "png_truncado", "jpeg_truncado"],
)
def test_rechaza_archivo_corrupto(datos):
    r = enviar(datos)
    assert r.status_code == 400
    assert "corrupto" in r.json()["detail"]


def test_rechaza_archivo_vacio():
    assert enviar(b"").status_code == 400


def test_rechaza_peticion_sin_archivo():
    r = client.post("/predict")
    assert r.status_code == 400
    assert "file" in r.json()["detail"]


# El primero lo detecta la validación del archivo; el segundo, el middleware.
@pytest.mark.parametrize("tamano", [MAX_BYTES + 1, 2 * MAX_BYTES])
def test_rechaza_archivo_de_mas_de_5_mb(tamano):
    r = enviar(b"0" * tamano)
    assert r.status_code == 413
    assert "5 MB" in r.json()["detail"]


def test_rechaza_demasiados_pixeles():
    assert enviar(imagen_sintetica(tamano=(6000, 5000))).status_code == 413


def test_no_escribe_la_imagen_en_disco(monkeypatch):
    def falla(self):
        raise AssertionError("la imagen se volcó a un archivo temporal")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", falla)
    # Un PNG admite datos tras su final: así se obtiene un archivo válido de 5 MB.
    datos = imagen_sintetica().ljust(MAX_BYTES, b"\0")
    assert enviar(datos).status_code == 200
