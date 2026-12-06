"""API e interfaz web para clasificar imágenes CIFAR-10 con ONNX Runtime."""

import io
import logging
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, ImageOps
from starlette.formparsers import MultiPartParser

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "models" / "mobilenetv2_fp32.onnx"
MODEL_VERSION = "v1.0-onnx-fp32"

# El orden corresponde al índice de salida del modelo (orden oficial de CIFAR-10).
CLASES = [
    "avión", "automóvil", "pájaro", "gato", "ciervo",
    "perro", "rana", "caballo", "barco", "camión",
]

FORMATOS = ("JPEG", "PNG", "WEBP")
TIPOS_PERMITIDOS = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
# Algunos clientes no declaran el tipo real: en ese caso decide el contenido.
TIPOS_GENERICOS = {"", "application/octet-stream"}

MAX_BYTES = 5 * 1024 * 1024
MAX_CUERPO = MAX_BYTES + 64 * 1024  # margen para las cabeceras multipart
MAX_DESCARTE = 4 * MAX_BYTES  # tope de lectura de un cuerpo ya rechazado
MAX_PIXELES = 25_000_000  # evita "bombas" de descompresión

MSG_TAMANO = "La imagen supera el tamaño máximo de 5 MB."
MSG_TIPO = "Formato no soportado. Usa una imagen JPEG, PNG o WEBP."
MSG_CORRUPTO = "El archivo está corrupto o no es una imagen JPEG, PNG o WEBP válida."

# Starlette vuelca a un temporal en disco los archivos de más de 1 MB. Con este
# umbral, cualquier archivo que pase el límite de tamaño permanece en memoria.
MultiPartParser.spool_max_size = MAX_CUERPO

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("cifar10")


def cargar_modelo() -> ort.InferenceSession:
    opciones = ort.SessionOptions()
    # En contenedores con CPU limitada, usar todos los núcleos del host es más lento.
    opciones.intra_op_num_threads = 2
    sesion = ort.InferenceSession(
        str(MODEL_PATH), sess_options=opciones, providers=["CPUExecutionProvider"]
    )
    logger.info("Modelo cargado: %s (%s)", MODEL_PATH.name, MODEL_VERSION)
    return sesion


# Se carga una sola vez; si falta el modelo, el servicio no arranca.
session = cargar_modelo()
INPUT_NAME = session.get_inputs()[0].name


class LimiteCuerpoMiddleware:
    """Corta los cuerpos demasiado grandes antes de que se procese el formulario."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)

        cuerpo = bytearray()
        total = 0
        while True:
            mensaje = await receive()
            if mensaje["type"] == "http.disconnect":
                return
            parte = mensaje.get("body", b"")
            total += len(parte)
            # Al exceder el límite se sigue leyendo un poco, sin guardar nada, para
            # que el cliente reciba el 413 en vez de una conexión cortada.
            if total <= MAX_CUERPO:
                cuerpo += parte
            else:
                cuerpo.clear()
            if not mensaje.get("more_body", False) or total > MAX_DESCARTE:
                break

        if total > MAX_CUERPO:
            logger.warning("Petición rechazada (413): cuerpo demasiado grande")
            respuesta = JSONResponse({"detail": MSG_TAMANO}, status_code=413)
            return await respuesta(scope, receive, send)

        entregado = False

        async def reenviar():
            nonlocal entregado
            if entregado:
                return await receive()
            entregado = True
            return {"type": "http.request", "body": bytes(cuerpo), "more_body": False}

        await self.app(scope, reenviar, send)


app = FastAPI(title="Clasificador CIFAR-10", version=MODEL_VERSION)
app.add_middleware(LimiteCuerpoMiddleware)


@app.exception_handler(RequestValidationError)
async def peticion_invalida(request: Request, exc: RequestValidationError):
    logger.warning("Petición rechazada (400): falta el campo 'file'")
    return JSONResponse(
        {"detail": "Debes enviar una imagen en el campo 'file' (multipart/form-data)."},
        status_code=400,
    )


def rechazar(codigo: int, mensaje: str) -> HTTPException:
    logger.warning("Petición rechazada (%d): %s", codigo, mensaje)
    return HTTPException(status_code=codigo, detail=mensaje)


def leer_imagen(datos: bytes, tipo: str) -> Image.Image:
    """Valida el archivo y devuelve la imagen decodificada, en RGB."""
    if tipo not in TIPOS_PERMITIDOS | TIPOS_GENERICOS:
        raise rechazar(415, MSG_TIPO)
    if len(datos) > MAX_BYTES:
        raise rechazar(413, MSG_TAMANO)
    if not datos:
        raise rechazar(400, "El archivo está vacío.")

    try:
        imagen = Image.open(io.BytesIO(datos), formats=FORMATOS)
    except Image.DecompressionBombError:
        raise rechazar(413, "La imagen supera los 25 megapíxeles.") from None
    except Exception:
        # Sin tipo declarado no se puede afirmar que fuera una imagen: es un 415.
        if tipo in TIPOS_GENERICOS:
            raise rechazar(415, MSG_TIPO) from None
        raise rechazar(400, MSG_CORRUPTO) from None

    if imagen.width * imagen.height > MAX_PIXELES:
        raise rechazar(413, "La imagen supera los 25 megapíxeles.")

    try:
        imagen.load()  # decodifica todo: detecta archivos truncados
        imagen = ImageOps.exif_transpose(imagen)
        if imagen.mode.startswith("I"):  # PNG en grises de 16 bits
            imagen = Image.fromarray((np.asarray(imagen) / 257).astype(np.uint8))
        if imagen.has_transparency_data:
            imagen = imagen.convert("RGBA")
            fondo = Image.new("RGBA", imagen.size, "white")
            imagen = Image.alpha_composite(fondo, imagen)
        return imagen.convert("RGB")
    except Exception:
        raise rechazar(400, MSG_CORRUPTO) from None


def preprocesar(imagen: Image.Image) -> np.ndarray:
    """Tensor float32 (1, 32, 32, 3) en [0, 255]; el grafo ONNX hace el resto."""
    imagen = imagen.resize((32, 32), Image.Resampling.BICUBIC)
    return np.asarray(imagen, dtype=np.float32)[np.newaxis]


def inferir(tensor: np.ndarray) -> np.ndarray:
    """Devuelve las probabilidades de las 10 clases."""
    return session.run(None, {INPUT_NAME: tensor})[0][0]


@app.get("/", include_in_schema=False)
def interfaz():
    return FileResponse(BASE_DIR / "index.html", media_type="text/html")


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


# "def" (no async): la inferencia corre en un hilo y no bloquea el servidor.
@app.post("/predict")
def predict(file: UploadFile = File(description="Imagen JPEG, PNG o WEBP (máx. 5 MB)")):
    datos = file.file.read()
    tipo = (file.content_type or "").split(";")[0].strip().lower()

    inicio = time.perf_counter()
    probabilidades = inferir(preprocesar(leer_imagen(datos, tipo)))
    latencia_ms = round((time.perf_counter() - inicio) * 1000, 2)

    top_3 = [
        {"clase": CLASES[i], "confianza": round(float(probabilidades[i]), 4)}
        for i in np.argsort(probabilidades)[::-1][:3]
    ]
    logger.info(
        "Predicción: clase=%s confianza=%.4f bytes=%d latencia_ms=%.2f",
        top_3[0]["clase"], top_3[0]["confianza"], len(datos), latencia_ms,
    )
    return {
        "clase_predicha": top_3[0]["clase"],
        "confianza": top_3[0]["confianza"],
        "top_3": top_3,
        "latencia_ms": latencia_ms,
    }
