"""
ANDES-DT API — backend FastAPI que expone como endpoints REST la misma
lógica que tenía tu app Streamlit (búsqueda STAC, preview, recorte,
segmentación por reglas y gemelo digital 3D).

Correr localmente:
    pip install -r requirements.txt
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Desde el emulador Android, la app Flutter debe apuntar a http://10.0.2.2:8000
Desde un celular físico, a la IP local de tu PC, ej. http://192.168.1.50:8000
"""

import io
import base64
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds, Window
from rasterio.enums import Resampling

from pystac_client import Client

import plotly.graph_objects as go
from scipy.ndimage import distance_transform_edt, gaussian_filter
from PIL import Image
import matplotlib.colors as mcolors

app = FastAPI(title="ANDES-DT API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CATALOG_URL = "https://earth-search.aws.element84.com/v1"
PREVIEW_MAX_DIM = 900
NIVEL_LAGO = 3807.21


# ============================================================
# Esquemas (equivalentes a los parámetros que usabas en Streamlit)
# ============================================================
class SearchRequest(BaseModel):
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float
    fecha_inicio: str
    fecha_fin: str
    nubosidad_max: int = 10


class PreviewRequest(BaseModel):
    visual_href: str
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float


class WindowInfo(BaseModel):
    col_off: float
    row_off: float
    w_full: float
    h_full: float


class CropRequest(BaseModel):
    visual_href: str
    window_info: WindowInfo
    cx: float
    cy: float
    size: float


# ============================================================
# Helpers (idénticos en espíritu a las funciones de tu Streamlit)
# ============================================================
def png_bytes_from_rgb01(rgb01: np.ndarray) -> bytes:
    arr8 = (np.clip(rgb01, 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr8).save(buf, format="PNG")
    return buf.getvalue()


def rgb01_from_png_bytes(data: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return np.asarray(img).astype(np.float32) / 255.0


def calcular_mascara(chip: np.ndarray) -> np.ndarray:
    """Segmentación por reglas: brillo + exceso de verde (la que de verdad
    se usaba en tu app; el U-Net original no afectaba el resultado)."""
    R, G, B = chip[:, :, 0], chip[:, :, 1], chip[:, :, 2]
    brillo = (R + G + B) / 3.0
    exceso_verde = 2 * G - R - B
    mask = np.zeros(chip.shape[:2], dtype=np.uint8)

    mask_agua = (brillo < 0.35) & (B > R * 0.8)
    mask[mask_agua] = 1

    mask_veg = (exceso_verde > 0.04) & (brillo > 0.15) & (~mask_agua)
    mask[mask_veg] = 2
    return mask


def mascara_a_png_bytes(mask: np.ndarray) -> bytes:
    cmap = mcolors.ListedColormap(['#d2b48c', '#1e90ff', '#228b22'])
    norm = mcolors.Normalize(vmin=0, vmax=2)
    rgba = (cmap(norm(mask)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    return buf.getvalue()


def construir_malla_y_figura(chip: np.ndarray, mask: np.ndarray):
    tierra_mask = (mask != 1)
    distancia_al_agua = distance_transform_edt(tierra_mask)
    pendiente_costera = distancia_al_agua * 0.6
    textura_terreno = gaussian_filter(chip[:, :, 1], sigma=3) * 10.0
    malla = NIVEL_LAGO + pendiente_costera + textura_terreno
    malla[mask == 1] = NIVEL_LAGO

    chip_8bit = (np.clip(chip, 0, 1) * 255).astype(np.uint8)
    img_pil = Image.fromarray(chip_8bit)
    img_quant = img_pil.convert('P', palette=Image.ADAPTIVE, colors=256)
    palette = img_quant.getpalette() or []
    if len(palette) < 768:
        palette = palette + [0] * (768 - len(palette))

    colorscale = []
    for i in range(256):
        r, g, b = palette[i * 3: i * 3 + 3]
        hex_color = '#0A4A7A' if i == 255 else f'#{r:02x}{g:02x}{b:02x}'
        colorscale.append([i / 255.0, hex_color])

    surfacecolor = np.array(img_quant, dtype=np.float64)
    surfacecolor[mask == 1] = 255

    fig3d = go.Figure(data=[go.Surface(
        z=malla, surfacecolor=surfacecolor,
        colorscale=colorscale, cmin=0, cmax=255, showscale=False,
        lighting=dict(ambient=0.8, diffuse=0.8, fresnel=0.1, specular=0.0, roughness=1.0),
        lightposition=dict(x=0, y=0, z=5000),
    )])
    fig3d.update_layout(
        title=dict(text='ANDES-DT: Gemelo Digital 3D', font=dict(color='#00FFCC', size=20)),
        template="plotly_dark", autosize=False, width=1000, height=750,
        margin=dict(l=0, r=0, b=0, t=50),
        scene=dict(
            xaxis=dict(visible=False), yaxis=dict(visible=False),
            zaxis=dict(visible=False, range=[3800, float(np.max(malla)) + 10]),
            camera=dict(eye=dict(x=1.3, y=-1.3, z=0.4)),
            aspectratio=dict(x=1, y=1, z=0.2),
        ),
    )
    return malla, fig3d


def exportar_malla_obj(malla: np.ndarray, chip_8bit: np.ndarray) -> bytes:
    h, w = malla.shape
    ys, xs = np.mgrid[0:h, 0:w]
    rgb = (chip_8bit.astype(np.float64) / 255.0).reshape(-1, 3)
    vertices = np.column_stack([xs.ravel(), ys.ravel(), malla.ravel(), rgb])
    v_lines = "v " + np.array([" ".join(f"{val:.3f}" for val in row) for row in vertices])
    v_block = "\n".join(v_lines)

    idx = np.arange(h * w).reshape(h, w) + 1
    i0 = idx[:-1, :-1].ravel(); i1 = idx[:-1, 1:].ravel()
    i2 = idx[1:, :-1].ravel(); i3 = idx[1:, 1:].ravel()
    faces_a = np.column_stack([i0, i1, i3])
    faces_b = np.column_stack([i0, i3, i2])
    faces = np.vstack([faces_a, faces_b])
    f_lines = "f " + np.array([" ".join(map(str, row)) for row in faces])
    f_block = "\n".join(f_lines)

    return (v_block + "\n" + f_block).encode("utf-8")


# ============================================================
# Endpoints
# ============================================================
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search")
def search(req: SearchRequest):
    try:
        client = Client.open(CATALOG_URL)
        bbox = [req.min_lon, req.min_lat, req.max_lon, req.max_lat]
        result = client.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime=f"{req.fecha_inicio}/{req.fecha_fin}",
            query={"eo:cloud_cover": {"lt": req.nubosidad_max}},
        )
        items = list(result.items())
        resumen = []
        for it in items:
            resumen.append({
                "id": it.id,
                "datetime": str(it.datetime),
                "cloud_cover": it.properties.get("eo:cloud_cover"),
                "visual_href": it.assets["visual"].href,
                "thumbnail_href": (
                    it.assets["thumbnail"].href if "thumbnail" in it.assets else it.assets["visual"].href
                ),
            })
        resumen.sort(key=lambda x: (x["cloud_cover"] if x["cloud_cover"] is not None else 999))
        return {"items": resumen}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/preview")
def preview(req: PreviewRequest):
    try:
        bbox = [req.min_lon, req.min_lat, req.max_lon, req.max_lat]
        with rasterio.open(req.visual_href) as src:
            bbox_utm = transform_bounds("EPSG:4326", src.crs, *bbox)
            window = from_bounds(*bbox_utm, src.transform)
            w_full, h_full = window.width, window.height
            escala = min(1.0, PREVIEW_MAX_DIM / max(w_full, h_full))
            out_h = max(1, int(round(h_full * escala)))
            out_w = max(1, int(round(w_full * escala)))
            preview_arr = src.read(
                [1, 2, 3], window=window, out_shape=(3, out_h, out_w),
                resampling=Resampling.bilinear,
            )
            preview_arr = np.moveaxis(preview_arr, 0, -1).astype(np.float32)
            p2, p98 = np.percentile(preview_arr, (2, 98))
            preview_arr = np.clip((preview_arr - p2) / max(p98 - p2, 1e-6), 0, 1)
            window_info = {
                "col_off": window.col_off, "row_off": window.row_off,
                "w_full": w_full, "h_full": h_full,
            }
        png = png_bytes_from_rgb01(preview_arr)
        return {
            "preview_png_base64": base64.b64encode(png).decode(),
            "window_info": window_info,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/crop")
def crop(req: CropRequest):
    try:
        size_int = int(round(req.size))
        col_ini = req.window_info.col_off + (req.cx - req.size / 2)
        row_ini = req.window_info.row_off + (req.cy - req.size / 2)
        chip_window = Window(int(round(col_ini)), int(round(row_ini)), size_int, size_int)
        with rasterio.open(req.visual_href) as src:
            chip = src.read([1, 2, 3], window=chip_window, boundless=True, fill_value=0)
        chip = np.moveaxis(chip, 0, -1).astype(np.float32)
        p2, p98 = np.percentile(chip, (2, 98))
        chip = np.clip((chip - p2) / max(p98 - p2, 1e-6), 0, 1)
        png = png_bytes_from_rgb01(chip)
        return Response(content=png, media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/process")
async def process(chip_png: UploadFile = File(...)):
    try:
        data = await chip_png.read()
        chip = rgb01_from_png_bytes(data)
        mask = calcular_mascara(chip)
        total = mask.size
        pct_agua = 100 * float(np.sum(mask == 1)) / total
        pct_veg = 100 * float(np.sum(mask == 2)) / total
        pct_suelo = 100 - pct_agua - pct_veg
        mask_png = mascara_a_png_bytes(mask)
        return {
            "stats": {"agua": pct_agua, "vegetacion": pct_veg, "suelo_urbano": pct_suelo},
            "mask_png_base64": base64.b64encode(mask_png).decode(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/export/html")
async def export_html(chip_png: UploadFile = File(...)):
    try:
        data = await chip_png.read()
        chip = rgb01_from_png_bytes(data)
        mask = calcular_mascara(chip)
        _, fig3d = construir_malla_y_figura(chip, mask)
        html = fig3d.to_html(include_plotlyjs="cdn", full_html=True)
        return Response(content=html, media_type="text/html")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/export/obj")
async def export_obj(chip_png: UploadFile = File(...)):
    try:
        data = await chip_png.read()
        chip = rgb01_from_png_bytes(data)
        mask = calcular_mascara(chip)
        malla, _ = construir_malla_y_figura(chip, mask)
        chip_8bit = (np.clip(chip, 0, 1) * 255).astype(np.uint8)
        obj_bytes = exportar_malla_obj(malla, chip_8bit)
        return Response(content=obj_bytes, media_type="text/plain")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/export/mask_npy")
async def export_mask_npy(chip_png: UploadFile = File(...)):
    try:
        data = await chip_png.read()
        chip = rgb01_from_png_bytes(data)
        mask = calcular_mascara(chip)
        buf = io.BytesIO()
        np.save(buf, mask)
        return Response(content=buf.getvalue(), media_type="application/octet-stream")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))