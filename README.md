# ANDES-DT — Backend (Servicio en la nube)

## 1. Descripción general

Este componente es el servicio en la nube de **ANDES-DT**, la aplicación que construye un gemelo
digital tridimensional de un tramo de la Bahía de Puno (Lago Titicaca) a partir de imágenes
satelitales Sentinel-2 o de imágenes propias en alta resolución.

El servicio concentra todo el procesamiento geoespacial y de imágenes de la aplicación. Esto se
debe a una razón técnica concreta: la lectura eficiente de imágenes satelitales (formato
*Cloud-Optimized GeoTIFF*, leyendo solo la ventana de píxeles necesaria sin descargar la escena
completa) depende de la librería GDAL a través de `rasterio`, que no tiene una implementación
equivalente para Dart ni para entornos móviles. Por eso, este procesamiento —junto con la consulta
al catálogo STAC, la segmentación y la generación de la malla 3D— vive aquí y no en el cliente
móvil.

El proyecto surgió como un prototipo de escritorio en Python/Streamlit, y este servicio conserva
esa lógica de análisis, ahora expuesta como una API consumida por la app Flutter.

## 2. Responsabilidades

El servicio está construido en Python con **FastAPI** y expone como API cada etapa del flujo de
trabajo:

| Responsabilidad | Herramienta |
|---|---|
| Consultar el catálogo STAC de Sentinel-2 | `pystac-client` |
| Leer ventanas específicas de imágenes GeoTIFF remotas sin descargarlas completas | `rasterio` + GDAL |
| Reproyectar coordenadas geográficas a la proyección nativa de la imagen | `rasterio.warp` |
| Cálculo de la segmentación por reglas espectrales | `numpy` |
| Cálculo de distancia al agua y textura del terreno para la malla 3D | `scipy.ndimage` |
| Codificación/decodificación de imágenes PNG | `Pillow` |
| Paleta de colores de la máscara de clasificación | `matplotlib` |
| Construcción del modelo 3D interactivo | `plotly` |
| Empaquetado reproducible con todas las dependencias de sistema (GDAL) | `Docker` |

## 3. Etapas del procesamiento

### 3.1 Búsqueda de escenas Sentinel-2
Dado un área de estudio (bounding box en longitud/latitud), un rango de fechas y un porcentaje
máximo de nubosidad, el servicio consulta el catálogo público STAC (SpatioTemporal Asset Catalog)
de Sentinel-2 nivel L2A alojado por Element84/AWS, y devuelve las escenas disponibles ordenadas
por menor nubosidad.

### 3.2 Vista previa
Para cada escena elegida, el servicio genera una vista previa liviana: reproyecta el área de
interés, lee una versión reducida de la imagen y la devuelve junto con la información geométrica
de la ventana (desplazamientos y dimensiones en píxeles), de modo que cargue rápido en el cliente.

### 3.3 Recorte en resolución nativa
Al confirmar la posición y el tamaño del recorte (entre 64 y 4096 píxeles de lado), el servicio lee
esa ventana exacta de la imagen en resolución nativa del satélite (o de la imagen propia recibida)
y la devuelve como PNG. Esto evita tener que descargar la escena satelital completa, que puede
pesar cientos de megabytes.

### 3.4 Clasificación de cobertura (segmentación)
El recorte se analiza píxel a píxel con dos criterios espectrales simples y explicables:

- **Brillo promedio** de los tres canales RGB, para distinguir superficies de agua (más oscuras)
  de superficies terrestres.
- **Índice de exceso de verde** (`2G − R − B`), un indicador clásico de teledetección para
  resaltar vegetación.

Con esos dos criterios se etiqueta cada píxel en una de tres clases: **agua**, **totoral /
bofedal** (vegetación) o **suelo / urbano**. El servicio devuelve la máscara de colores
correspondiente y los porcentajes de cobertura de cada clase sobre el recorte total.

> **Nota sobre el modelo de aprendizaje automático:** la versión original en Streamlit
> inicializaba un modelo U-Net (`segmentation_models_pytorch`) con pesos preentrenados en
> ImageNet, pero su salida no se utilizaba en ningún cálculo posterior — la clasificación real
> siempre provino de las reglas espectrales descritas arriba. Por esa razón, el servicio actual no
> incluye ese modelo; se documenta como un punto de extensión futura si se entrena un modelo de
> segmentación real sobre datos etiquetados de la zona.

### 3.5 Gemelo digital 3D
A partir de la máscara de agua, el servicio calcula —mediante una transformada de distancia— qué
tan lejos está cada píxel de tierra del cuerpo de agua más cercano; esa distancia se traduce en una
pendiente costera sintética. A esto se le suma una textura de relieve derivada de variaciones
locales del canal verde de la imagen (suavizada con un filtro gaussiano), simulando micro-relieve
del terreno.

El resultado es una **malla de elevación** coloreada con la imagen satelital real (recortada)
proyectada como textura, renderizada como una superficie 3D interactiva.

Es importante precisar que esta elevación es una **aproximación visual/ilustrativa** basada en
reglas heurísticas, no una elevación topográfica medida (no proviene de un DEM/LiDAR real).

### 3.6 Exportación
Bajo demanda, el servicio genera cada uno de los formatos exportables a partir del mismo recorte:

- Modelo 3D interactivo en **HTML** (autocontenido, se abre en cualquier navegador).
- Modelo 3D como archivo **OBJ**, compatible con Blender, MeshLab u otros editores 3D.
- Recorte original y máscara de segmentación como **PNG**.
- Máscara de clasificación cruda como arreglo **NumPy (.npy)**, para análisis posterior en Python.

## 4. Flujo de datos

1. Recibe área, fechas y nubosidad → consulta STAC y devuelve la lista de escenas con sus
   metadatos y enlaces de vista previa.
2. Recibe la escena elegida → reproyecta el área de interés, lee una versión reducida de la imagen
   y la devuelve junto con la información geométrica de la ventana.
3. Recibe la posición y tamaño del recorte → lee esa ventana exacta en resolución nativa y la
   devuelve como PNG.
4. Recibe el recorte → responde con la máscara de colores y los porcentajes de cobertura.
5. Recibe una petición de vista 3D o descarga → reconstruye la malla de elevación y genera el
   formato solicitado (HTML, OBJ o NPY).

El servicio no almacena estado entre llamadas: cada exportación es independiente y reproducible a
partir del mismo recorte enviado.

## 5. Estructura del proyecto

```
Andes TD - Python/
├── main.py            # Endpoints y lógica de geoprocesamiento
├── requirements.txt
├── Dockerfile          # Empaquetado con GDAL incluido
└── .dockerignore
```

## 6. Limitaciones conocidas

- La elevación del gemelo digital 3D es una aproximación visual basada en reglas (distancia al
  agua + textura derivada de la imagen), no una medición topográfica real.
- La clasificación de cobertura usa reglas espectrales simples, no un modelo entrenado; es
  adecuada como primera aproximación visual, no como insumo de precisión científica.
- El servicio no implementa autenticación; está pensado como backend privado de la app móvil, no
  como una API pública abierta.

## 7. Trabajo futuro

- Reemplazar la segmentación por reglas por un modelo de segmentación entrenado sobre datos
  etiquetados reales de la bahía.
- Incorporar un modelo de elevación digital (DEM) real en lugar de la aproximación sintética.
- Migrar la exportación 3D hacia formatos más adecuados para visores nativos (por ejemplo `.glb`),
  reduciendo la dependencia del `WebView` en el cliente.

## 8. Instalación y ejecución

El servicio se ejecuta localmente con:

```
pip install -r requirements.txt
uvicorn main:app --reload
```

También puede desplegarse mediante el `Dockerfile` incluido en cualquier proveedor con soporte de
contenedores (Render, Railway, Fly.io, entre otros).

Una vez desplegado, la URL resultante debe configurarse en el cliente móvil, en la variable
`ApiConfig.baseUrl` de `appsemillero/lib/api_service.dart`.
