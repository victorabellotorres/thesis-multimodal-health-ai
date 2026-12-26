# Demostrador: nutrición desde una foto en el Arduino UNO Q

NutriLens es una web servida por la propia placa. Los modelos ONNX estiman masa, energía, grasa, carbohidratos
y proteína en la CPU de la placa. Se puede usar la cámara, subir una foto o elegir uno de los 190 ejemplos.
Cualquiera en la misma WiFi puede entrar desde el móvil y subir una foto.

- **Análisis.** Sin cámara en la placa, la vista inicial muestra la referencia de un ejemplo de Nutrition5k.
  *Analizar plato* ejecuta los modelos seleccionados. Elegir otra foto también lanza el análisis.
  El selector cambia entre las estimaciones y la referencia sin repetir la inferencia. El anillo muestra la
  proporción en gramos de cada macronutriente sobre la suma de los tres. Las kcal del centro son independientes.
  *Comparar* muestra las diferencias con la referencia y permite desplegar los tiempos. Para fotos propias,
  sin referencia, se muestra el error medio en el test de Nutrition5k junto a cada estimación.
- **Modelos.** Selección por modelo o por grupo, con fichas y errores desplegables. Cambiar la selección conserva
  la foto y deja el siguiente análisis listo para ejecutar.
- **Placa.** Telemetría en directo, actividad del servidor, especificaciones y banco de pruebas.
- **Cómo funciona.** Pasos de la última foto analizada, mapas de oclusión precalculados y límites del método.

| Archivo | Qué hace | Dónde corre |
|---|---|---|
| `export_models.py` | Exporta los modelos con una segunda salida (el mapa), los datos de cada modelo, los platos de ejemplo, los mapas de oclusión y el conjunto de medida | portátil (`code/.venv`) |
| `pipeline.py` | De la foto a los cinco valores: recorte, 224 px bicúbico, modelo, imágenes de cada paso | placa |
| `server.py` | La web y la API (`/api/info`, `/api/board`, `/api/stream`, `/api/scan`, `/api/analyse`, `/api/dish/<id>`); carga cada modelo la primera vez que se usa, y al arrancar los de `default_models` | placa |
| `camera.py` | La webcam USB (OpenCV), con la última imagen para la vista previa y los escaneos | placa |
| `bench.py` | Latencia, memoria y error en los 507 platos de test; comprueba que las predicciones son las del portátil | placa (y portátil) |
| `device.py` | Qué máquina es y qué está haciendo (temperatura, carga, núcleos, memoria), leído de `/proc`, `/sys` y el device tree; lo que no se puede leer sale como «—» | placa |
| `deploy.sh` | Copia todo a la placa por USB (ADB) o SSH e instala las dependencias sin internet | portátil |
| `run.sh` | Arranca el servidor (o `./run.sh bench.py`) con las dependencias de `pylib/` | placa |
| `board.sh` | Maneja la placa por USB: `start`, `stop`, `restart`, `status`, `log [-f]`, `shell` | portátil |
| `config.json` | Recorte de la cámara, cámara, hilos, nombre del equipo | placa |
| `web/` | Interfaz sin dependencias externas. Tipografías Bricolage Grotesque e IBM Plex Mono (SIL OFL 1.1, en `web/vendor/fonts/` con sus licencias) | navegador |
| `assets/` | Lo que genera `export_models.py`: pesos e imágenes del dataset, **fuera de Git** | placa |

## Pasos

1. **Exportar (portátil, desde `code/`), un modelo por proceso para no llenar la memoria:**
   `for k in mobilenetv2 dinov2_s ...; do OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 .venv/bin/python demo/export_models.py --only $k; done`
   - La lista de modelos está en `MODELS` de `export_models.py`: los 13 backbones de Nutrition5k con la receta, DINOv2-S
     destilado y las variantes entrenadas con OmniFood8K y NV-Real.
   - Cada llamada añade su modelo a `assets/models.json` y comprueba que el ONNX da lo mismo que PyTorch.
   - `.venv/bin/python demo/export_models.py --other-examples` añade a `assets/dishes.json` los ejemplos que enseñan
     los límites medidos, cada uno con su valor real: los seis platos de test que fallan los siete finalistas, una
     foto de cada serie del test de OmniFood8K (105) y una de cada plato de la validación de NutritionVerse-Real (67),
     con ningún modelo entrenado en ellas. Copia el JPEG original de cada foto, sin volver a comprimirlo (9,9 MB en
     total), y no ejecuta ningún modelo. Hay que repetirlo después de exportar modelos, porque `write_examples`
     reescribe `dishes.json` con los doce platos de test.
   - DINOv2-L (`--only dinov2_l`, 1,2 GB) dejó sin memoria el portátil el 2026-11-29, así que se exportó en un pod de
     CPU de RunPod (2026-12-01): mismo script y mismas versiones de torch, timm, onnx y onnxruntime que el portátil,
     con `OMP_NUM_THREADS` igual a los núcleos del pod (si no, onnxruntime ve los del servidor entero).
2. **Copiar e instalar:** con la placa conectada por USB, `bash demo/deploy.sh adb`. Por WiFi, primero
   `ssh-copy-id -i ~/.ssh/unoq_ed25519.pub arduino@<ip>` y después `bash demo/deploy.sh arduino@<ip>`.
   - **Solo los ejemplos nuevos y el código:** `bash demo/deploy.sh adb dishes` (copia también `assets/dishes/`).
   - **Actualizar una placa que ya lo tiene:** `bash demo/deploy.sh adb dinov2_l` copia el código, los `.json` y solo
     el ONNX de los modelos nombrados, sin ruedas ni instalación, y reinicia el servidor (lee `models.json` al arrancar).
   - La placa trae Python 3.13 pero no pip, venv ni internet, así que el portátil descarga las ruedas para
     aarch64 (`demo/.wheels/`) y la placa las instala en `~/nutrition-demo/pylib`. No se toca su Python del sistema.
   - `adb` sin sudo: el paquete oficial `platform-tools` de Google en `~/.local/opt/platform-tools/`.
3. **Medir en la placa:** `cd ~/nutrition-demo && ./run.sh bench.py`. La web enseña después esos tiempos.
   `./run.sh bench.py --models dinov2_l` mide solo ese modelo y conserva los resultados de los demás.
4. **Arrancar:** desde el portátil, `bash demo/board.sh start` (y `stop`, `restart`, `status`, `log -f`, `shell`).
   No arranca solo al encender la placa. Abrir `http://localhost:8000` en el portátil (`start` deja el puerto
   redirigido por USB) o `http://<ip>:8000` en la red de la placa. En la placa, a mano: `./run.sh`.

## Montaje de la cámara

Los modelos se entrenaron con fotos cenitales de Nutrition5k, con la cámara a unos 35 cm de la mesa; el recorte que
ven cubre unos 35 × 35 cm (`notes/decisions_and_concepts/depth-plan.md`, "Data check", y las intrínsecas de la fase 1).
Una sola foto no lleva escala, así que la escala sale de esa geometría:

- cámara fija, mirando recta hacia abajo;
- un cuadrado de 35 cm sobre la mesa (cartulina o regla) y ajustar la altura hasta que llene el recuadro del escáner;
- plato centrado, luz uniforme y sin sombras fuertes.

La altura importa mucho: los modelos estiman la masa por el tamaño aparente del plato. Medido el 2026-12-07 sobre el
test de Nutrition5k (`memoria.zoom_sweep`), si el plato se ve un 25 % mayor (cámara un 20 % más cerca) DINOv2-S y
MobileNetV2 predicen 1,5 veces la masa, y el error medio pasa del 18–22 % al 44 %.

El recuadro es el cuadrado central de la imagen (`config.json`, `crop`: centro `x`, `y` y lado `size` como fracción
del lado corto). Si la cámara no queda centrada sobre el plato, se mueve ahí.

## Qué enseña además del escáner

- **Platos de prueba, por grupos:** los doce de test, los que fallan todos los modelos, otra cámara (OmniFood8K, 105
  fotos) y fotos de móvil (NutritionVerse-Real, 67). Bajo la foto hay seis accesos rápidos y *Ver todos* abre
  la galería agrupada. En los dos últimos grupos, comparar un modelo de Nutrition5k con uno
  «+ OmniFood8K» o «+ Omni + NV-Real».
- **El escáner con cada tipo de foto:** los ejemplos de Nutrition5k y OmniFood8K salen con el fotograma entero de su
  cámara (640 × 480, en `assets/dishes/full/`) y el cuadro en el recorte fijo de su conjunto: 448 × 448 en (146, 0) y
  480 × 480 en (60, 0). Las fotos de NV-Real no se recortan; se rellenaron con bandas negras hasta ser cuadradas, y
  así salen. El modelo sigue leyendo el recorte guardado del conjunto, así que sus valores no cambian; el fotograma
  entero solo se enseña. Las fotos subidas y las cámaras usan el cuadrado del centro.
- **Acercar la cámara:** la lupa de un plato de ejemplo ofrece cuatro encuadres que repiten el análisis con solo
  el centro de la foto (`zoom` en `/api/dish/<id>`: 1, 0,8, 0,65 y 0,5). El plato es el mismo, pero parece más grande,
  y la masa predicha sube: los modelos estiman la masa por el tamaño aparente. Probado en el portátil el 2026-12-07
  (un plato de 72 g: 70, 109 y 125 g con MobileNetV2) y desplegado en la placa ese día con
  `deploy.sh adb dishes`: un plato de 173 g da 219, 388 y 343 g con MobileNetV2 y 187, 307 y 470 g con DINOv2-S.
- **Placa:** qué máquina es (modelo y chip del device tree, núcleos y frecuencias, memoria, disco, sistema,
  versiones de Python y ONNX Runtime, red) y qué hace ahora (temperatura, carga, uso y frecuencia de cada núcleo,
  memoria del servidor, modelos en memoria, última inferencia), pedido a `/api/board` cada 4 s mientras la pestaña
  está visible; debajo, lo medido con `bench.py` en esa máquina. Servida desde el portátil enseña los datos del
  portátil.

## A tener en cuenta

- **Sin contraseña.** Cualquiera en la misma red puede usar la página: solo para la demo, en una red propia. La WiFi de
  la universidad suele aislar los dispositivos; mejor un router o el móvil compartiendo datos.
- **La cámara del móvil en directo** (`getUserMedia`) solo funciona con HTTPS o en `localhost`. Por `http://<ip>` la
  página ofrece *Cámara → Hacer foto* para usar la aplicación de cámara del móvil.
- **Memoria de la placa.** El servidor guarda en RAM cada modelo que se usa. Con `max_models_MB` (`config.json`,
  1.225 MB de ONNX) descarga el usado hace más tiempo cuando se pasa de ese total, y en un análisis con muchos modelos
  los carga de uno en uno (primero los que ya están en memoria). Con 1.225, DINOv2-L (1.219 MB) va siempre solo y los
  otros 16 (922 MB) caben juntos. Al descargar, `malloc_trim` devuelve la memoria al sistema, y antes de cargar se
  comprueba que haya memoria libre (1,6 × el ONNX + 150 MB); si no, la página muestra el error.
  - **Por qué importa:** el 2026-12-02, con un tope de 1.600, el sistema se quedó sin memoria y mató el servidor. Como
    el servidor se arranca con `adb shell` y vive en el grupo de `adbd`, systemd paró también `adbd`, y la placa
    desapareció del USB hasta desenchufarla.
- **Tiempos en directo.** Cada análisis responde por líneas JSON según ocurre. La página enseña, por modelo, una
  barra de carga y otra de inferencia que crecen en tiempo real, y los modelos descargados para hacer sitio.
- **Compresión.** MobileNetV2 cambia ~6 % su predicción de masa si el plato de ejemplo se guarda en JPEG de calidad 92
  en lugar de PNG (medido en un plato; DINOv2-S apenas cambia). Los platos de Nutrition5k van en PNG; las fotos de
  OmniFood8K y NutritionVerse-Real ya son JPEG en su conjunto y se copian tal cual, sin volver a comprimirlas.
- **Probar en el portátil sin abrir su webcam:** `DEMO_CAMERA=off python server.py` (con un entorno que tenga
  `requirements.txt`).
- **Reloj de la placa:** sin internet no se sincroniza (el 2026-11-29 marcaba el 2 de agosto), así que la fecha de
  `results_<hostname>.json` no es fiable.
