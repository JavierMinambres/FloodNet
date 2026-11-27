# FloodNet ViT-UNet: entrada de tamaño variable y relación de aspecto

20 de noviembre de 2026 · Javier Miñambres Calvo

Este fichero es la versión de referencia. El [borrador inicial en Claude](https://claude.ai/artifact/Cnohd5tbwjSVjBCvyVxpu7) no recoge los cambios posteriores al 20 de noviembre de 2026 a las 15:00.

## 1. Resumen y alcance

El modelo ViT-UNet de FloodNet solo admitía entrada y salida de 512×512 píxeles y obligaba a deformar a un formato cuadrado unas imágenes cuya proporción original es 4:3. Se ha modificado su implementación para que el tamaño de trabajo sea un par (alto, ancho) independiente: la red acepta cualquier resolución y sus salidas tienen siempre el tamaño de la entrada.

Con la configuración por defecto (512×512, `PATCH_SIZE = 4`, `ALIGN_SKIPS = False`) el modelo es funcionalmente idéntico al original. Con los mismos pesos, las salidas coinciden exactamente (diferencia absoluta máxima de 0,0), y los checkpoints entrenados antes del cambio se cargan sin conversión manual.

La revisión de tamaños sacó a la luz un desalineamiento de resolución entre el decodificador y las *skip connections* del encoder. Afecta a todos los resultados obtenidos hasta la fecha. Se han añadido dos hiperparámetros para estudiarlo: `ALIGN_SKIPS`, que corrige el desalineamiento sin cambiar los parámetros, y `PATCH_SIZE`, antes fijo en 4.

| Elemento | Estado |
| --- | --- |
| `floodnet-segmentation-without-deformation.ipynb` | Modificado: cuaderno de referencia con los cambios descritos aquí |
| Cuatro cuadernos de experimentos 4:3 (sección 7) | Derivados del de referencia, con los cambios de la sección 7.2 |
| `floodnet-deeplabv3plus.ipynb`, `floodnet-yolo11n-seg.ipynb` | Sin cambios; siguen usando la caché de 512×512 |
| `floodnet-paper-evaluation.ipynb` | Sin cambios; contiene su propia copia de la clase `ViT_UNet` original |

Las pruebas de este documento se ejecutaron en CPU con PyTorch 2.15 y timm 1.0.31, con el backbone sin pesos preentrenados (sin acceso a red). Las cifras de memoria son relativas y deben confirmarse en la GPU de entrenamiento.

## 2. Punto de partida

### 2.1 Datos

Se usa FloodNet-Supervised v1.0: 2.343 imágenes aéreas de dron con máscara, en la partición oficial train / val / test (1.445 / 450 / 448). Tras excluir las máscaras oficiales de una sola clase quedan 1.387 / 434 / 426. Las máscaras son PNG de un canal con el índice de clase (0 a 9) a la resolución de la foto.

| Resolución original (ancho × alto) | Proporción | Frecuencia | Compresión horizontal al pasar a 512×512 | Compresión horizontal al pasar a 4:3 |
| --- | --- | --- | --- | --- |
| 4000 × 3000 | 1,333 (4:3) | Mayoría | 25 % (factor 0,750) | Ninguna |
| 4592 × 3072 | 1,495 (≈ 3:2) | Unas pocas | 33 % (factor 0,669) | 11 % (factor 0,892) |

La compresión es el cociente entre la proporción de destino y la original. La imagen se reduce con `INTER_AREA` y la máscara con `INTER_NEAREST`, para no crear índices de clase intermedios.

### 2.2 Arquitectura

El modelo es una U-Net híbrida con encoder convolucional y Transformer en el cuello de botella, en la línea de TransUNet. Sus piezas, en orden:

1. **Backbone ConvNeXt-Tiny** de timm (`features_only=True`), con los pesos por defecto `convnext_tiny.in12k_ft_in1k`. Devuelve cuatro mapas `x1` a `x4` con *strides* 4, 8, 16 y 32 y 96, 192, 384 y 768 canales. Es totalmente convolucional, así que acepta cualquier alto y ancho.
2. **Patch embedding**: `Conv2d(768 → 512, kernel = p, stride = p)` sobre `x4`, con `p = patch_size`. Cada token resume una región de 32p × 32p píxeles de la imagen.
3. **Embedding posicional aprendido**, sumado a los tokens.
4. **12 bloques Transformer** pre-norm (dimensión 512, 8 cabezas, MLP de ratio 4).
5. **ASPP** sobre el mapa de tokens reconstruido: ramas con dilatación 1, 6, 12 y 18 y una de *global pooling*.
6. **Cinco bloques de decodificador** (256, 128, 64, 32 y 32 canales). Cada uno amplía, aplica conv 3×3 + BatchNorm + ReLU, filtra la skip con una *attention gate*, concatena y aplica dos conv 3×3. Los cuatro primeros reciben `x4`, `x3`, `x2` y `x1`; el quinto no tiene skip.
7. **Cabeza principal** 1×1 (10 clases) y dos **cabezas auxiliares** sobre la salida de los bloques 2 y 3 (supervisión profunda).

![Flujo de tamaños de ViT-UNet con entrada H × W, patch p y decodificador alineado](img/vit-unet-flujo-tamanos.png)

El encoder baja por la izquierda, el cuello de botella va de izquierda a derecha y el decodificador sube por la derecha. El dibujo muestra el caso alineado (p = 2, o `ALIGN_SKIPS = True`). En el modelo original (p = 4, `False`) cada bloque trabaja a la mitad de la resolución de su skip (sección 3.5).

La pérdida es 0,5 Dice + 0,5 Lovász-Softmax sobre la salida principal, más 0,1 (CE + Dice) y 0,05 (CE + Dice) sobre las auxiliares. En validación y test se usa TTA con los tres volteos. El modelo original tiene 86.680.082 parámetros, de los que 122.880 pertenecen a posiciones del embedding que nunca se usaban (sección 3.2).

## 3. Limitaciones de la implementación original

La implementación original tenía seis puntos en los que el tamaño estaba fijado o se trataba mal. Los tres primeros impedían trabajar con otra resolución; los otros tres afectan a la calidad incluso a 512×512.

### 3.1 Tamaños fijados en el código

| Punto | Ubicación | Efecto |
| --- | --- | --- |
| Salidas reescaladas a `(512, 512)` | `ViT_UNet.forward` | Con cualquier otra entrada, las tres salidas medían 512×512 y no coincidían con la máscara |
| Caché a `SIZE × SIZE` con `SIZE = 512` | Construcción de la caché (sección 1.2 del cuaderno) | Proporción 4:3 deformada a 1:1 (tabla de la sección 2.1) |
| `cv2.resize(img, (512, 512))` y `A.Resize(512, 512)` | Dataset de entrenamiento y los tres pipelines de aumentado | Cualquier imagen se forzaba a cuadrada antes de entrar a la red |
| `assert pix.sum(axis=1) == SIZE * SIZE` y textos del Excel | Recuento de píxeles por clase (2.1) y hoja de resultados (6.5) | Comprobaciones y descripciones ligadas a 512×512 |

### 3.2 Embedding posicional plano

El embedding posicional era un vector de 256 posiciones, del que se tomaban las N primeras para N tokens. Tenía dos problemas:

- **Ignoraba la geometría de la rejilla.** Los tokens se ordenan por filas, así que en una rejilla 3×4 el token 4 inicia la segunda fila. Recibía la posición 4, que en el entrenamiento a 512×512 (rejilla 4×4) codificaba la quinta columna de la primera fila.
- **Fallaba por encima de 256 tokens.** Con `p = 4` eso ocurre a partir de unos 2048×2048 píxeles: una entrada de 2304×3072 produce 432 tokens y la suma lanza un error de dimensiones.

A 512×512 solo se usaban 16 de las 256 posiciones. Las 240 restantes (122.880 parámetros) nunca recibían gradiente de la pérdida.

### 3.3 Tamaños no múltiplos del divisor

El divisor total de la red es 32 · p (128 con `p = 4`). Si la entrada no es múltiplo, el backbone y el patch embedding redondean hacia abajo y descartan en silencio las últimas filas y columnas. Con 500×700, por ejemplo, `x4` mide 15×21 y el patch embedding deja una rejilla de 3×5: se pierden 3 filas y 1 columna de `x4`.

### 3.4 Aumentado con `RandomRotate90`

Un giro de 90° intercambia alto y ancho. Con 384×512 se comprobó que `aug_normal` devuelve muestras de 512×384 y 384×512 en el mismo lote, que no pueden apilarse. En `aug_strong` el `Resize` final las devolvía a 384×512 estirándolas. A 512×512 el problema no existía.

### 3.5 Desalineamiento entre decodificador y skips

Con `p = 4` el patch embedding reduce `x4` otras cuatro veces, de modo que el cuello de botella está dos niveles por debajo de `x4`. Cada bloque del decodificador solo amplía ×2. El resultado es que cada bloque trabaja a la mitad de la resolución de su skip, y la skip se reduce para encajar. Medido con entrada de 512×512:

| Nivel | Skip (resolución propia) | Bloque del decodificador | Skip efectiva |
| --- | --- | --- | --- |
| `x4` → bloque 1 | 16×16 | 8×8 | reducida ×0,5 |
| `x3` → bloque 2 | 32×32 | 16×16 | reducida ×0,5 |
| `x2` → bloque 3 | 64×64 | 32×32 | reducida ×0,5 |
| `x1` → bloque 4 | 128×128 | 64×64 | reducida ×0,5 |
| bloque 5 (sin skip) | | 128×128 | |
| cabeza | | 128×128, reescalada ×4 a 512×512 | |

La skip más fina (`x1`) llega al decodificador con una cuarta parte de sus píxeles, y la predicción final es un mapa a 1/4 de resolución interpolado bilinealmente. Es una explicación plausible, no demostrada, de parte del bajo IoU de *Vehicle* y *Pool*: la sección 6.5 del cuaderno los identifica como clases limitadas por píxeles por objeto. En el código original, el docstring del encoder sugiere `p` = 4 o 2 y el comentario del embedding posicional suponía `p` = 2; es posible que la intención inicial fuera `p` = 2, configuración con la que el desalineamiento no existe (sección 5).

### 3.6 ASPP sobre una rejilla diminuta

Con `p = 4` la rejilla del cuello de botella es de 4×4 a 512×512 y de 3×4 a 384×512. Las ramas con dilatación 6, 12 y 18 tienen sus muestras exteriores fuera del mapa, sobre el relleno de ceros. En la práctica se comportan como convoluciones 1×1 y ASPP no aporta contexto multiescala. No se ha modificado; con `p = 2` o resoluciones mayores la rejilla crece y el problema se reduce.

## 4. Cambios introducidos

Todos los cambios viven en el cuaderno de referencia y se controlan desde su celda de configuración (sección 1.1). La interfaz del modelo queda así:

```python
ViT_UNet(num_classes=10, dim=512, backbone_name='convnext_tiny',
         img_size=(512, 512), patch_size=4, depth=12,
         align_skips=False, pretrained=True)
```

### 4.1 Tamaño de trabajo como par (alto, ancho)

El tamaño se declara como `IMG_H, IMG_W` (convención alto, ancho, la de PyTorch y Albumentations). OpenCV usa el orden inverso, así que todas las llamadas a `cv2.resize` reciben `(IMG_W, IMG_H)` de forma explícita. La celda avisa si el tamaño no es múltiplo del divisor d = 32 · p.

Un tamaño conserva 4:3 sin relleno cuando H = 3n y W = 4n con n múltiplo de d:

| `PATCH_SIZE` | Divisor d | Tamaños 4:3 sin relleno (alto × ancho) |
| --- | --- | --- |
| 4 | 128 | 384×512, 768×1024, 1152×1536 |
| 2 | 64 | 192×256, 384×512, 576×768, 768×1024, 1152×1536 |

### 4.2 Una caché por resolución

La caché de imágenes reducidas se guarda en una carpeta con el tamaño en el nombre: `data/cache512_full` para 512×512 (nombre previo, del que dependen los cuadernos de DeepLabV3+ y YOLO11n-seg) y `data/cache{W}x{H}_full` para el resto, por ejemplo `cache1024x768_full`. Al cargarla se comprueba que las imágenes miden `IMG_SIZE`; si no, el cuaderno se detiene con un mensaje.

### 4.3 Relleno hasta un múltiplo del divisor

`ViT_UNet.forward` rellena la entrada por abajo y por la derecha hasta el múltiplo de d más próximo, ejecuta la red y recorta las salidas al tamaño original:

```latex
\Delta_H = (-H) \bmod d, \qquad \Delta_W = (-W) \bmod d, \qquad d = s_4 \cdot p
```

Aquí s₄ es el *stride* del cuarto nivel del backbone (32 en ConvNeXt, 16 en ResNet-50). El relleno es por reflexión; si supera el tamaño del lado, se replica el borde. Con tamaños ya múltiplos no se hace nada.

### 4.4 Embedding posicional 2D interpolable

El embedding se almacena como una rejilla del tamaño de entrenamiento, aplanada por filas:

```latex
G = \left(\left\lceil H_0 / d \right\rceil, \left\lceil W_0 / d \right\rceil\right), \qquad E \in \mathbb{R}^{1 \times G_h G_w \times 512}
```

donde (H₀, W₀) = `img_size`. Si la rejilla real (h, w) difiere de G, E se reorganiza como imagen de 512 canales, se interpola bicúbicamente a (h, w) y se vuelve a aplanar, como hace timm con los ViT. A 512×512 con `p = 4`, G = (4, 4) y el modelo tiene 86.557.202 parámetros, 122.880 menos que el original.

El tamaño de G se guarda en un buffer persistente, `pos_grid`, que viaja con el checkpoint. Al cargar un checkpoint, un *hook* de `_load_from_state_dict` adapta el embedding:

- **Checkpoint nuevo** (con `pos_grid`): se interpola desde su rejilla a la del modelo.
- **Checkpoint anterior al cambio** (sin `pos_grid`): se toman las 16 primeras posiciones como la rejilla 4×4 usada a 512×512 y se interpolan si hace falta. La constante `HybridEncoder.LEGACY_GRID = (4, 4)` recoge esa suposición.

### 4.5 Salidas al tamaño de la entrada

Las tres salidas se reescalan bilinealmente al tamaño de la entrada rellenada y después se recortan. La pérdida y las métricas reciben siempre mapas del tamaño de la máscara.

### 4.6 Canales y strides leídos del backbone

La tabla de canales escrita a mano se sustituye por `backbone.feature_info`, del que se toman los cuatro primeros niveles. Para `convnext_tiny`, `convnext_small`, `convnext_base` y `resnet50` da exactamente los valores de la tabla anterior, y además admite cualquier otro backbone de timm con al menos cuatro niveles. El divisor d se calcula a partir del *stride* leído.

### 4.7 Aumentado y dataset

- `RandomRotate90` solo se incluye si el tamaño es cuadrado. Los dos volteos combinados ya producen el giro de 180°, así que con 4:3 solo se pierden los giros de 90° y 270°.
- `A.Resize` usa `(IMG_H, IMG_W)` en los tres pipelines.
- El dataset de entrenamiento solo reescala si la imagen no mide ya `IMG_SIZE`, con `INTER_AREA` para la imagen y `INTER_NEAREST` para la máscara. Se corrigió también un fallo menor: la comprobación de lectura fallida se hacía después de `cvtColor`, que ya habría fallado antes.

### 4.8 Nuevos hiperparámetros de arquitectura

`PATCH_SIZE` (antes fijo en 4) y `ALIGN_SKIPS` (nuevo, por defecto `False`) se describen en la sección 5.

## 5. `PATCH_SIZE` y `ALIGN_SKIPS`

Los dos hiperparámetros determinan juntos a qué resolución trabaja cada parte del modelo. `PATCH_SIZE` fija dónde empieza el decodificador; `ALIGN_SKIPS` decide si cada bloque se adapta a su skip o la skip al bloque.

### 5.1 Tamaño de parche

El patch embedding agrupa bloques de p × p posiciones de `x4`, sin solapamiento, y proyecta cada uno a un token de 512 dimensiones. A diferencia de un ViT clásico, los parches se cortan del mapa del backbone y no de los píxeles: cada token cubre 32p × 32p píxeles. El valor de p no afecta al backbone ni a sus pesos preentrenados, solo a `patch_embed` (768 · 512 · p² + 512 parámetros) y a todo lo que viene después.

| Entrada (alto × ancho) | Tokens con p = 4 | Tokens con p = 2 | Tokens con p = 1 |
| --- | --- | --- | --- |
| 384×512 | 3×4 = 12 | 6×8 = 48 | 12×16 = 192 |
| 512×512 | 4×4 = 16 | 8×8 = 64 | 16×16 = 256 |
| 768×1024 | 6×8 = 48 | 12×16 = 192 | 24×32 = 768 |
| 1152×1536 | 9×12 = 108 | 18×24 = 432 | 36×48 = 1.728 |
| Parámetros de `patch_embed` | 6,29 M | 1,57 M | 0,39 M |

### 5.2 Alineación del decodificador

Cada bloque del decodificador recibe el mapa del bloque anterior y, salvo el último, una skip del encoder. Antes de combinarlos ambos deben tener el mismo tamaño:

- **`ALIGN_SKIPS = False`** (decodificador original): el mapa se amplía siempre ×2. Si la skip mide otra cosa, se interpola la skip al tamaño del mapa.
- **`ALIGN_SKIPS = True`**: el mapa se interpola directamente al tamaño de la skip, con el factor necesario (×4, ×2 o ×1), y la skip se usa sin modificar.

Las capas y sus pesos son los mismos en los dos modos, así que un checkpoint sirve para ambos; solo cambian las resoluciones internas, y por tanto el comportamiento aprendido no es transferible sin reentrenar. El quinto bloque, sin skip, amplía ×2 en los dos casos. Con entrada H × W y cuello de botella en H / (32p):

```latex
\text{False:}\ \ r_k = \frac{H}{32p}\,2^{k} \quad (k = 1,\dots,5), \qquad \text{True:}\ \ r_{1..4} = \frac{H}{32}, \frac{H}{16}, \frac{H}{8}, \frac{H}{4}, \ \ r_5 = \frac{H}{2}
```

Con `False` la cabeza se reescala ×p al final; con `True`, siempre ×2. Valores con entrada de 512×512 (skips de 16, 32, 64 y 128):

| Configuración | Cuello | Bloque 1 | Bloque 2 | Bloque 3 | Bloque 4 | Bloque 5 | Reescalado final | Skips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p = 4, `False` (original) | 4 | 8 | 16 | 32 | 64 | 128 | ×4 | reducidas ×0,5 |
| p = 2, `False` | 8 | 16 | 32 | 64 | 128 | 256 | ×2 | intactas |
| p = 1, `False` | 16 | 32 | 64 | 128 | 256 | 512 | ×1 | ampliadas ×2 |
| cualquier p, `True` | 4 / 8 / 16 | 16 | 32 | 64 | 128 | 256 | ×2 | intactas |

### 5.3 Combinaciones

- **p = 4, `False`.** Es la configuración de todos los resultados obtenidos hasta ahora. Las skips pierden resolución y la predicción final se interpola ×4.
- **p = 4, `True`.** Corrige la alineación y conserva la forma de todos los parámetros. El decodificador trabaja al doble de resolución por lado, con unas cuatro veces más activaciones. El Transformer y ASPP siguen sobre una rejilla muy pequeña.
- **p = 2, cualquier valor.** Las dos opciones son numéricamente idénticas: con los mismos pesos, la diferencia máxima entre salidas es 0,0 (comprobado a 384×512 y 500×700). El Transformer y ASPP trabajan con cuatro veces más tokens. Cambia la forma de `patch_embed`, así que los checkpoints con p = 4 solo se cargan parcialmente.
- **p = 1, `False`.** Las skips se amplían sin aportar información y el último bloque trabaja a resolución completa, la parte más cara en memoria. No es recomendable.
- **p = 1, `True`.** Alineado, con el Transformer directamente sobre `x4`. Es la variante con más contexto global y la más cara en atención; el coste crece con el cuadrado del número de tokens.

### 5.4 Compatibilidad de checkpoints al cambiar p

Un checkpoint entrenado con p = 4 puede cargarse en un modelo con p = 2 excluyendo `encoder.patch_embed.*`. Se comprobó que el backbone se carga idéntico, que el resto de capas coinciden en forma y que el embedding posicional se interpola de 4×4 a la nueva rejilla (6×8 a 384×512). Sin esa exclusión, PyTorch rechaza la carga por diferencia de forma aunque se use `strict=False`. Para comparar arquitecturas en igualdad de condiciones conviene partir de los pesos de timm y no de un checkpoint propio.

## 6. Verificación

La implementación nueva reproduce exactamente la original a 512×512 y produce salidas del tamaño correcto en todas las resoluciones probadas. Todas las pruebas se hicieron en CPU, con pesos aleatorios en el backbone y datos sintéticos.

| Prueba | Configuración | Resultado |
| --- | --- | --- |
| Equivalencia con el modelo original | Pesos del modelo original cargados en el nuevo; 512×512, lote de 2 | Diferencia absoluta máxima en las tres salidas: 0,0 |
| Carga de checkpoint anterior en otro tamaño | Checkpoint original → modelo de 384×512 | Todas las claves coinciden; embedding 1×12×512, rejilla 3×4 |
| Carga entre tamaños nuevos | Checkpoint de 384×512 → modelo de 768×1024 | Todas las claves coinciden; embedding 1×48×512 |
| Tamaño de las salidas | p = 4, ambos modos; 512×512, 384×512, 768×1024, 500×700, 2304×3072 | Las tres salidas miden lo mismo que la entrada. El original fallaba a 2304×3072 |
| Equivalencia de modos con p = 2 | `False` frente a `True`, mismos pesos; 384×512 y 500×700 | Diferencia máxima: 0,0 |
| Paso hacia atrás | p = 2, `True`, 384×512, lote de 2 | Gradientes calculados sin error |
| Otro backbone | `resnet50`, 384×512 | Canales 64/256/512/1024, strides 2/4/8/16, divisor 64; salidas correctas |
| Fallo de `RandomRotate90` | Albumentations 2.0.8, 384×512 | Reproducido: lotes con 384×512 y 512×384 mezclados |
| Celdas modificadas del cuaderno | 512×512, 384×512 y 500×700 | Caché, aumentado, cinco lotes de entrenamiento, lote de validación, celda de prueba del modelo y un paso de entrenamiento sin errores |
| Bucle de entrenamiento de los experimentos (sección 7.2) | 2 épocas, 6 lotes de 1, acumulación 4 | 4 pasos del optimizador, los esperados; CSV de 53 columnas |
| Cuadernos de experimentos completos (sección 7.2) | Datos sintéticos de 128×128; lotes de 2 y de 1 | Entrenamiento de 2 épocas, visualización, test final, recarga del mejor checkpoint y test: CSV de entrenamiento (2 × 53) y de test (2 × 26, filas `final` y `best_iou`) |
| Integridad del cuaderno | Validación con nbformat | Válido; 16 celdas cambiadas, salidas guardadas intactas |
| Escalado de `ElasticTransform` (sección 7.3) | Albumentations 2.0.8; 6 muestras por configuración | `alpha` × s² y `sigma` × s conservan el desplazamiento relativo (0,30–0,31 % del alto); `alpha` × s y `sigma` × s no lo conservan |

### 6.1 Método de estimación de memoria

La memoria de activaciones se estimó contando los bytes de todos los tensores que autograd guarda para el paso hacia atrás (`torch.autograd.graph.saved_tensors_hooks`), con el modelo y la pérdida completa, en fp32 y con lote de 1. No incluye pesos, gradientes ni estados del optimizador (unos 1,4 GB para 86,6 M parámetros con AdamW), ni el espacio de trabajo de cuDNN, ni el ahorro de la precisión mixta. Sirve para comparar configuraciones entre sí, no como cifra absoluta de VRAM.

| Configuración | Activaciones guardadas por imagen (fp32) | Relativo al original |
| --- | --- | --- |
| 512×512, p = 4, `False` (original) | 1,10 GiB | 1,0 |
| 768×1024, p = 4, `True` | 3,00 GiB | 2,7 |
| 768×1024, p = 2, `False` | 3,08 GiB | 2,8 |
| 1152×1536, p = 4, `True` | 6,36 GiB | 5,8 |
| 1152×1536, p = 2, `False` | 6,62 GiB | 6,0 |

### 6.2 Sin verificar

- Entrenamiento real en GPU y su efecto sobre las métricas.
- Carga de los pesos preentrenados de timm, que necesita acceso a Hugging Face.
- Consumo real de VRAM con precisión mixta en la GPU de entrenamiento (RTX 4060 Laptop, 8 GB).

## 7. Diseño experimental: cuatro configuraciones 4:3

Se entrenarán cuatro variantes que cruzan dos resoluciones 4:3 con las dos formas de alinear el decodificador. Ninguna deforma las imágenes de 4000×3000, y las cuatro están alineadas (sección 5.2). La comparación responde a dos preguntas: cuánto aporta la resolución y si es mejor alinear dando más tokens al Transformer (p = 2) o conservando la forma de los parámetros (p = 4 con `ALIGN_SKIPS`).

| Cuaderno | Entrada (alto × ancho) | p | `ALIGN_SKIPS` | Tokens | Divisor | Caché |
| --- | --- | --- | --- | --- | --- | --- |
| `768x1024-patch_size2-align_skips-false.ipynb` | 768×1024 | 2 | `False` | 12×16 = 192 | 64 | `cache1024x768_full` |
| `768x1024-patch_size4-align_skips-true.ipynb` | 768×1024 | 4 | `True` | 6×8 = 48 | 128 | `cache1024x768_full` |
| `1152x1536-patch_size2-align_skips-false.ipynb` | 1152×1536 | 2 | `False` | 18×24 = 432 | 64 | `cache1536x1152_full` |
| `1152x1536-patch_size4-align_skips-true.ipynb` | 1152×1536 | 4 | `True` | 9×12 = 108 | 128 | `cache1536x1152_full` |

Con la misma resolución, las dos variantes llevan el decodificador a las mismas resoluciones internas (H/32 a H/2). Difieren solo en el número de tokens y en la forma de `patch_embed`. El resto del procedimiento es el del modelo de 512×512: mismas particiones, sobremuestreo con `target_ratio = 0.5`, pérdida, AdamW con lr 3·10⁻⁵, *cosine annealing* con reinicios (T₀ = 10, T_mult = 2), 30 épocas, AMP y TTA en validación. Se parte de los pesos de timm, no de checkpoints propios.

### 7.1 Recursos

| Resolución | Lote por paso | Acumulación | Lote efectivo | Caché en disco (estimada) | Duración por experimento (estimada) |
| --- | --- | --- | --- | --- | --- |
| 512×512 (referencia) | 4 | 1 | 4 | 1,2 GB (medida) | unas 3 h |
| 768×1024 | 2 | 2 | 4 | unos 3,6 GB | del orden de 8 h |
| 1152×1536 | 1 | 4 | 4 | unos 8 GB | del orden de 16 a 20 h |

El lote por paso se eligió para que las activaciones queden en torno a 1,4 a 1,5 veces las del entrenamiento de referencia, que cabe en 8 GB con lote 4 (sección 6.1). Las estimaciones de disco y tiempo extrapolan la caché y la duración del modelo de 512×512 en proporción al número de píxeles y a la memoria medida; deben sustituirse por los valores reales al terminar.

### 7.2 Cambios en los cuadernos de experimentos

Los cuatro cuadernos se crearon como copias del de referencia que solo cambian la celda de configuración. Para entrenar sin conflictos se han propuesto los cambios siguientes. Su estado a 21 de noviembre de 2026:

| Cambio | Estado | Motivo |
| --- | --- | --- |
| Nombres de checkpoint por experimento: `models/vit_unet_{H}x{W}_p{p}_align{0\|1}_best_{dice\|iou\|loss}.pth` y la ruta `CSV_RESULTADOS` | Aplicado | Los nombres fijos (`best_model_iou_full.pth` y otros) son los del modelo de 512×512 del paper; cada experimento los habría sobrescrito |
| Comentario de `ALIGN_SKIPS` en la celda de configuración | Aplicado | El comentario anterior atribuía los resultados actuales a `True`; se usaron con `False` |
| Escalado de `ElasticTransform` con el tamaño de entrada (sección 7.3) | Aplicado | Mantener la deformación relativa del entrenamiento de 512×512 |
| Eliminación de la sección 6.5 (celda de texto y celda de código) | Aplicado | Leía los IoU de los tres modelos antiguos y reescribía la hoja «Distribución de clases» de `floodnet_resultados.xlsx` |
| Eliminación de la celda de prueba del modelo (sección 4) | Aplicado | Era opcional: un paso hacia delante en CPU y un resumen con `torchinfo`, lento y con mucha RAM a 1152×1536 |
| Eliminación de la referencia a la sección 6.5 en el texto de la sección 2.1 | Aplicado | La sección ya no existe |
| Lote por resolución y acumulación de gradiente hasta un lote efectivo de 4 (secciones 3.2 y 5.7 de los cuadernos) | Aplicado | Las activaciones con lote 4 no caben en 8 GB a estas resoluciones; decisión de diseño de la sección 7.4 |
| `visualize_samples` reúne las muestras de varios lotes y crea siempre una rejilla 2D de ejes | Aplicado | Con lote 1 tomaba una sola muestra y `axes[i, 0]` fallaba, deteniendo la ejecución antes de la matriz de confusión y del test |
| CSV de resultados por época (`CSV_RESULTADOS`) | Aplicado | Registro de métricas globales y por clase de train y val en cada época |
| CSV de resultados de test (`CSV_TEST`) | Aplicado | Registro de métricas globales y por clase en test, con los pesos finales y con el mejor checkpoint |

Cada experimento escribe dos CSV en `models/`. El de entrenamiento, `vit_unet_{H}x{W}_p{p}_align{0|1}_history.csv`, tiene una fila por época y 53 columnas. Se reescribe al final de cada época, así que un entrenamiento interrumpido conserva las épocas terminadas. Para ello, `train_one_epoch` y `validate` devuelven además su objeto `SegMetrics`:

| Columnas | Contenido |
| --- | --- |
| `epoch`, `train_loss`, `val_loss`, `val_mIoU`, `val_mIoU_sin_bg`, `val_Dice`, `val_PixAcc`, `lr` | Las mismas que el CSV de DeepLabV3+ |
| `train_mIoU`, `train_mIoU_sin_bg`, `train_Dice`, `train_PixAcc` | Equivalentes de entrenamiento |
| `minutos` | Duración de la época |
| `{train,val}_IoU_{clase}`, `{train,val}_Dice_{clase}` | IoU y Dice de cada una de las 10 clases |

Todas las métricas salen de una matriz de confusión acumulada sobre la partición completa; una clase ausente cuenta como `NaN` y se excluye de la media. Las de entrenamiento se miden en modo `train`, con aumentado y sin TTA. Las de validación llevan TTA, así que ambas no son directamente comparables. `lr` es la tasa usada durante la época, mientras que el CSV de DeepLabV3+ registra la de la época siguiente.

El CSV de test, `vit_unet_{H}x{W}_p{p}_align{0|1}_test.csv`, tiene una fila por checkpoint evaluado y 26 columnas. La función `guardar_test` lo escribe tras cada evaluación y sustituye la fila con el mismo nombre, de modo que repetir una celda no la duplica:

| Columnas | Contenido |
| --- | --- |
| `checkpoint` | `final` (pesos al terminar la época 30, sección 6.3 del cuaderno) o `best_iou` (mejor mIoU de validación, sección 6.4) |
| `test_mIoU`, `test_mIoU_sin_bg`, `test_Dice`, `test_Dice_sin_bg`, `test_PixAcc` | Métricas globales, con TTA |
| `test_IoU_{clase}`, `test_Dice_{clase}` | IoU y Dice de cada una de las 10 clases |

La fila `best_iou` es la que corresponde citar como resultado del modelo. Las métricas sin Background son la media de las clases 1 a 9 presentes, igual que en el resto del cuaderno.

### 7.3 Escalado del aumentado elástico

`ElasticTransform` es la única transformación del aumentado cuyos parámetros están en píxeles. Las demás son relativas al tamaño de la imagen: `Affine` (traslación en porcentaje, escala y ángulo), `GridDistortion` (distorsión relativa a cada celda de una rejilla fija), `CLAHE` (rejilla de 8×8 teselas), los volteos y las transformaciones de color, que actúan píxel a píxel. Sin corrección, la deformación elástica de los experimentos sería proporcionalmente más pequeña que a 512×512.

La transformación genera un campo de ruido uniforme por píxel, lo suaviza con un filtro gaussiano de desviación σ y lo multiplica por α. En 2D, la desviación típica del ruido filtrado es proporcional a 1/σ, así que el desplazamiento típico es proporcional a α/σ. Para que la deformación conserve su forma (longitud de correlación) y su amplitud relativas a la imagen al escalarla por un factor s:

```latex
\sigma' = s\,\sigma, \qquad \alpha' = s^{2}\,\alpha, \qquad s = H / 512
```

| Entrada | s | α | σ | Desplazamiento RMS medido | Relativo al alto |
| --- | --- | --- | --- | --- | --- |
| 512×512 (referencia) | 1 | 120 | 6 | 1,59 px | 0,31 % |
| 768×1024 | 1,5 | 270 | 9 | 2,38 px | 0,31 % |
| 1152×1536 | 2,25 | 607,5 | 13,5 | 3,49 px | 0,30 % |
| 768×1024, escalando α solo por s (descartado) | 1,5 | 180 | 9 | 1,57 px | 0,20 % |
| 1152×1536, escalando α solo por s (descartado) | 2,25 | 270 | 13,5 | 1,55 px | 0,13 % |

El desplazamiento se midió aplicando la transformación a una imagen que codifica las coordenadas de cada píxel, excluyendo un margen de 1/8 por cada lado. Una primera recomendación (multiplicar α y σ por el mismo factor) resultó incorrecta con esta medida: deja el desplazamiento en píxeles casi igual y lo reduce en proporción a la imagen. En los cuadernos el cálculo es automático: `ELASTIC_S = IMG_H / 512`, `ELASTIC_ALPHA = 120 * ELASTIC_S ** 2` y `ELASTIC_SIGMA = 6 * ELASTIC_S`.

El factor se toma del alto porque la referencia de 512×512 no conservaba la proporción. Con s = H/512, la deformación en unidades de la imagen original (4000×3000) es la misma que la vertical del entrenamiento de referencia. La horizontal de aquel entrenamiento era un 33 % mayor, porque la compresión a 1:1 hacía que cada píxel cubriera más terreno en horizontal (7,8 frente a 5,9 píxeles originales). En los experimentos la deformación es isótropa en el terreno. El desplazamiento medio es en cualquier caso pequeño, en torno al 0,3 % del alto.

### 7.4 Lote por paso y acumulación de gradiente

**Decisión.** Cada paso hacia delante procesa `BATCH` imágenes según la resolución (4 a 512×512, 2 a 768×1024, 1 a 1152×1536) y el optimizador actualiza los pesos cada 4 imágenes. El lote efectivo es 4 en todos los experimentos, el mismo que en el entrenamiento de referencia.

**Motivo.** Las activaciones que se guardan para el paso hacia atrás crecen con el número de imágenes y de píxeles. Con lote 4, 768×1024 necesitaría unas 2,8 veces la memoria del entrenamiento de referencia y 1152×1536 unas 6 veces (sección 6.1), por encima de los 8 GB de la GPU. Reducir el lote sin más cambiaría también la optimización: gradientes más ruidosos y cuatro veces más actualizaciones por época con la misma tasa de aprendizaje y el mismo recorte de gradiente. Los experimentos diferirían entonces en resolución y en optimización a la vez, y no se podría atribuir el efecto a ninguna de las dos.

**Implementación.** En `train_one_epoch`, la pérdida de cada paso se divide entre `accum = 4 // BATCH` y el paso del optimizador se ejecuta cada `accum` lotes o al final de la época. PyTorch suma los gradientes de llamadas sucesivas a `backward()`, de modo que cada actualización usa el gradiente medio de 4 imágenes. El recorte (`max_norm = 0.5`) se aplica al gradiente acumulado, justo antes del paso, después de `scaler.unscale_`. El número de actualizaciones por época (unas 875) es el mismo en las cuatro configuraciones y en la de referencia. Se comprobó con datos sintéticos que el número de pasos del optimizador es el esperado en las cuatro configuraciones.

**Alcance.** No cambia la arquitectura: el modelo, sus parámetros, el paso hacia delante y la inferencia son idénticos. Solo cambian el `DataLoader` (sección 3.2 del cuaderno) y el bucle de entrenamiento (sección 5.7). En validación y test el tamaño del lote solo afecta a la velocidad y la memoria, porque el modelo está en modo `eval` y no hay gradientes.

**Diferencias con un lote real de 4.** La acumulación reproduce el gradiente medio de 4 imágenes salvo en tres puntos:

1. BatchNorm (ASPP y decodificador) calcula sus estadísticas con las imágenes de cada paso hacia delante, y actualiza sus medias acumuladas una vez por paso, es decir, 2 o 4 veces más a menudo.
2. El término de Lovász se calcula sobre los píxeles de cada paso hacia delante, no de las 4 imágenes juntas; la media de varios Lovász no es el Lovász del conjunto. La entropía cruzada ponderada normaliza por los pesos de los píxeles de cada paso, con un efecto menor. El término Dice se calcula imagen a imagen y sí es equivalente.
3. La última actualización de cada época puede acumular menos de 4 imágenes.

**Alternativas consideradas.**

| Alternativa | Por qué no se eligió |
| --- | --- |
| Reducir el lote sin acumular (con o sin escalar la tasa de aprendizaje) | Cambia la dinámica de optimización y confunde la comparación entre resoluciones |
| *Gradient checkpointing* en el backbone | Entre un 20 % y un 30 % más lento y sin garantía de que quepa lote 4 a 1152×1536; queda como refuerzo si la acumulación no basta |
| Entrenar con recortes e inferir sobre la imagen completa | Cambia los datos de entrenamiento y el uso del embedding posicional; corresponde a la línea de teselas (sección 8.3) |
| Sustituir BatchNorm por GroupNorm | Cambia la arquitectura y rompe la comparación con el modelo de 512×512 |
| Más memoria (otra GPU, optimizador de 8 bits) | Coste o dependencias nuevas |

Si aparece `CUDA out of memory`, se reduce `BATCH` en la sección 3.2 del cuaderno; la acumulación se ajusta sola y mantiene el lote efectivo de 4 siempre que `BATCH` divida a 4.

### 7.5 Factores que pueden confundir la comparación

- **Lotes de 1 o 2 por paso.** La acumulación iguala el gradiente, pero no las estadísticas de BatchNorm ni el cálculo de Lovász (sección 7.4).
- **Anisotropía del aumentado de referencia.** El escalado de la sección 7.3 iguala la deformación elástica vertical con la del entrenamiento de 512×512, pero no la horizontal, que en aquel era mayor por la compresión a 1:1.
- **Sin `RandomRotate90`.** Los cuatro experimentos pierden los giros de 90° y 270° que sí tenía el de 512×512.
- **Una sola semilla por configuración.** Sin repeticiones no se puede separar el efecto de la configuración de la variabilidad entre ejecuciones.

## 8. Limitaciones que persisten y líneas futuras

La limitación más importante para publicar es metodológica: cada modelo se evalúa contra máscaras reducidas a su propia resolución de trabajo. Las demás afectan al alcance o a la eficiencia.

### 8.1 Evaluación a resoluciones distintas

Las métricas se calculan sobre la máscara de la caché: 512×512 deformada en el modelo de referencia, 768×1024 o 1152×1536 en los experimentos. Reducir una máscara con vecino más próximo elimina objetos pequeños y modifica bordes, y lo hace de forma distinta en cada resolución. Un mIoU a 1152×1536 y otro a 512×512 miden, por tanto, contra referencias distintas. Para una comparación válida, las predicciones de todos los modelos deberían llevarse a una resolución común (idealmente la original, 4000×3000) y compararse con la misma máscara. Lo mismo aplica a la comparación con DeepLabV3+ y YOLO11n-seg, que siguen a 512×512.

### 8.2 Imágenes que no son 4:3

Las imágenes de 4592×3072 (proporción 1,495) se comprimen un 11 % en horizontal a cualquier tamaño 4:3. Hay tres alternativas sin evaluar: recortar al centro a 4:3 (se pierde un 11 % del ancho), rellenar en vertical, o agrupar las imágenes por proporción en lotes separados.

### 8.3 Teselas

El modelo y el dataset ya aceptan teselas de cualquier tamaño. Faltan tres piezas:

1. Una fuente a más resolución que la caché actual, o la imagen original, de la que extraer teselas (por ejemplo, con `A.RandomCrop`).
2. Inferencia por ventana deslizante con solapamiento y fusión de probabilidades, para evitar artefactos en los bordes de cada tesela.
3. Una decisión sobre el embedding posicional: entrenado a tamaño de tesela, su interpolación a una imagen completa es técnicamente posible pero no se ha evaluado.

Con teselas cuadradas vuelve a ser posible usar `RandomRotate90`.

### 8.4 Detalles de implementación conservados del original

Se mantuvieron por reproducibilidad y podrían revisarse en un trabajo nuevo:

- **Inicialización del embedding posicional** con distribución normal de desviación 1, frente a la habitual normal truncada de desviación 0,02 en ViT.
- **Dilataciones de ASPP fijas** (1, 6, 12 y 18), independientes del tamaño de la rejilla. Podrían escalarse con ella (sección 3.6).
- **Relleno asimétrico** (abajo y a la derecha). Con TTA, cada volteo deja el relleno en otro borde. Con tamaños múltiplos del divisor no hay relleno y el efecto desaparece.

### 8.5 Coste a mayor resolución

La memoria de activaciones crece aproximadamente con el número de píxeles (sección 6.1). A 1152×1536 el entrenamiento ya necesita lote 1 en 8 GB. Resoluciones mayores requerirían teselas, *gradient checkpointing* o una GPU con más memoria. La pérdida de Lovász ordena todos los píxeles del lote por cada clase presente, con coste O(N log N) en el número de píxeles.

## 9. Lista de comprobación para un repositorio nuevo

En el repositorio actual, el modelo está copiado en varios cuadernos y la configuración de cada experimento solo existe dentro del cuaderno. Un repositorio nuevo debería partir de estos puntos:

- [ ] Mover el modelo a un módulo único (por ejemplo `floodnet/models/vit_unet.py`) importado por todos los cuadernos. Hoy `floodnet-paper-evaluation.ipynb` tiene una copia de la versión antigua.
- [ ] Guardar en el checkpoint, junto al `state_dict`, la configuración completa: `img_size`, `patch_size`, `align_skips`, backbone, lote, acumulación y semilla.
- [ ] Conservar el buffer `pos_grid` y el *hook* de carga; documentar `LEGACY_GRID = (4, 4)` como la suposición para checkpoints anteriores.
- [ ] Fijar el identificador exacto de los pesos de timm (`convnext_tiny.in12k_ft_in1k`) en lugar del alias `convnext_tiny`, cuyo valor por defecto puede cambiar entre versiones.
- [ ] Fijar versiones de PyTorch, timm y Albumentations con `uv.lock`.
- [ ] Definir cada experimento en un fichero de configuración y derivar de él los nombres de checkpoints, caché y CSV.
- [ ] Incluir como pruebas automáticas la equivalencia a 512×512 con un checkpoint de referencia, el tamaño de las salidas a varias resoluciones y la ausencia de giros de 90° con tamaños no cuadrados.
- [ ] Evaluar todos los modelos a una resolución común (sección 8.1).
- [ ] Repetir cada configuración con varias semillas e informar media y dispersión.
- [ ] Mantener el esquema del CSV de la sección 7.2 para que los resultados sigan siendo comparables.

## 10. Referencias

1. Rahnemoonfar, M., Chowdhury, T., Sarkar, A., Varshney, D., Yari, M. y Murphy, R. (2021). FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding. *IEEE Access*. [arXiv:2012.02951](https://arxiv.org/abs/2012.02951)
2. Ronneberger, O., Fischer, P. y Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI*. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
3. Oktay, O. et al. (2018). Attention U-Net: Learning Where to Look for the Pancreas. *MIDL*. [arXiv:1804.03999](https://arxiv.org/abs/1804.03999)
4. Dosovitskiy, A. et al. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. *ICLR*. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
5. Chen, J. et al. (2021). TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation. [arXiv:2102.04306](https://arxiv.org/abs/2102.04306)
6. Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T. y Xie, S. (2022). A ConvNet for the 2020s. *CVPR*. [arXiv:2201.03545](https://arxiv.org/abs/2201.03545)
7. Chen, L.-C., Papandreou, G., Schroff, F. y Adam, H. (2017). Rethinking Atrous Convolution for Semantic Image Segmentation. [arXiv:1706.05587](https://arxiv.org/abs/1706.05587)
8. Berman, M., Rannen Triki, A. y Blaschko, M. B. (2018). The Lovász-Softmax Loss: A Tractable Surrogate for the Optimization of the Intersection-over-Union Measure in Neural Networks. *CVPR*. [arXiv:1705.08790](https://arxiv.org/abs/1705.08790)
9. Wightman, R. PyTorch Image Models (timm). [github.com/huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models); pesos usados: [timm/convnext_tiny.in12k_ft_in1k](https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k)

Las referencias bibliográficas se citan de memoria y conviene cotejarlas antes de publicar. Las cifras propias del documento proceden del cuaderno `floodnet-segmentation-without-deformation.ipynb` y de las pruebas descritas en la sección 6.
