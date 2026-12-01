# Laberinto de búsqueda — cuatro algoritmos, un laberinto

Carrera de algoritmos clásicos en el mismo laberinto (21×25, semilla
12229) para Reox Lab: **la mano derecha**, **DFS** (profundidad),
**BFS** (anchura) y **A\***. La métrica principal es **casillas
pisadas** (con repetidas para la mano); la secundaria, la **longitud
del camino final**. Proyecto independiente, fuera de la serie de
neuroevolución: aquí no hay aprendizaje, solo búsqueda determinista.

Reproduce el concepto del reel de Rafael Espigares (@hieratico.ia,
2026-11-25) con código propio: mismo laberinto para los cuatro,
cuadrícula 2×2, fondo oscuro. La sorpresa es la misma: llegar antes
no es llegar por el camino más corto.

> ¿Qué es ganar: llegar primero o encontrar el camino más corto?

## Resultados en la semilla 12229

| Estrategia | Casillas pisadas | Camino final |
|---|---:|---:|
| LA MANO | **325** | 110 pasos |
| PROFUNDIDAD (DFS) | 371 | 158 pasos |
| ANCHURA (BFS) | 510 | **70 pasos** |
| A ESTRELLA | 454 | **70 pasos** |

La mano llega primera (325), luego DFS (371), A\* (454) y BFS (510).
Pero el camino más corto es de 70 pasos (A\* y BFS); la mano termina
con 110 y DFS con 158. Rapidez de descubrimiento contra optimalidad
del camino: dos métricas distintas.

### Referencia del reel (no reproducida exactamente)

| Estrategia | Casillas pisadas | Camino final |
|---|---:|---:|
| LA MANO | 357 | 118 pasos |
| A ESTRELLA | 365 | 70 pasos |
| PROFUNDIDAD (DFS) | 371 | 148 pasos |
| ANCHURA (BFS) | 450 | 70 pasos |

Coincidencias con la referencia: el camino más corto es 70 en ambos
casos, la mano gana en pisadas en ambos casos y DFS pisa exactamente
371 en ambos casos. Diferencias: A\* pisa 454 aquí contra 365 en el
reel, BFS 510 contra 450, la mano 325 contra 357. Ver la sección de
discrepancia abajo: el código original del autor no es público y
ningún generador estándar probado reproduce sus ocho números a la vez.

## Estadística en 20,000 laberintos

Semillas 0–19,999, mismo generador y convenciones, resuelto con Numba
(~22 s en Magi, 8 procesos). Victoria = ser el único con menos casillas
pisadas.

| Estrategia | Gana en pisadas | Pisadas medias | Camino medio |
|---|---:|---:|---:|
| LA MANO | **64.98 %** | 251.21 | 114.02 |
| PROFUNDIDAD (DFS) | 16.93 % | 353.12 | 131.90 |
| A ESTRELLA | 17.66 % | 356.68 | 62.03 |
| ANCHURA (BFS) | 0.00 % | 503.17 | 62.03 |

Empates: 85 laberintos (0.43 %). La mano no llegó nunca en 0 de los
20,000 laberintos. El camino más corto medio es 62.03 pasos (BFS y
A\* lo encuentran siempre, por construcción).

En el reel la estadística era 48 % mano, 40 % DFS y 12 % A\*: la
tendencia es la misma (la mano gana más que nadie, DFS segunda, A\*
tercera, BFS casi nunca), pero los porcentajes propios son más
favorables a la mano. La diferencia viene del generador (ver abajo).

## El caso límite: la isla interior

Con la salida en una isla interior, la mano no llega nunca: su
recorrido infinito (290 celdas de 525 en la semilla 12229) no pasa
por la meta. Moviendo la meta a la celda (18, 21) —la no visitada por
la mano más cercana a la esquina opuesta— en el mismo laberinto:

| Estrategia | Casillas pisadas | Camino final |
|---|---:|---:|
| LA MANO | — (no llega nunca) | — |
| PROFUNDIDAD (DFS) | 128 | 69 pasos |
| ANCHURA (BFS) | 483 | 65 pasos |
| A ESTRELLA | 443 | 65 pasos |

Es un fallo topológico, no de mala suerte: la mano solo recorre la
componente de paredes donde empieza y no puede saltar a la isla.
Ver `scripts/demo_isla.py` y `out/isla_2x2.png`.

## Cómo reproducir

```bash
# Entorno: Python 3.11 con numba, numpy, matplotlib y pytest
# (en Magi: /home/rixuko/venvs/autodromo).
python -m laberinto.bench --seed 12229            # JSON con metricas
python -m laberinto.bench --seed 12229 --ascii    # + laberinto en ASCII
python -m laberinto.bench --stats 20000 --guardar out/estadistica_20000
python -m pytest tests/ -q                        # 20 tests
python scripts/demo_isla.py                       # caso de la isla
python scripts/barrido_reproduccion.py            # barrido (207 casos)
python scripts/generar_figuras.py                 # figuras y animacion
```

Figuras del reel en `out/`: `carrera_2x2.png` (cuadrícula 2×2
final), `carrera_25/50/75/100.png` (frames de progreso),
`animacion_12229.json` (orden de visita por algoritmo, para montar
el reel), `tabla_resumen.png` (tabla de los 20,000),
`isla_2x2.png` (caso límite).

## Definiciones (para que los números sean comparables)

- **Laberinto**: rejilla de 21×25 celdas. Generador canónico:
  **hunt-and-kill** con `random.Random(semilla)` desde (0, 0), caza
  por barrido fila a fila, y **40 bucles** (40 paredes interiores
  abiertas al azar). Entrada (0, 0), salida (20, 24).
- **La mano**: regla de la mano derecha, dirección inicial Este.
  **Pisadas** = celdas visitadas contando repetidas (la inicial
  cuenta como 1). Si repite un estado (celda, dirección), entra en
  ciclo y se declara que no llega. **Camino** = recorrido sin bucles.
- **DFS**: iterativo, orden de vecinos **Sur, Norte, Oeste, Este**,
  **pisadas** = celdas al descubrirlas (push). Camino = camino en el
  árbol DFS. En modo caminata (`contar="walk"`) cada paso, ida o
  vuelta, es una pisada y la celda inicial cuenta como 1.
- **BFS**: orden Norte, Este, Sur, Oeste, **pisadas** = celdas al
  extraerlas de la cola (pop). Garantiza el camino más corto.
- **A\***: heurística de Manhattan, empates en f por menor h y luego
  por orden de inserción, **pisadas** = nodos extraídos de la cola
  de prioridad. Un nodo re-descubierto con mejor g deja una entrada
  obsoleta en el heap que al extraerse se descarta sin contar
  (closed set). Garantiza el camino más corto (heurística admisible).

## Interfaz para la serie de lenguajes (benchmark)

El núcleo (`laberinto/core.py`: generador + 4 algoritmos + conteo)
está separado de la visualización (`viz.py`) y la estadística
(`stats.py`). El mismo problema se reimplementa en otro lenguaje con
esta interfaz:

**Entrada**: `semilla` (entero), `filas`, `columnas`, `bucles`
(defecto: 12229, 21, 25, 40). **Salida**: JSON con las métricas:

```json
{"semilla": 12229, "filas": 21, "columnas": 25,
 "ascii_sha256": "53912008e1aad87abf47e5da8657dd27672346e3e389d32e2cff41ff41e07e5e",
 "algoritmos": {"mano":  {"pisadas": 325, "longitud": 110, "tiempo_ms": 1.3},
                "dfs":   {"pisadas": 371, "longitud": 158, "tiempo_ms": 4.3},
                "bfs":   {"pisadas": 510, "longitud": 70,  "tiempo_ms": 1.6},
                "astar": {"pisadas": 454, "longitud": 70,  "tiempo_ms": 5.1}}}
```

(Los `tiempo_ms` del ejemplo son ilustrativos: el tiempo real varía
en cada corrida y en cada máquina; lo que se compara entre lenguajes
son las pisadas y las longitudes, no los milisegundos.)

- El **tiempo de ejecución** se mide aparte del conteo de casillas:
  son dos métricas distintas (un paso de A\* con cola de prioridad
  no cuesta lo mismo que un giro del seguidor de pared).
- El **laberinto en ASCII** es el formato canónico entre lenguajes:
  rejilla de (2·filas+1)×(2·columnas+1) caracteres, `#` pared,
  ` ` paso, `S` entrada, `G` salida. Dos implementaciones del mismo
  generador deben producir exactamente ese texto para la misma
  semilla (comparar con el SHA-256 de arriba).
- **Requisito del generador**: el laberinto canónico depende de
  `random.Random` de CPython (Mersenne Twister y la secuencia exacta
  de `randrange`/`shuffle`). Una reimplementación en otro lenguaje
  solo produce el mismo ASCII si reproduce bit a bit esa secuencia;
  cualquier otro PRNG da otro laberinto válido pero distinto
  (ver el docstring de `laberinto/core.py`).
- También se acepta un laberinto por stdin:
  `python -m laberinto.bench --from-ascii < laberinto.txt`.

## Discrepancia con los números del reel

Los números de referencia (357/118, 365/70, 371/148, 450/70) **no
se reproducen exactamente** con ningún generador estándar probado.
El barrido de reproducción está commiteado en
`scripts/barrido_reproduccion.py` con su tabla completa en
`out/barrido_reproduccion.csv` (207 casos, semilla 12229) y el top 10
en `out/barrido_reproduccion_resumen.json`. El error total es la suma
de las diferencias absolutas de los ocho números (4 pisadas + 4
longitudes) contra el reel.

- Generadores: backtracker (DFS aleatorizado), Prim aleatorizado y
  hunt-and-kill, con `random.Random` y `numpy.random.Generator`,
  bucles de 0 a 200, rejillas 21×25 y 25×21, y meta en ambas esquinas
  opuestas. Ampliación: Kruskal, Aldous-Broder, Wilson, Eller,
  Sidewinder y growing-tree; variantes de hunt-and-kill (vecino de
  caza aleatorio, otro inicio de paseo) y bucles tipo braid.
- Conteos: DFS/BFS por push, por pop y por pasos de caminata
  (incluidos retrocesos); A\* con dos desempates y tres modos
  (por pop, por push y parando al descubrir la meta); mano derecha
  e izquierda, con las cuatro direcciones iniciales.

El mejor ajuste (error total **149**) es backtracker + `random` +
20 bucles: mano derecha/dir Este 309/88, DFS SNOE/pop 361/150, BFS
NESW/pop 469/68, A\* desempate solo-f por push 329/68. La
combinación canónica adoptada aquí (hunt-and-kill + 40 bucles, mano
derecha, DFS push orden S,N,O,E, BFS pop, A\* (f,h) por pop) queda
7.ª en la tabla, con error total **199** (325/110, 371/158, 510/70,
454/70). Incluso con las convenciones estándar de conteo, backtracker
+ 10 bucles (error 188) y + 20 bucles (190) ajustan mejor que el
canónico; la combinación canónica se mantiene porque es la
documentada en v0.1.0 y cambiar de generador cambiaría todos los
números del proyecto (12229, estadística, figuras): es una decisión
pendiente, no un ajuste a posteriori.

La vía del conteo está cerrada: A\* por push da 483, parando al
descubrir 482 y con desempate solo-f 478 (sin closed set; con closed
set, 469); BFS por push 514; la mano izquierda 95/74; DFS por pop
340 y por caminata 539 (538 con la convención anterior, sin contar
la celda inicial). Ninguna variante acerca los 365/450 del reel, así
que la discrepancia es casi seguro el laberinto, no el conteo: en el
laberinto del reel, A\* expande muchos menos nodos, lo que sugiere
un generador distinto (o un laberinto con menos ramificación en la
zona de la meta) cuyo código no es público. Los números propios se
documentan tal cual; **los de referencia no se inventaron ni se
forzaron**: son los del reel y se muestran aparte.

## Estructura

```
laberinto/
  core.py    Generador + 4 algoritmos + conteo + ASCII (núcleo portable)
  stats.py   Estadística en N laberintos (Numba + procesos)
  viz.py     Figuras 2×2, frames y datos de animación (matplotlib)
  bench.py   CLI / benchmark (JSON, ASCII, --stats)
tests/       pytest: determinismo, camino más corto, números 12229, isla
             (Numba vs Python), resumir, CLI bench, _quitar_bucles,
             generador (bucles y Prim), frames por paso absoluto
scripts/     demo_isla.py, buscar_isla.py, barrido_reproduccion.py,
             generar_figuras.py
out/         carrera_2x2.png, frames, animacion_12229.json,
             tabla_resumen.png, isla_2x2.png, estadistica_20000.{json,csv},
             barrido_reproduccion.{csv,_resumen.json}
LICENSE      MIT
```

Licencia: MIT. Reox Lab, 2026.
