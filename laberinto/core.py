# -*- coding: utf-8 -*-
"""Nucleo del proyecto laberinto-busqueda (Reox Lab).

Problema autocontenido y determinista, pensado tambien como referencia
para la serie de comparacion de lenguajes: el generador y los cuatro
algoritmos dependen solo de (semilla, filas, columnas, bucles) y de una
interfaz de entrada/salida simple (ver laberinto/bench.py y README).

Representacion: el laberinto es una rejilla de filas x columnas
celdas. Cada celda guarda una mascara de 4 bits con las direcciones
abiertas: Norte=1, Este=2, Sur=4, Oeste=8. La entrada es la esquina
superior izquierda (0, 0) y la salida la esquina inferior derecha
(filas-1, columnas-1). Las paredes exteriores nunca se abren.

Generador canonico (ver README, seccion de discrepancia): hunt-and-kill
con 40 bucles y random.Random(semilla). El mejor ajuste del barrido
de reproduccion (scripts/barrido_reproduccion.py) es backtracker +
20 bucles (error total 149 con variantes de conteo no estandar; 190
con las convenciones estandar). La combinacion canonica adoptada es
esta, con las convenciones estandar de conteo (error total 199): es
la documentada en v0.1.0 y cambiarla de generador cambiaria todos
los numeros del proyecto, asi que es una decision pendiente, no un
ajuste a posteriori. Los numeros propios se documentan tal cual en
el README, sin inventar los de referencia, porque el codigo
original del autor no es publico.

REQUISITO DE LA INTERFAZ (portabilidad): el generador canonico depende
de ``random.Random`` de CPython, es decir, del generador Mersenne
Twister y de la secuencia exacta de ``randrange``/``shuffle``. Una
reimplementacion en otro lenguaje solo produce el mismo laberinto (mismo
ASCII, mismo SHA-256) si reproduce bit a bit esa secuencia aleatoria;
cualquier otro PRNG da otro laberinto valido pero distinto. El metodo
``metodo_rng="numpy"`` existe solo para el barrido de reproduccion y NO
es canonico.
"""

import heapq
import random
from collections import deque

import numpy as np

# Direcciones: (delta_fila, delta_columna, bit_propio, bit_opuesto).
_DIRECCIONES = ((-1, 0, 1, 4), (0, 1, 2, 8), (1, 0, 4, 1), (0, -1, 8, 2))
# Ordenes de vecinos que se prueban en el barrido de reproduccion.
ORDEN_NESW = (0, 1, 2, 3)  # Norte, Este, Sur, Oeste.
ORDEN_ESWN = (1, 2, 3, 0)  # Este, Sur, Oeste, Norte.
ORDEN_SENW = (2, 1, 0, 3)  # Sur, Este, Norte, Oeste.

# Parametros canonicos del proyecto (semilla 12229 del reel).
FILAS = 21
COLUMNAS = 25
SEMILLA = 12229
BUCLES = 40
# Orden de vecinos de DFS (Sur, Norte, Oeste, Este) y conteo al
# descubrir celdas (push): es la combinacion del barrido de
# reproduccion que mejor ajusta los numeros del reel (DFS 371 pisadas
# exactas). Ver README, seccion de discrepancia.
ORDEN_DFS = (2, 0, 3, 1)


def _abrir_pared(abierto, f, c, bit, opuesto, nf, nc):
    """Abre la pared entre dos celdas vecinas (las conecta).

    Parametros:
        abierto: mascara de direcciones abiertas (se modifica in situ).
        f, c: fila y columna de la primera celda.
        bit: bit de la direccion desde (f, c) hacia (nf, nc).
        opuesto: bit de la direccion contraria, en (nf, nc).
        nf, nc: fila y columna de la segunda celda.

    Devuelve:
        Nada.
    """
    abierto[f, c] |= bit
    abierto[nf, nc] |= opuesto


def _abrir_bucles(abierto, bucles, elegir):
    """Abre bucles paredes interiores al azar para crear ciclos.

    Cada pared elegida une dos celdas que ya estaban conectadas por
    otro camino, asi que cada apertura crea exactamente un ciclo nuevo.
    Sin bucles el laberinto es perfecto (un unico camino entre dos
    celdas cualesquiera).

    Parametros:
        abierto: mascara de direcciones abiertas (se modifica in situ).
        bucles: numero de paredes interiores que se abren.
        elegir: funcion elegir(n) que devuelve un entero en [0, n).

    Devuelve:
        Nada.
    """
    filas, columnas = abierto.shape
    # Paredes interiores cerradas al entrar, en orden fila a fila (este
    # y sur de cada celda): el mismo orden que recorreria la lista
    # reconstruida en cada paso de la version ingenua, asi la secuencia
    # aleatoria no cambia y el laberinto de una semilla es identico.
    # Los indices de las paredes aun cerradas se resuelven con numpy.
    paredes = []
    for f in range(filas):
        for c in range(columnas):
            if c + 1 < columnas and not abierto[f, c] & 2:
                paredes.append((f, c, 2, 8, f, c + 1))
            if f + 1 < filas and not abierto[f, c] & 4:
                paredes.append((f, c, 4, 1, f + 1, c))
    paredes = np.array(paredes, dtype=np.int64)
    cerrada = np.ones(len(paredes), dtype=bool)
    for _ in range(bucles):
        indices = np.flatnonzero(cerrada)
        if len(indices) == 0:
            break
        j = indices[elegir(len(indices))]
        f, c, bit, opuesto, nf, nc = paredes[j]
        cerrada[j] = False
        _abrir_pared(abierto, int(f), int(c), int(bit), int(opuesto),
                     int(nf), int(nc))


def _generar_backtracker(semilla, filas, columnas, bucles, orden, metodo_rng):
    """Genera un laberinto con backtracker iterativo (DFS aleatorizado).

    Camina desde (0, 0) tallando pasajes; al atascarse retrocede hasta
    encontrar una celda con vecinos sin visitar. Despues abre bucles
    paredes interiores al azar.

    Parametros:
        semilla: entero que fija toda la aleatoriedad.
        filas, columnas: tamano de la rejilla de celdas.
        bucles: paredes interiores extra que se abren (ciclos).
        orden: orden base de los vecinos antes de barajarlos.
        metodo_rng: "random" (random.Random) o "numpy"
            (numpy.random.Generator).

    Devuelve:
        Matriz numpy.uint8 (filas, columnas) con la mascara de
        direcciones abiertas de cada celda.
    """
    if metodo_rng == "numpy":
        rng = np.random.default_rng(semilla)
        barajar = lambda lista: rng.shuffle(lista)
        elegir = lambda n: int(rng.integers(0, n))
    else:
        rng = random.Random(semilla)
        barajar = rng.shuffle
        elegir = lambda n: rng.randrange(n)
    abierto = np.zeros((filas, columnas), dtype=np.uint8)
    visitado = np.zeros((filas, columnas), dtype=bool)
    pila = [(0, 0)]
    visitado[0, 0] = True
    while pila:
        f, c = pila[-1]
        vecinos = []
        for idx in orden:
            df, dc, bit, opuesto = _DIRECCIONES[idx]
            nf, nc = f + df, c + dc
            if 0 <= nf < filas and 0 <= nc < columnas and not visitado[nf, nc]:
                vecinos.append((nf, nc, bit, opuesto))
        if not vecinos:
            pila.pop()
            continue
        barajar(vecinos)
        nf, nc, bit, opuesto = vecinos[0]
        _abrir_pared(abierto, f, c, bit, opuesto, nf, nc)
        visitado[nf, nc] = True
        pila.append((nf, nc))
    _abrir_bucles(abierto, bucles, elegir)
    return abierto


def _generar_prim(semilla, filas, columnas, bucles, metodo_rng="random"):
    """Genera un laberinto con Prim aleatorizado.

    Empieza en (0, 0) con sus paredes en una frontera; en cada paso
    elige una pared al azar de la frontera, la abre si une una celda
    visitada con una sin visitar y anade las paredes de la celda nueva.
    Despues abre bucles paredes interiores al azar. Es uno de los tres
    generadores del barrido de reproduccion (ver scripts/).

    Parametros:
        semilla: entero que fija toda la aleatoriedad.
        filas, columnas: tamano de la rejilla de celdas.
        bucles: paredes interiores extra que se abren (ciclos).
        metodo_rng: "random" o "numpy" (ver _generar_backtracker).

    Devuelve:
        Matriz numpy.uint8 (filas, columnas) con la mascara de
        direcciones abiertas de cada celda.
    """
    if metodo_rng == "numpy":
        rng = np.random.default_rng(semilla)
        elegir = lambda n: int(rng.integers(0, n))
    else:
        rng = random.Random(semilla)
        elegir = lambda n: rng.randrange(n)
    abierto = np.zeros((filas, columnas), dtype=np.uint8)
    visitado = np.zeros((filas, columnas), dtype=bool)
    visitado[0, 0] = True
    # Frontera: paredes (f, c, bit, opuesto, nf, nc) desde una celda
    # visitada hacia una vecina sin visitar.
    frontera = []
    for df, dc, bit, opuesto in _DIRECCIONES:
        nf, nc = 0 + df, 0 + dc
        if 0 <= nf < filas and 0 <= nc < columnas:
            frontera.append((0, 0, bit, opuesto, nf, nc))
    while frontera:
        j = elegir(len(frontera))
        f, c, bit, opuesto, nf, nc = frontera.pop(j)
        if visitado[nf, nc]:
            continue
        _abrir_pared(abierto, f, c, bit, opuesto, nf, nc)
        visitado[nf, nc] = True
        for df, dc, bit2, opuesto2 in _DIRECCIONES:
            mf, mc = nf + df, nc + dc
            if (0 <= mf < filas and 0 <= mc < columnas
                    and not visitado[mf, mc]):
                frontera.append((nf, nc, bit2, opuesto2, mf, mc))
    _abrir_bucles(abierto, bucles, elegir)
    return abierto


def _generar_hunt(semilla, filas, columnas, bucles, metodo_rng="random"):
    """Genera un laberinto con hunt-and-kill (caza y mata).

    Fase de paseo: caminata aleatoria tallando pasajes hasta atascarse.
    Fase de caza: barrido fila a fila buscando la primera celda sin
    visitar con una vecina ya visitada; se abre la pared entre ambas y
    el paseo continua desde ahi. Despues abre bucles paredes
    interiores al azar. Es el generador canonico del proyecto.

    Parametros:
        semilla: entero que fija toda la aleatoriedad.
        filas, columnas: tamano de la rejilla de celdas.
        bucles: paredes interiores extra que se abren (ciclos).
        metodo_rng: "random" o "numpy" (ver _generar_backtracker).

    Devuelve:
        Matriz numpy.uint8 (filas, columnas) con la mascara de
        direcciones abiertas de cada celda.
    """
    if metodo_rng == "numpy":
        rng = np.random.default_rng(semilla)
        elegir = lambda n: int(rng.integers(0, n))
    else:
        rng = random.Random(semilla)
        elegir = lambda n: rng.randrange(n)
    abierto = np.zeros((filas, columnas), dtype=np.uint8)
    visitado = np.zeros((filas, columnas), dtype=bool)
    f, c = 0, 0
    visitado[0, 0] = True
    while True:
        while True:  # Paseo aleatorio hasta atascarse.
            opciones = []
            for df, dc, bit, opuesto in _DIRECCIONES:
                nf, nc = f + df, c + dc
                if 0 <= nf < filas and 0 <= nc < columnas and not visitado[nf, nc]:
                    opciones.append((nf, nc, bit, opuesto))
            if not opciones:
                break
            nf, nc, bit, opuesto = opciones[elegir(len(opciones))]
            _abrir_pared(abierto, f, c, bit, opuesto, nf, nc)
            visitado[nf, nc] = True
            f, c = nf, nc
        hallado = False  # Caza: primera celda libre junto a una visitada.
        for hf in range(filas):
            for hc in range(columnas):
                if visitado[hf, hc]:
                    continue
                for df, dc, bit, opuesto in _DIRECCIONES:
                    vf, vc = hf + df, hc + dc
                    if 0 <= vf < filas and 0 <= vc < columnas and visitado[vf, vc]:
                        _abrir_pared(abierto, hf, hc, bit, opuesto, vf, vc)
                        visitado[hf, hc] = True
                        f, c = hf, hc
                        hallado = True
                        break
                if hallado:
                    break
            if hallado:
                break
        if not hallado:
            break
    _abrir_bucles(abierto, bucles, elegir)
    return abierto


def generar_laberinto(semilla, filas=FILAS, columnas=COLUMNAS, bucles=BUCLES,
                      orden=ORDEN_NESW, metodo_rng="random",
                      metodo="hunt"):
    """Genera un laberinto determinista por semilla (punto de entrada).

    Parametros:
        semilla: entero que fija toda la aleatoriedad.
        filas: numero de filas de celdas (21 en el reel).
        columnas: numero de columnas de celdas (25 en el reel).
        bucles: paredes interiores extra que se abren (ciclos).
        orden: orden base de los vecinos (solo backtracker).
        metodo_rng: "random" o "numpy".
        metodo: "hunt" (hunt-and-kill, canonico), "backtracker" o "prim".

    Devuelve:
        Matriz numpy.uint8 (filas, columnas) con la mascara de
        direcciones abiertas de cada celda.
    """
    if metodo == "backtracker":
        return _generar_backtracker(semilla, filas, columnas, bucles,
                                    orden, metodo_rng)
    if metodo == "prim":
        return _generar_prim(semilla, filas, columnas, bucles, metodo_rng)
    return _generar_hunt(semilla, filas, columnas, bucles, metodo_rng)


def vecinos_abiertos(abierto, f, c, orden=ORDEN_NESW):
    """Devuelve las celdas vecinas alcanzables desde (f, c).

    Parametros:
        abierto: mascara de direcciones abiertas (ver generar_laberinto).
        f, c: fila y columna de la celda de origen.
        orden: orden en que se devuelven los vecinos.

    Devuelve:
        Lista de tuplas (nf, nc) en el orden pedido.
    """
    filas, columnas = abierto.shape
    salida = []
    for idx in orden:
        df, dc, bit, _op = _DIRECCIONES[idx]
        nf, nc = f + df, c + dc
        if 0 <= nf < filas and 0 <= nc < columnas and abierto[f, c] & bit:
            salida.append((nf, nc))
    return salida


def _camino_desde_padres(padres, inicio, meta):
    """Reconstruye el camino inicio->meta siguiendo padres.

    Parametros:
        padres: diccionario celda -> celda anterior (None en el inicio).
        inicio, meta: tuplas (fila, columna).

    Devuelve:
        Lista de celdas desde el inicio hasta la meta, ambas incluidas.
    """
    camino = [meta]
    while camino[-1] != inicio:
        camino.append(padres[camino[-1]])
    camino.reverse()
    return camino


def _quitar_bucles(recorrido):
    """Quita los ciclos de un recorrido, dejando un camino simple.

    Recorre el camino y, cada vez que una celda se repite, corta todo el
    bucle entre sus dos apariciones. Es lo que convierte el rastro de la
    mano (con repetidas) en su camino final sin rodeos.

    Parametros:
        recorrido: lista de celdas en orden de visita.

    Devuelve:
        Lista de celdas sin repetidas, del inicio a la meta.
    """
    camino, posicion = [], {}
    for celda in recorrido:
        if celda in posicion:
            # La celda ya esta al final del camino recortado: el bucle
            # se corta sin volver a meterla (si no, quedaria duplicada).
            del camino[posicion[celda] + 1:]
            posicion = {cel: i for i, cel in enumerate(camino)}
            continue
        camino.append(celda)
        posicion[celda] = len(camino) - 1
    return camino


def resolver_mano(abierto, inicio=(0, 0), meta=None, direccion_inicial=1):
    """Resuelve con la regla de la mano derecha (seguidor de pared).

    Mantiene siempre la mano derecha en la pared: en cada celda intenta
    girar a la derecha, si no seguir recto, si no girar a la izquierda
    y si no dar la vuelta. No tiene memoria ni mapa. El estado es
    (celda, direccion): si se repite, la mano da vueltas en circulo
    para siempre (caso de la isla interior) y se declara que no llega.

    Parametros:
        abierto: mascara de direcciones abiertas.
        inicio: celda de entrada.
        meta: celda de salida (por defecto la esquina opuesta).
        direccion_inicial: 0=Norte, 1=Este, 2=Sur, 3=Oeste.

    Devuelve:
        Diccionario con pisadas (celdas visitadas contando repetidas,
        la inicial cuenta como 1), camino (recorrido sin bucles),
        longitud (pasos del camino final) y recorrido (rastro
        completo). Si no llega (isla interior), pisadas, camino y
        longitud son None y recorrido es el rastro hasta que se
        detecta el ciclo.
    """
    filas, columnas = abierto.shape
    if meta is None:
        meta = (filas - 1, columnas - 1)
    # Derecha de cada direccion: N->E, E->S, S->O, O->N.
    derecha = (1, 2, 3, 0)
    izquierda = (3, 0, 1, 2)
    atras = (2, 3, 0, 1)
    f, c = inicio
    direccion = direccion_inicial
    recorrido = [(f, c)]
    vistos = {(f, c, direccion)}
    while (f, c) != meta:
        for candidata in (derecha[direccion], direccion,
                          izquierda[direccion], atras[direccion]):
            df, dc, bit, _op = _DIRECCIONES[candidata]
            nf, nc = f + df, c + dc
            if 0 <= nf < filas and 0 <= nc < columnas and abierto[f, c] & bit:
                direccion, f, c = candidata, nf, nc
                break
        else:  # Sin salida (no deberia pasar dentro del laberinto).
            return {"pisadas": None, "camino": None, "longitud": None,
                    "recorrido": recorrido}
        if (f, c, direccion) in vistos:  # Ciclo: da vueltas sin llegar.
            recorrido.append((f, c))
            return {"pisadas": None, "camino": None, "longitud": None,
                    "recorrido": recorrido}
        vistos.add((f, c, direccion))
        recorrido.append((f, c))
    camino = _quitar_bucles(recorrido)
    return {"pisadas": len(recorrido), "camino": camino,
            "longitud": len(camino) - 1, "recorrido": recorrido}


def resolver_dfs(abierto, inicio=(0, 0), meta=None, orden=ORDEN_NESW,
                 contar="push"):
    """Resuelve con busqueda en profundidad (DFS) iterativa.

    Explora un camino hasta el fondo y retrocede al atascarse. El orden
    de los vecinos es fijo (no aleatorio): es el mismo para todos los
    laberintos de la estadistica.

    Parametros:
        abierto: mascara de direcciones abiertas.
        inicio, meta: celdas de entrada y salida.
        orden: orden de expansion de los vecinos.
        contar: "push" cuenta celdas al descubrirlas (meter en la pila);
            "pop" las cuenta al sacarlas de la pila; "walk" cuenta cada
            paso de la caminata, incluidos los retrocesos (misma regla
            que la mano: el punto camina y vuelve sobre sus pasos).

    Devuelve:
        Diccionario con pisadas, camino y longitud (pasos).
    """
    filas, columnas = abierto.shape
    if meta is None:
        meta = (filas - 1, columnas - 1)
    if contar == "walk":
        return _dfs_caminata(abierto, inicio, meta, orden)
    padres = {inicio: None}
    pila = [inicio]
    pisadas = 1 if contar == "push" else 0
    orden_visita = [inicio] if contar == "push" else []
    while pila:
        celda = pila.pop()
        if contar == "pop":
            pisadas += 1
            orden_visita.append(celda)
        if celda == meta:
            break
        for vecina in reversed(vecinos_abiertos(abierto, *celda, orden=orden)):
            if vecina not in padres:
                padres[vecina] = celda
                pila.append(vecina)
                if contar == "push":
                    pisadas += 1
                    orden_visita.append(vecina)
    camino = _camino_desde_padres(padres, inicio, meta)
    return {"pisadas": pisadas, "camino": camino,
            "longitud": len(camino) - 1, "orden": orden_visita}


def _dfs_caminata(abierto, inicio, meta, orden):
    """DFS como caminata: avanza al primer vecino sin visitar y, al
    atascarse, retrocede un paso; cada paso (ida o vuelta) es una
    pisada. El camino final es el del arbol DFS.

    Convencion de conteo: la celda inicial cuenta como 1 pisada (igual
    que la mano y que DFS por push), asi ``len(orden) == pisadas``.
    Al retroceder se anota la celda a la que se vuelve; si la pila se
    vacia no queda a donde retroceder y la caminata termina sin contar
    un paso extra ni duplicar la celda actual.

    Parametros:
        abierto: mascara de direcciones abiertas.
        inicio, meta: celdas de entrada y salida.
        orden: orden de expansion de los vecinos.

    Devuelve:
        Diccionario con pisadas, camino y longitud (pasos).
    """
    padres = {inicio: None}
    pila = [inicio]
    visitadas = {inicio}
    pisadas = 1  # La celda inicial cuenta como 1.
    orden_visita = [inicio]
    while pila:
        celda = pila[-1]
        if celda == meta:
            break
        avance = None
        for vecina in vecinos_abiertos(abierto, *celda, orden=orden):
            if vecina not in visitadas:
                avance = vecina
                break
        if avance is None:
            pila.pop()
            if not pila:
                break  # Sin a donde retroceder: fin de la caminata.
            pisadas += 1  # Paso de retroceso.
            orden_visita.append(pila[-1])
            continue
        visitadas.add(avance)
        padres[avance] = celda
        pila.append(avance)
        pisadas += 1  # Paso hacia adelante.
        orden_visita.append(avance)
    camino = _camino_desde_padres(padres, inicio, meta)
    return {"pisadas": pisadas, "camino": camino,
            "longitud": len(camino) - 1, "orden": orden_visita}


def resolver_bfs(abierto, inicio=(0, 0), meta=None, orden=ORDEN_NESW,
                 contar="pop"):
    """Resuelve con busqueda en anchura (BFS).

    Expande por niveles y garantiza el camino mas corto en grafos sin
    pesos. El conteo por defecto ("pop") cuenta celdas al sacarlas de
    la cola; "push" las cuenta al descubrirlas.

    Parametros y devolucion: como en resolver_dfs.
    """
    filas, columnas = abierto.shape
    if meta is None:
        meta = (filas - 1, columnas - 1)
    padres = {inicio: None}
    cola = deque([inicio])
    pisadas = 1 if contar == "push" else 0
    orden_visita = [inicio] if contar == "push" else []
    while cola:
        celda = cola.popleft()
        if contar == "pop":
            pisadas += 1
            orden_visita.append(celda)
        if celda == meta:
            break
        for vecina in vecinos_abiertos(abierto, *celda, orden=orden):
            if vecina not in padres:
                padres[vecina] = celda
                cola.append(vecina)
                if contar == "push":
                    pisadas += 1
                    orden_visita.append(vecina)
    camino = _camino_desde_padres(padres, inicio, meta)
    return {"pisadas": pisadas, "camino": camino,
            "longitud": len(camino) - 1, "orden": orden_visita}


def resolver_astar(abierto, inicio=(0, 0), meta=None, orden=ORDEN_NESW):
    """Resuelve con A* y heuristica de Manhattan.

    La heuristica es admisible (nunca sobreestima en rejilla sin pesos),
    asi que garantiza el camino mas corto. Los empates en f se rompen
    por menor h (mas cerca de la meta) y luego por orden de insercion.
    Un nodo re-descubierto con mejor g deja una entrada obsoleta en el
    heap: al extraerla se descarta sin contarla (closed set), asi cada
    celda se expande como mucho una vez.

    Parametros y devolucion: como en resolver_dfs, con pisadas =
    nodos sacados de la cola de prioridad hasta extraer la meta,
    sin contar las entradas obsoletas del heap.
    """
    filas, columnas = abierto.shape
    if meta is None:
        meta = (filas - 1, columnas - 1)
    def heuristica(celda):
        return abs(celda[0] - meta[0]) + abs(celda[1] - meta[1])
    padres = {inicio: None}
    g = {inicio: 0}
    cerrado = set()
    contador = 0
    heap = [(heuristica(inicio), heuristica(inicio), contador, inicio)]
    pisadas = 0
    orden_visita = []
    while heap:
        _f, _h, _n, celda = heapq.heappop(heap)
        if celda in cerrado:
            # Entrada obsoleta: el nodo ya se expandio con mejor g.
            continue
        cerrado.add(celda)
        pisadas += 1
        orden_visita.append(celda)
        if celda == meta:
            break
        for vecina in vecinos_abiertos(abierto, *celda, orden=orden):
            nuevo_g = g[celda] + 1
            if vecina not in g or nuevo_g < g[vecina]:
                g[vecina] = nuevo_g
                padres[vecina] = celda
                contador += 1
                h = heuristica(vecina)
                heapq.heappush(heap, (nuevo_g + h, h, contador, vecina))
    camino = _camino_desde_padres(padres, inicio, meta)
    return {"pisadas": pisadas, "camino": camino,
            "longitud": len(camino) - 1, "orden": orden_visita}


def comparar(abierto, **opciones):
    """Resuelve el mismo laberinto con los cuatro algoritmos.

    Parametros:
        abierto: mascara de direcciones abiertas.
        opciones: se pasan tal cual a los resolvedores (orden, contar...),
            pero cada una solo llega al algoritmo que la entiende
            ("walk" es un modo de DFS y nunca llega a BFS).

    Devuelve:
        Diccionario {"mano": ..., "dfs": ..., "bfs": ..., "astar": ...}
        con el resultado de cada resolvedor.
    """
    # Convenciones canonicas: mano derecha; DFS con orden ORDEN_DFS
    # contando celdas al descubrirlas; BFS por niveles contando
    # extracciones; A* (f, h).
    # Cada opcion solo llega al algoritmo que la entiende: "walk" es
    # un modo de DFS y envenenaria a BFS (resolver_bfs con
    # contar="walk" devolveria pisadas 0), asi que BFS solo recibe
    # "push" o "pop" y cualquier otro valor vuelve a su defecto.
    dfs_opciones = {"orden": ORDEN_DFS, "contar": "push"}
    dfs_opciones.update({k: v for k, v in opciones.items()
                         if k in ("orden", "contar")})
    bfs_opciones = {"orden": ORDEN_NESW, "contar": "pop"}
    bfs_opciones.update({k: v for k, v in opciones.items()
                         if k == "orden"
                         or (k == "contar" and v in ("push", "pop"))})
    return {
        "mano": resolver_mano(abierto, **{k: v for k, v in opciones.items()
                                           if k in ("direccion_inicial",)}),
        "dfs": resolver_dfs(abierto, **dfs_opciones),
        "bfs": resolver_bfs(abierto, **bfs_opciones),
        "astar": resolver_astar(abierto, **{k: v for k, v in opciones.items()
                                             if k in ("orden",)}),
    }


def a_ascii(abierto, inicio=(0, 0), meta=None):
    """Serializa el laberinto a arte ASCII (interfaz entre lenguajes).

    Formato canonico para la serie de lenguajes: rejilla de
    (2*filas+1) x (2*columnas+1) caracteres; '#' es pared, ' ' es paso,
    'S' la entrada y 'G' la salida. Dos implementaciones del mismo
    generador deben producir exactamente este texto para la misma
    semilla (comparar con el hash SHA-256 del texto). Eso exige
    reproducir la secuencia aleatoria de ``random.Random`` de CPython
    (ver el docstring del modulo): otro PRNG da otro laberinto.

    Parametros:
        abierto: mascara de direcciones abiertas.
        inicio, meta: celdas de entrada y salida.

    Devuelve:
        Cadena multilinea con el laberinto dibujado.
    """
    filas, columnas = abierto.shape
    if meta is None:
        meta = (filas - 1, columnas - 1)
    alto, ancho = 2 * filas + 1, 2 * columnas + 1
    rejilla = [["#"] * ancho for _ in range(alto)]
    for f in range(filas):
        for c in range(columnas):
            rejilla[2 * f + 1][2 * c + 1] = " "
            if abierto[f, c] & 2:
                rejilla[2 * f + 1][2 * c + 2] = " "
            if abierto[f, c] & 4:
                rejilla[2 * f + 2][2 * c + 1] = " "
    rejilla[2 * inicio[0] + 1][2 * inicio[1] + 1] = "S"
    rejilla[2 * meta[0] + 1][2 * meta[1] + 1] = "G"
    return "\n".join("".join(fila) for fila in rejilla)


def desde_ascii(texto):
    """Reconstruye la mascara de direcciones abiertas desde ASCII.

    Inversa de a_ascii: lee la rejilla de caracteres y devuelve la
    matriz de mascaras. 'S' y 'G' se tratan como celdas libres.

    Parametros:
        texto: cadena multilinea en el formato de a_ascii.

    Devuelve:
        Matriz numpy.uint8 de forma (filas, columnas).
    """
    lineas = texto.strip("\n").split("\n")
    filas = (len(lineas) - 1) // 2
    columnas = (len(lineas[0]) - 1) // 2
    abierto = np.zeros((filas, columnas), dtype=np.uint8)
    for f in range(filas):
        for c in range(columnas):
            if lineas[2 * f + 1][2 * c + 2] == " ":
                abierto[f, c] |= 2
                abierto[f, c + 1] |= 8
            if lineas[2 * f + 2][2 * c + 1] == " ":
                abierto[f, c] |= 4
                abierto[f + 1, c] |= 1
    return abierto
