# -*- coding: utf-8 -*-
"""Barrido de reproduccion: buscar el generador que mejor ajusta los
numeros del reel de referencia.

El reel de Rafael Espigares (@hieratico.ia, 2026-11-25) da, en un
laberinto 21x25 con bucles, mano 357/118, A* 365/70, DFS 371/148 y
BFS 450/70 (pisadas/camino). El codigo original del autor no es
publico, asi que este script barre generadores, RNG, bucles,
orientaciones y variantes de conteo buscando el mejor ajuste, y
guarda la tabla completa para que la afirmacion del README sea
auditable. El error total es la suma de las diferencias absolutas
de los ocho numeros (4 pisadas + 4 longitudes).

Barrido principal (3 generadores estandar): backtracker, Prim y
hunt-and-kill, con random.Random y numpy.random.Generator, bucles de
0 a 200, rejillas 21x25 y 25x21, y meta en ambas esquinas opuestas.
Ampliacion: Kruskal, Aldous-Broder, Wilson, Eller, Sidewinder y
growing-tree; variantes de hunt-and-kill (vecino de caza aleatorio,
otro inicio de paseo) y bucles tipo braid (abrir paredes en celdas
sin salida en vez de al azar). Los generadores de la ampliacion solo
se prueban con random.Random y bucles 0/40/100.

Variantes de conteo por laberinto: mano derecha/izquierda con las 4
direcciones iniciales; DFS con 4 ordenes x push/pop/walk; BFS con 4
ordenes x push/pop; A* con 2 desempates x 3 modos (pop, push,
parar al descubrir la meta). El mejor ajuste de cada laberinto es el
minimo sobre todas las combinaciones de variantes.

Uso: python scripts/barrido_reproduccion.py [--salida out/barrido_reproduccion]
Escribe <salida>.csv (una fila por laberinto) y <salida>_resumen.json
(top 10 + error de la combinacion canonica).
"""
import argparse
import csv
import heapq
import itertools
import json
import random
import sys
sys.path.insert(0, '.')

import numpy as np

from laberinto.core import (_DIRECCIONES, _abrir_bucles, _abrir_pared,
                            _quitar_bucles, ORDEN_DFS, ORDEN_ESWN, ORDEN_NESW,
                            ORDEN_SENW, generar_laberinto, resolver_bfs,
                            resolver_dfs)
from laberinto.core import resolver_astar as _resolver_astar_core
from laberinto.core import resolver_mano as _resolver_mano_core

# Numeros del reel de referencia (pisadas, longitud de camino).
REEL = {"mano": (357, 118), "astar": (365, 70), "dfs": (371, 148),
        "bfs": (450, 70)}
ORDENES = {"NESW": ORDEN_NESW, "SNOE": ORDEN_DFS, "ESWN": ORDEN_ESWN,
           "SENW": ORDEN_SENW}
BUCLES_PRINCIPAL = (0, 10, 20, 30, 40, 50, 75, 100, 150, 200)
BUCLES_AMPLIACION = (0, 40, 100)


def _error_total(numeros):
    """Suma de diferencias absolutas de los 8 numeros contra el reel.

    Parametros:
        numeros: dict algoritmo -> (pisadas, longitud).

    Devuelve:
        Entero con el error total.
    """
    total = 0
    for clave, (pisadas, longitud) in numeros.items():
        rp, rl = REEL[clave]
        total += abs(pisadas - rp) + abs(longitud - rl)
    return total


def _elegir_y_barajar(metodo_rng, semilla):
    """Devuelve (elegir, barajar) segun el metodo de RNG pedido.

    Parametros:
        metodo_rng: "random" o "numpy".
        semilla: entero que fija toda la aleatoriedad.

    Devuelve:
        Tupla (elegir, barajar): elegir(n) da un entero en [0, n);
        barajar(lista) la mezcla in situ.
    """
    if metodo_rng == "numpy":
        rng = np.random.default_rng(semilla)
        return (lambda n: int(rng.integers(0, n))), rng.shuffle
    rng = random.Random(semilla)
    return (lambda n: rng.randrange(n)), rng.shuffle


def _generar_kruskal(semilla, filas, columnas, bucles):
    """Genera un laberinto con Kruskal aleatorizado.

    Une celdas al azar con union-find hasta conectarlas todas; despues
    abre bucles paredes interiores al azar.

    Parametros:
        semilla, filas, columnas, bucles: como en generar_laberinto.

    Devuelve:
        Matriz numpy.uint8 (filas, columnas) con las mascaras.
    """
    elegir, _barajar = _elegir_y_barajar("random", semilla)
    abierto = np.zeros((filas, columnas), dtype=np.uint8)
    padre = list(range(filas * columnas))

    def raiz(i):
        """Raiz del conjunto de i con compresion de caminos."""
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    paredes = []
    for f in range(filas):
        for c in range(columnas):
            if c + 1 < columnas:
                paredes.append((f, c, 2, 8, f, c + 1))
            if f + 1 < filas:
                paredes.append((f, c, 4, 1, f + 1, c))
    indices = list(range(len(paredes)))
    random.Random(semilla + 1).shuffle(indices)
    for j in indices:
        f, c, bit, opuesto, nf, nc = paredes[j]
        a, b = f * columnas + c, nf * columnas + nc
        ra, rb = raiz(a), raiz(b)
        if ra != rb:
            padre[ra] = rb
            _abrir_pared(abierto, f, c, bit, opuesto, nf, nc)
    _abrir_bucles(abierto, bucles, elegir)
    return abierto


def _generar_aldous_broder(semilla, filas, columnas, bucles):
    """Genera un laberinto con Aldous-Broder (paseo aleatorio).

    Camina al azar desde (0, 0) tallando el pasaje cada vez que pisa
    una celda nueva, hasta visitarlas todas; despues abre bucles.

    Parametros:
        semilla, filas, columnas, bucles: como en generar_laberinto.

    Devuelve:
        Matriz numpy.uint8 (filas, columnas) con las mascaras.
    """
    elegir, _barajar = _elegir_y_barajar("random", semilla)
    abierto = np.zeros((filas, columnas), dtype=np.uint8)
    visitado = np.zeros((filas, columnas), dtype=bool)
    f, c = 0, 0
    visitado[0, 0] = True
    pendientes = filas * columnas - 1
    while pendientes:
        opciones = []
        for df, dc, bit, opuesto in _DIRECCIONES:
            nf, nc = f + df, c + dc
            if 0 <= nf < filas and 0 <= nc < columnas:
                opciones.append((nf, nc, bit, opuesto))
        nf, nc, bit, opuesto = opciones[elegir(len(opciones))]
        if not visitado[nf, nc]:
            _abrir_pared(abierto, f, c, bit, opuesto, nf, nc)
            visitado[nf, nc] = True
            pendientes -= 1
        f, c = nf, nc
    _abrir_bucles(abierto, bucles, elegir)
    return abierto


def _generar_wilson(semilla, filas, columnas, bucles):
    """Genera un laberinto con Wilson (paseos aleatorios sin bucles).

    Paseos aleatorios con borrado de bucles desde celdas sin visitar
    hasta tocar el arbol; despues abre bucles paredes al azar.

    Parametros:
        semilla, filas, columnas, bucles: como en generar_laberinto.

    Devuelve:
        Matriz numpy.uint8 (filas, columnas) con las mascaras.
    """
    elegir, _barajar = _elegir_y_barajar("random", semilla)
    abierto = np.zeros((filas, columnas), dtype=np.uint8)
    en_arbol = np.zeros((filas, columnas), dtype=bool)
    en_arbol[0, 0] = True
    pendientes = filas * columnas - 1
    while pendientes:
        # Primera celda fuera del arbol, en orden fila a fila.
        inicio = None
        for f in range(filas):
            for c in range(columnas):
                if not en_arbol[f, c]:
                    inicio = (f, c)
                    break
            if inicio is not None:
                break
        # Paseo con borrado de bucles hasta tocar el arbol.
        paseo = [inicio]
        posicion = {inicio: 0}
        f, c = inicio
        while not en_arbol[f, c]:
            opciones = []
            for df, dc, _bit, _op in _DIRECCIONES:
                nf, nc = f + df, c + dc
                if 0 <= nf < filas and 0 <= nc < columnas:
                    opciones.append((nf, nc))
            nf, nc = opciones[elegir(len(opciones))]
            if (nf, nc) in posicion:
                del paseo[posicion[(nf, nc)] + 1:]
                posicion = {cel: i for i, cel in enumerate(paseo)}
            else:
                paseo.append((nf, nc))
                posicion[(nf, nc)] = len(paseo) - 1
            f, c = nf, nc
        for (f0, c0), (f1, c1) in zip(paseo, paseo[1:]):
            for df, dc, bit, opuesto in _DIRECCIONES:
                if f0 + df == f1 and c0 + dc == c1:
                    _abrir_pared(abierto, f0, c0, bit, opuesto, f1, c1)
                    break
            if not en_arbol[f0, c0]:
                en_arbol[f0, c0] = True
                pendientes -= 1
    _abrir_bucles(abierto, bucles, elegir)
    return abierto


def _generar_eller(semilla, filas, columnas, bucles):
    """Genera un laberinto con Eller (fila a fila, por conjuntos).

    Recorre la rejilla fila a fila uniendo celdas vecinas del mismo
    conjunto al azar y bajando al menos una celda por conjunto a la
    fila siguiente; despues abre bucles paredes al azar.

    Parametros:
        semilla, filas, columnas, bucles: como en generar_laberinto.

    Devuelve:
        Matriz numpy.uint8 (filas, columnas) con las mascaras.
    """
    elegir, _barajar = _elegir_y_barajar("random", semilla)
    abierto = np.zeros((filas, columnas), dtype=np.uint8)
    conjunto = list(range(columnas))
    siguiente_id = columnas
    for f in range(filas):
        # Unir celdas vecinas de la fila al azar (si son de conjuntos
        # distintos; en la ultima fila se unen siempre).
        for c in range(columnas - 1):
            if f == filas - 1 or (conjunto[c] != conjunto[c + 1]
                                  and elegir(2) == 0):
                viejo = conjunto[c + 1]
                _abrir_pared(abierto, f, c, 2, 8, f, c + 1)
                for i in range(columnas):
                    if conjunto[i] == viejo:
                        conjunto[i] = conjunto[c]
        if f == filas - 1:
            break
        # Bajar al menos una celda por conjunto a la fila siguiente.
        conjuntos = {}
        for c in range(columnas):
            conjuntos.setdefault(conjunto[c], []).append(c)
        nuevo = [None] * columnas
        for grupo in conjuntos.values():
            bajan = [c for c in grupo if elegir(2) == 0]
            if not bajan:
                bajan = [grupo[elegir(len(grupo))]]
            for c in bajan:
                _abrir_pared(abierto, f, c, 4, 1, f + 1, c)
                nuevo[c] = conjunto[c]
        for c in range(columnas):
            if nuevo[c] is None:
                nuevo[c] = siguiente_id
                siguiente_id += 1
        conjunto = nuevo
    _abrir_bucles(abierto, bucles, elegir)
    return abierto


def _generar_sidewinder(semilla, filas, columnas, bucles):
    """Genera un laberinto con Sidewinder (tramos por fila).

    En cada fila avanza en tramos uniendo celdas vecinas al azar; al
    cerrar cada tramo, talla hacia el NORTE desde una de sus celdas
    (en la primera fila los tramos nunca se cierran: siempre van al
    este). Asi cada tramo queda conectado con la fila superior.
    Despues abre bucles paredes al azar.

    Parametros:
        semilla, filas, columnas, bucles: como en generar_laberinto.

    Devuelve:
        Matriz numpy.uint8 (filas, columnas) con las mascaras.
    """
    elegir, _barajar = _elegir_y_barajar("random", semilla)
    abierto = np.zeros((filas, columnas), dtype=np.uint8)
    for f in range(filas):
        tramo = []
        for c in range(columnas):
            tramo.append(c)
            en_borde_este = (c == columnas - 1)
            en_borde_norte = (f == 0)
            cerrar = en_borde_este or (
                not en_borde_norte and elegir(2) == 0)
            if cerrar:
                if not en_borde_norte:
                    subida = tramo[elegir(len(tramo))]
                    _abrir_pared(abierto, f, subida, 1, 4, f - 1, subida)
                tramo = []
            else:
                _abrir_pared(abierto, f, c, 2, 8, f, c + 1)
    _abrir_bucles(abierto, bucles, elegir)
    return abierto


def _generar_growing_tree(semilla, filas, columnas, bucles):
    """Genera un laberinto con growing-tree (elegir celda al azar).

    Como el backtracker, pero en cada paso se elige una celda al azar
    de la lista activa en vez de la ultima; despues abre bucles.

    Parametros:
        semilla, filas, columnas, bucles: como en generar_laberinto.

    Devuelve:
        Matriz numpy.uint8 (filas, columnas) con las mascaras.
    """
    elegir, _barajar = _elegir_y_barajar("random", semilla)
    abierto = np.zeros((filas, columnas), dtype=np.uint8)
    visitado = np.zeros((filas, columnas), dtype=bool)
    visitado[0, 0] = True
    activas = [(0, 0)]
    while activas:
        f, c = activas[elegir(len(activas))]
        vecinos = []
        for df, dc, bit, opuesto in _DIRECCIONES:
            nf, nc = f + df, c + dc
            if (0 <= nf < filas and 0 <= nc < columnas
                    and not visitado[nf, nc]):
                vecinos.append((nf, nc, bit, opuesto))
        if not vecinos:
            activas.remove((f, c))
            continue
        nf, nc, bit, opuesto = vecinos[elegir(len(vecinos))]
        _abrir_pared(abierto, f, c, bit, opuesto, nf, nc)
        visitado[nf, nc] = True
        activas.append((nf, nc))
    _abrir_bucles(abierto, bucles, elegir)
    return abierto


def _generar_hunt_variante(semilla, filas, columnas, bucles,
                           caza_aleatoria=False, inicio=(0, 0)):
    """Hunt-and-kill con variantes: caza aleatoria y otro inicio.

    Igual que el hunt-and-kill canonico, pero la caza puede elegir al
    azar la vecina visitada (en vez de la primera en orden NESW) y el
    paseo puede empezar en otra celda. Despues abre bucles.

    Parametros:
        semilla, filas, columnas, bucles: como en generar_laberinto.
        caza_aleatoria: si es True, la caza elige al azar entre las
            vecinas visitadas de la celda hallada.
        inicio: celda donde empieza el primer paseo.

    Devuelve:
        Matriz numpy.uint8 (filas, columnas) con las mascaras.
    """
    elegir, _barajar = _elegir_y_barajar("random", semilla)
    abierto = np.zeros((filas, columnas), dtype=np.uint8)
    visitado = np.zeros((filas, columnas), dtype=bool)
    f, c = inicio
    visitado[f, c] = True
    while True:
        while True:  # Paseo aleatorio hasta atascarse.
            opciones = []
            for df, dc, bit, opuesto in _DIRECCIONES:
                nf, nc = f + df, c + dc
                if (0 <= nf < filas and 0 <= nc < columnas
                        and not visitado[nf, nc]):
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
                vecinas = []
                for df, dc, bit, opuesto in _DIRECCIONES:
                    vf, vc = hf + df, hc + dc
                    if (0 <= vf < filas and 0 <= vc < columnas
                            and visitado[vf, vc]):
                        vecinas.append((vf, vc, bit, opuesto))
                if vecinas:
                    vf, vc, bit, opuesto = (
                        vecinas[elegir(len(vecinas))] if caza_aleatoria
                        else vecinas[0])
                    _abrir_pared(abierto, hf, hc, bit, opuesto, vf, vc)
                    visitado[hf, hc] = True
                    f, c = hf, hc
                    hallado = True
                    break
            if hallado:
                break
        if not hallado:
            break
    _abrir_bucles(abierto, bucles, elegir)
    return abierto


def _abrir_bucles_braid(abierto, bucles, elegir):
    """Abre bucles tipo braid: quita celdas sin salida.

    En vez de abrir paredes al azar, abre una pared cerrada de una
    celda sin salida (con un solo pasaje) elegida al azar; cada
    apertura mata esa celda sin salida y crea un ciclo. Si ya no
    quedan celdas sin salida, completa con paredes al azar.

    Parametros:
        abierto: mascara de direcciones abiertas (se modifica in situ).
        bucles: numero de paredes que se abren.
        elegir: funcion elegir(n) que devuelve un entero en [0, n).
    """
    filas, columnas = abierto.shape
    for _ in range(bucles):
        sin_salida = []
        for f in range(filas):
            for c in range(columnas):
                if bin(int(abierto[f, c])).count("1") == 1:
                    sin_salida.append((f, c))
        if not sin_salida:
            _abrir_bucles(abierto, 1, elegir)
            continue
        f, c = sin_salida[elegir(len(sin_salida))]
        cerradas = []
        for df, dc, bit, opuesto in _DIRECCIONES:
            nf, nc = f + df, c + dc
            if (0 <= nf < filas and 0 <= nc < columnas
                    and not abierto[f, c] & bit):
                cerradas.append((bit, opuesto, nf, nc))
        if not cerradas:
            continue
        bit, opuesto, nf, nc = cerradas[elegir(len(cerradas))]
        _abrir_pared(abierto, f, c, bit, opuesto, nf, nc)


def _generar_hunt_braid(semilla, filas, columnas, bucles):
    """Hunt-and-kill con bucles tipo braid durante la generacion.

    Genera el laberinto perfecto con hunt-and-kill y despues abre los
    bucles quitando celdas sin salida (ver _abrir_bucles_braid).

    Parametros:
        semilla, filas, columnas, bucles: como en generar_laberinto.

    Devuelve:
        Matriz numpy.uint8 (filas, columnas) con las mascaras.
    """
    elegir, _barajar = _elegir_y_barajar("random", semilla)
    # Laberinto perfecto con hunt-and-kill (0 bucles) y luego braid.
    m = _generar_hunt_variante(semilla, filas, columnas, 0)
    _abrir_bucles_braid(m, bucles, elegir)
    return m


# Generadores de la ampliacion: nombre -> funcion(semilla, filas,
# columnas, bucles).
GENERADORES_EXTRA = {
    "kruskal": _generar_kruskal,
    "aldous-broder": _generar_aldous_broder,
    "wilson": _generar_wilson,
    "eller": _generar_eller,
    "sidewinder": _generar_sidewinder,
    "growing-tree": _generar_growing_tree,
    "hunt-caza-aleatoria": lambda s, f, c, b: _generar_hunt_variante(
        s, f, c, b, caza_aleatoria=True),
    "hunt-inicio-centro": lambda s, f, c, b: _generar_hunt_variante(
        s, f, c, b, inicio=(f // 2, c // 2)),
    "hunt-braid": _generar_hunt_braid,
}


def resolver_mano_variante(abierto, inicio, meta, direccion_inicial, lado):
    """Mano derecha o izquierda, con direccion inicial elegida.

    Igual que resolver_mano del nucleo, pero con el lado elegible:
    "derecha" mantiene la mano derecha en la pared y "izquierda" la
    izquierda. Es una variante solo del barrido, no del nucleo.

    Parametros:
        abierto: mascara de direcciones abiertas.
        inicio, meta: celdas de entrada y salida.
        direccion_inicial: 0=Norte, 1=Este, 2=Sur, 3=Oeste.
        lado: "derecha" o "izquierda".

    Devuelve:
        Diccionario con pisadas, camino y longitud (None si no llega).
    """
    filas, columnas = abierto.shape
    derecha = (1, 2, 3, 0)
    izquierda = (3, 0, 1, 2)
    atras = (2, 3, 0, 1)
    if lado == "izquierda":
        derecha, izquierda = izquierda, derecha
    f, c = inicio
    direccion = direccion_inicial
    recorrido = [(f, c)]
    vistos = {(f, c, direccion)}
    while (f, c) != meta:
        for candidata in (derecha[direccion], direccion,
                          izquierda[direccion], atras[direccion]):
            df, dc, bit, _op = _DIRECCIONES[candidata]
            nf, nc = f + df, c + dc
            if (0 <= nf < filas and 0 <= nc < columnas
                    and abierto[f, c] & bit):
                direccion, f, c = candidata, nf, nc
                break
        else:
            return {"pisadas": None, "camino": None, "longitud": None}
        if (f, c, direccion) in vistos:
            return {"pisadas": None, "camino": None, "longitud": None}
        vistos.add((f, c, direccion))
        recorrido.append((f, c))
    camino = _quitar_bucles(recorrido)
    return {"pisadas": len(recorrido), "camino": camino,
            "longitud": len(camino) - 1}


def resolver_astar_variante(abierto, inicio, meta, orden, desempate, modo):
    """A* con desempate y modo de conteo elegibles (solo barrido).

    Desempates: "fh" (menor f, luego menor h) y "f" (solo menor f).
    Modos: "pop" cuenta nodos extraidos hasta extraer la meta;
    "push" cuenta nodos metidos en el heap hasta extraer la meta;
    "descubrir" cuenta nodos metidos hasta descubrir (meter) la meta
    por primera vez. Siempre con closed set (ver core.resolver_astar).

    Parametros:
        abierto: mascara de direcciones abiertas.
        inicio, meta: celdas de entrada y salida.
        orden: orden de expansion de los vecinos.
        desempate: "fh" o "f".
        modo: "pop", "push" o "descubrir".

    Devuelve:
        Tupla (pisadas, longitud del camino mas corto).
    """
    filas, columnas = abierto.shape

    def heuristica(celda):
        return abs(celda[0] - meta[0]) + abs(celda[1] - meta[1])

    padres = {inicio: None}
    g = {inicio: 0}
    cerrado = set()
    contador = 0
    if desempate == "fh":
        heap = [(heuristica(inicio), heuristica(inicio), contador, inicio)]
    else:
        heap = [(heuristica(inicio), contador, inicio)]
    pisadas_push = 1
    pisadas_pop = 0
    while heap:
        if desempate == "fh":
            _f, _h, _n, celda = heapq.heappop(heap)
        else:
            _f, _n, celda = heapq.heappop(heap)
        if celda in cerrado:
            continue
        cerrado.add(celda)
        pisadas_pop += 1
        if celda == meta:
            break
        for vecina in _vecinos(abierto, celda, orden):
            nuevo_g = g[celda] + 1
            if vecina not in g or nuevo_g < g[vecina]:
                g[vecina] = nuevo_g
                padres[vecina] = celda
                contador += 1
                h = heuristica(vecina)
                if desempate == "fh":
                    heapq.heappush(heap, (nuevo_g + h, h, contador, vecina))
                else:
                    heapq.heappush(heap, (nuevo_g + h, contador, vecina))
                pisadas_push += 1
                if modo == "descubrir" and vecina == meta:
                    camino = _camino_desde_padres(padres, inicio, meta)
                    return pisadas_push, len(camino) - 1
    camino = _camino_desde_padres(padres, inicio, meta)
    pisadas = pisadas_pop if modo == "pop" else pisadas_push
    return pisadas, len(camino) - 1


def _vecinos(abierto, celda, orden):
    """Vecinas alcanzables desde celda, en el orden pedido.

    Parametros:
        abierto: mascara de direcciones abiertas.
        celda: tupla (fila, columna).
        orden: orden de los vecinos (indices NESW).

    Devuelve:
        Lista de tuplas (nf, nc).
    """
    filas, columnas = abierto.shape
    f, c = celda
    salida = []
    for idx in orden:
        df, dc, bit, _op = _DIRECCIONES[idx]
        nf, nc = f + df, c + dc
        if (0 <= nf < filas and 0 <= nc < columnas
                and abierto[f, c] & bit):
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


def evaluar_laberinto(abierto, inicio, meta):
    """Mejor ajuste de un laberinto sobre todas las variantes de conteo.

    Parametros:
        abierto: mascara de direcciones abiertas.
        inicio, meta: celdas de entrada y salida.

    Devuelve:
        Tupla (error, numeros, variantes): error total minimo, dict
        algoritmo -> (pisadas, longitud) de la mejor combinacion y
        dict algoritmo -> etiqueta de la variante que lo logra.
    """
    manos = []
    for lado in ("derecha", "izquierda"):
        for dir_ini in range(4):
            r = resolver_mano_variante(abierto, inicio, meta, dir_ini, lado)
            if r["pisadas"] is not None:
                manos.append(((r["pisadas"], r["longitud"]),
                              f"{lado}/dir{dir_ini}"))
    if not manos:
        # La mano no llega con ninguna variante: el laberinto queda
        # fuera del ajuste (error enorme, variante marcada).
        manos = [((10 ** 6, 10 ** 6), "sin-llegada")]
    dfss = []
    for nombre_orden, orden in ORDENES.items():
        for contar in ("push", "pop", "walk"):
            r = resolver_dfs(abierto, inicio, meta, orden=orden,
                             contar=contar)
            dfss.append(((r["pisadas"], r["longitud"]),
                         f"{nombre_orden}/{contar}"))
    bfss = []
    for nombre_orden, orden in ORDENES.items():
        for contar in ("push", "pop"):
            r = resolver_bfs(abierto, inicio, meta, orden=orden,
                             contar=contar)
            bfss.append(((r["pisadas"], r["longitud"]),
                         f"{nombre_orden}/{contar}"))
    astars = []
    for desempate in ("fh", "f"):
        for modo in ("pop", "push", "descubrir"):
            pisadas, longitud = resolver_astar_variante(
                abierto, inicio, meta, ORDEN_NESW, desempate, modo)
            astars.append(((pisadas, longitud), f"{desempate}/{modo}"))
    mejor = None
    for (mp, mv), (dp, dv), (bp, bv), (ap, av) in itertools.product(
            manos, dfss, bfss, astars):
        numeros = {"mano": mp, "dfs": dp, "bfs": bp, "astar": ap}
        error = _error_total(numeros)
        if mejor is None or error < mejor[0]:
            mejor = (error, numeros, {"mano": mv, "dfs": dv, "bfs": bv,
                                      "astar": av})
    return mejor


def generar_caso(generador, rng, semilla, filas, columnas, bucles):
    """Genera el laberinto de un caso del barrido.

    Parametros:
        generador: nombre del generador.
        rng: "random" o "numpy" (solo los 3 estandar aceptan numpy).
        semilla, filas, columnas, bucles: parametros del laberinto.

    Devuelve:
        Matriz numpy.uint8 (filas, columnas) con las mascaras.
    """
    if generador in GENERADORES_EXTRA:
        return GENERADORES_EXTRA[generador](semilla, filas, columnas, bucles)
    return generar_laberinto(semilla, filas=filas, columnas=columnas,
                             bucles=bucles, metodo_rng=rng,
                             metodo=generador)


def error_canonico():
    """Error total de la combinacion canonica del proyecto.

    hunt-and-kill + 40 bucles, mano derecha dir Este, DFS push orden
    S,N,O,E, BFS pop, A* (f,h) por pop. Es la combinacion que fijan el
    README y los tests, no necesariamente la mejor del barrido.

    Devuelve:
        Tupla (error, numeros).
    """
    m = generar_laberinto(12229)
    res = {
        "mano": _resolver_mano_core(m),
        "dfs": resolver_dfs(m, orden=ORDEN_DFS, contar="push"),
        "bfs": resolver_bfs(m),
        "astar": _resolver_astar_core(m),
    }
    numeros = {k: (v["pisadas"], v["longitud"]) for k, v in res.items()}
    return _error_total(numeros), numeros


def main(argv=None):
    """Punto de entrada del barrido (ver docstring del modulo)."""
    parser = argparse.ArgumentParser(
        description="Barrido de reproduccion de los numeros del reel.")
    parser.add_argument("--salida", default="out/barrido_reproduccion",
                        help="base para el CSV y el JSON resumen")
    parser.add_argument("--semilla", type=int, default=12229,
                        help="semilla del laberinto (defecto: 12229)")
    args = parser.parse_args(argv)
    semilla = args.semilla
    casos = []
    # Barrido principal: 3 generadores x 2 RNG x 10 bucles x 3
    # configuraciones (21x25, 21x25 con inicio/meta cambiados, 25x21).
    configs = [((21, 25), (0, 0), (20, 24)),
               ((21, 25), (20, 24), (0, 0)),
               ((25, 21), (0, 0), (24, 20))]
    for generador in ("backtracker", "prim", "hunt"):
        for rng in ("random", "numpy"):
            for bucles in BUCLES_PRINCIPAL:
                for (filas, columnas), inicio, meta in configs:
                    casos.append((generador, rng, bucles, filas, columnas,
                                  inicio, meta))
    # Ampliacion: 9 generadores/variantes x 3 bucles, solo random y
    # configuracion canonica.
    for generador in GENERADORES_EXTRA:
        for bucles in BUCLES_AMPLIACION:
            casos.append((generador, "random", bucles, 21, 25,
                          (0, 0), (20, 24)))
    print(f"{len(casos)} casos, semilla {semilla}", flush=True)
    filas_csv = []
    for i, (generador, rng, bucles, filas, columnas, inicio, meta) in \
            enumerate(casos, 1):
        m = generar_caso(generador, rng, semilla, filas, columnas, bucles)
        error, numeros, variantes = evaluar_laberinto(m, inicio, meta)
        filas_csv.append({
            "generador": generador, "rng": rng, "bucles": bucles,
            "filas": filas, "columnas": columnas,
            "inicio": f"{inicio[0]},{inicio[1]}",
            "meta": f"{meta[0]},{meta[1]}",
            "error_total": error,
            "mano_p": numeros["mano"][0], "mano_l": numeros["mano"][1],
            "mano_variante": variantes["mano"],
            "dfs_p": numeros["dfs"][0], "dfs_l": numeros["dfs"][1],
            "dfs_variante": variantes["dfs"],
            "bfs_p": numeros["bfs"][0], "bfs_l": numeros["bfs"][1],
            "bfs_variante": variantes["bfs"],
            "astar_p": numeros["astar"][0], "astar_l": numeros["astar"][1],
            "astar_variante": variantes["astar"],
        })
        if i % 20 == 0 or i == len(casos):
            print(f"  {i}/{len(casos)} casos, mejor error hasta ahora: "
                  f"{min(r['error_total'] for r in filas_csv)}", flush=True)
    filas_csv.sort(key=lambda r: r["error_total"])
    campos = list(filas_csv[0].keys())
    with open(args.salida + ".csv", "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(filas_csv)
    canon_error, canon_numeros = error_canonico()
    resumen = {
        "semilla": semilla,
        "reel": {k: list(v) for k, v in REEL.items()},
        "error_total": "suma de |propio-reel| de los 8 numeros",
        "n_casos": len(filas_csv),
        "mejor_error": filas_csv[0]["error_total"],
        "top10": filas_csv[:10],
        "canonico": {"error_total": canon_error,
                     "numeros": {k: list(v)
                                 for k, v in canon_numeros.items()}},
    }
    with open(args.salida + "_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print(f"mejor error: {filas_csv[0]['error_total']} "
          f"({filas_csv[0]['generador']}/{filas_csv[0]['rng']}/"
          f"bucles {filas_csv[0]['bucles']})")
    print(f"error canonico: {canon_error}")
    print(f"tabla en {args.salida}.csv, resumen en {args.salida}_resumen.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
