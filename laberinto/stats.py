# -*- coding: utf-8 -*-
"""Estadistica en muchos laberintos (Numba + procesos).

Genera N laberintos con el generador canonico (Python, ``random``) y
resuelve cada uno con los cuatro algoritmos compilados con Numba
(``_resolver_todo_nb``), que replican exactamente los conteos de
``laberinto.core``. La generacion se reparte entre procesos porque es
la parte lenta en Python puro; los resolvedores Numba son casi
instantaneos.

Una victoria en pisadas es ser el unico con el minimo numero de
casillas pisadas; los empates se cuentan aparte (``empates``). La mano
que no llega (isla interior) pierde siempre.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from laberinto.core import (BUCLES, COLUMNAS, FILAS, ORDEN_DFS,
                            generar_laberinto)

# Direcciones en orden NESW: (df, dc, bit). El orden DFS canonico es
# (Sur, Norte, Oeste, Este) = indices (2, 0, 3, 1) de estas tablas.
_DF = np.array((-1, 0, 1, 0), dtype=np.int64)
_DC = np.array((0, 1, 0, -1), dtype=np.int64)
_BIT = np.array((1, 2, 4, 8), dtype=np.int64)
_ORDEN_DFS = np.array(ORDEN_DFS, dtype=np.int64)
_INF = 10 ** 9


@njit(cache=True)
def _resolver_todo_nb(abierto, filas, columnas, meta=-1):
    """Resuelve un laberinto con los cuatro algoritmos (Numba).

    Replica exactamente los conteos de ``laberinto.core``: mano derecha
    (pisadas con repetidas, -1 si entra en ciclo), DFS con orden
    ORDEN_DFS contando celdas al descubrirlas, BFS contando celdas al
    extraerlas y A* (f, h, insercion) contando nodos extraidos, con
    closed set: las entradas obsoletas del heap no se cuentan. El heap
    de A* tiene tamano fijo 16n; si se llenara (no ocurre con la
    heuristica de Manhattan, que es consistente) se levanta
    ValueError en vez de escribir fuera del arreglo.

    Parametros:
        abierto: matriz plana (filas*columnas,) de mascaras uint8.
        filas, columnas: tamano de la rejilla.
        meta: indice lineal de la celda de salida (-1 = esquina
            opuesta, el defecto; se usa en los tests de la isla).

    Devuelve:
        Vector int64 de 8: [mano_p, mano_l, dfs_p, dfs_l, bfs_p,
        bfs_l, astar_p, astar_l] (pisadas y longitud de camino).
    """
    n = filas * columnas
    if meta < 0:
        meta = n - 1
    meta_f = meta // columnas
    meta_c = meta % columnas
    res = np.empty(8, dtype=np.int64)

    # --- Mano derecha (direccion inicial Este = 1). ---
    derecha = np.empty(4, dtype=np.int64)
    izquierda = np.empty(4, dtype=np.int64)
    atras = np.empty(4, dtype=np.int64)
    for d in range(4):
        derecha[d] = (d + 1) % 4
        izquierda[d] = (d + 3) % 4
        atras[d] = (d + 2) % 4
    recorrido = np.empty(4 * n + 1, dtype=np.int64)
    visto_estado = np.zeros(4 * n, dtype=np.bool_)
    celda = 0
    direccion = 1
    pasos = 1
    recorrido[0] = 0
    visto_estado[1] = True  # Estado inicial (celda 0, direccion Este).
    llego = False
    while celda != meta:
        movio = False
        for k in range(4):
            if k == 0:
                cand = derecha[direccion]
            elif k == 1:
                cand = direccion
            elif k == 2:
                cand = izquierda[direccion]
            else:
                cand = atras[direccion]
            f = celda // columnas
            c = celda % columnas
            nf = f + _DF[cand]
            nc = c + _DC[cand]
            if 0 <= nf < filas and 0 <= nc < columnas:
                if abierto[celda] & _BIT[cand]:
                    ncelda = nf * columnas + nc
                    if visto_estado[ncelda * 4 + cand]:
                        pasos = -1  # Ciclo: da vueltas sin llegar.
                        movio = False
                        break
                    visto_estado[ncelda * 4 + cand] = True
                    direccion = cand
                    celda = ncelda
                    recorrido[pasos] = celda
                    pasos += 1
                    movio = True
                    break
        if pasos == -1:
            break
        if not movio:
            break
    if pasos != -1 and celda == meta:
        llego = True
    if llego:
        # Quitar bucles del recorrido para el camino final.
        posicion = np.empty(n, dtype=np.int64)
        for i in range(n):
            posicion[i] = -1
        camino = np.empty(pasos, dtype=np.int64)
        largo = 0
        for i in range(pasos):
            celda_r = recorrido[i]
            if posicion[celda_r] >= 0:
                # La celda ya esta al final del camino recortado.
                cortado = posicion[celda_r] + 1
                for j in range(cortado, largo):
                    posicion[camino[j]] = -1
                largo = cortado
                continue
            camino[largo] = celda_r
            posicion[celda_r] = largo
            largo += 1
        res[0] = pasos
        res[1] = largo - 1
    else:
        res[0] = -1
        res[1] = -1

    # --- DFS (orden ORDEN_DFS, cuenta al descubrir). ---
    padre = np.empty(n, dtype=np.int64)
    descubierto = np.zeros(n, dtype=np.bool_)
    pila = np.empty(n, dtype=np.int64)
    for i in range(n):
        padre[i] = -1
    pila[0] = 0
    tope = 1
    descubierto[0] = True
    pisadas_dfs = 1
    while tope > 0:
        celda = pila[tope - 1]
        tope -= 1
        if celda == meta:
            break
        f = celda // columnas
        c = celda % columnas
        for k in range(3, -1, -1):  # Al reves: el primero sale primero.
            d = _ORDEN_DFS[k]
            nf = f + _DF[d]
            nc = c + _DC[d]
            if 0 <= nf < filas and 0 <= nc < columnas:
                if abierto[celda] & _BIT[d]:
                    vecina = nf * columnas + nc
                    if not descubierto[vecina]:
                        descubierto[vecina] = True
                        padre[vecina] = celda
                        pila[tope] = vecina
                        tope += 1
                        pisadas_dfs += 1
    largo_dfs = 0
    celda = meta
    while celda != 0:
        celda = padre[celda]
        largo_dfs += 1
    res[2] = pisadas_dfs
    res[3] = largo_dfs

    # --- BFS (orden NESW, cuenta al extraer). ---
    for i in range(n):
        padre[i] = -1
        descubierto[i] = False
    cola = np.empty(n, dtype=np.int64)
    cola[0] = 0
    cabeza = 0
    cola_fin = 1
    descubierto[0] = True
    pisadas_bfs = 0
    while cabeza < cola_fin:
        celda = cola[cabeza]
        cabeza += 1
        pisadas_bfs += 1
        if celda == meta:
            break
        f = celda // columnas
        c = celda % columnas
        for d in range(4):
            nf = f + _DF[d]
            nc = c + _DC[d]
            if 0 <= nf < filas and 0 <= nc < columnas:
                if abierto[celda] & _BIT[d]:
                    vecina = nf * columnas + nc
                    if not descubierto[vecina]:
                        descubierto[vecina] = True
                        padre[vecina] = celda
                        cola[cola_fin] = vecina
                        cola_fin += 1
    largo_bfs = 0
    celda = meta
    while celda != 0:
        celda = padre[celda]
        largo_bfs += 1
    res[4] = pisadas_bfs
    res[5] = largo_bfs

    # --- A* (f, h, insercion; cuenta nodos extraidos). ---
    g = np.empty(n, dtype=np.int64)
    for i in range(n):
        g[i] = _INF
        padre[i] = -1
    cerrado = np.zeros(n, dtype=np.bool_)
    g[0] = 0
    tam_heap = 16 * n
    heap_f = np.empty(tam_heap, dtype=np.int64)
    heap_h = np.empty(tam_heap, dtype=np.int64)
    heap_n = np.empty(tam_heap, dtype=np.int64)
    heap_celda = np.empty(tam_heap, dtype=np.int64)
    h0 = meta_f + meta_c
    heap_f[0] = h0
    heap_h[0] = h0
    heap_n[0] = 0
    heap_celda[0] = 0
    tam = 1
    contador = 1
    pisadas_a = 0
    while tam > 0:
        celda = heap_celda[0]
        tam -= 1
        if tam > 0:
            heap_f[0] = heap_f[tam]
            heap_h[0] = heap_h[tam]
            heap_n[0] = heap_n[tam]
            heap_celda[0] = heap_celda[tam]
            i = 0
            while True:
                izq = 2 * i + 1
                der = 2 * i + 2
                menor = i
                for hijo in (izq, der):
                    if hijo < tam:
                        if (heap_f[hijo] < heap_f[menor]
                                or (heap_f[hijo] == heap_f[menor]
                                    and heap_h[hijo] < heap_h[menor])
                                or (heap_f[hijo] == heap_f[menor]
                                    and heap_h[hijo] == heap_h[menor]
                                    and heap_n[hijo] < heap_n[menor])):
                            menor = hijo
                if menor == i:
                    break
                tf = heap_f[i]
                th = heap_h[i]
                tn = heap_n[i]
                tc = heap_celda[i]
                heap_f[i] = heap_f[menor]
                heap_h[i] = heap_h[menor]
                heap_n[i] = heap_n[menor]
                heap_celda[i] = heap_celda[menor]
                heap_f[menor] = tf
                heap_h[menor] = th
                heap_n[menor] = tn
                heap_celda[menor] = tc
                i = menor
        if cerrado[celda]:
            # Entrada obsoleta: el nodo ya se expandio con mejor g.
            continue
        cerrado[celda] = True
        pisadas_a += 1
        if celda == meta:
            break
        f = celda // columnas
        c = celda % columnas
        for d in range(4):
            nf = f + _DF[d]
            nc = c + _DC[d]
            if 0 <= nf < filas and 0 <= nc < columnas:
                if abierto[celda] & _BIT[d]:
                    vecina = nf * columnas + nc
                    nuevo_g = g[celda] + 1
                    if nuevo_g < g[vecina]:
                        if tam >= tam_heap:
                            # Guarda de desbordamiento del heap.
                            raise ValueError("desbordamiento del heap de A*")
                        g[vecina] = nuevo_g
                        padre[vecina] = celda
                        hv = abs(nf - meta_f) + abs(nc - meta_c)
                        heap_f[tam] = nuevo_g + hv
                        heap_h[tam] = hv
                        heap_n[tam] = contador
                        heap_celda[tam] = vecina
                        contador += 1
                        j = tam
                        tam += 1
                        while j > 0:
                            p = (j - 1) // 2
                            if (heap_f[j] < heap_f[p]
                                    or (heap_f[j] == heap_f[p]
                                        and heap_h[j] < heap_h[p])
                                    or (heap_f[j] == heap_f[p]
                                        and heap_h[j] == heap_h[p]
                                        and heap_n[j] < heap_n[p])):
                                tf = heap_f[j]
                                th = heap_h[j]
                                tn = heap_n[j]
                                tc = heap_celda[j]
                                heap_f[j] = heap_f[p]
                                heap_h[j] = heap_h[p]
                                heap_n[j] = heap_n[p]
                                heap_celda[j] = heap_celda[p]
                                heap_f[p] = tf
                                heap_h[p] = th
                                heap_n[p] = tn
                                heap_celda[p] = tc
                                j = p
                            else:
                                break
    largo_a = 0
    celda = meta
    while celda != 0:
        celda = padre[celda]
        largo_a += 1
    res[6] = pisadas_a
    res[7] = largo_a
    return res


def _un_laberinto(semilla, filas=FILAS, columnas=COLUMNAS, bucles=BUCLES):
    """Genera un laberinto y lo resuelve con Numba (tarea de worker).

    Parametros:
        semilla, filas, columnas, bucles: como en generar_laberinto.

    Devuelve:
        Vector de 8 enteros con pisadas y longitud por algoritmo.
    """
    abierto = generar_laberinto(int(semilla), filas=filas,
                                columnas=columnas, bucles=bucles)
    return _resolver_todo_nb(np.ascontiguousarray(abierto).reshape(-1),
                             filas, columnas)


def _lote(semillas, filas=FILAS, columnas=COLUMNAS, bucles=BUCLES):
    """Resuelve un lote de semillas (se usa en serie o en un worker).

    Parametros:
        semillas: iterable de enteros.
        filas, columnas, bucles: como en generar_laberinto.

    Devuelve:
        Matriz (len(semillas), 8) con los resultados Numba.
    """
    return np.array([_un_laberinto(s, filas, columnas, bucles)
                     for s in semillas], dtype=np.int64)


def _media_sin_fallos(columna):
    """Media de una columna excluyendo los fallos (valores -1).

    La mano que no llega (isla interior) devuelve pisadas y camino -1:
    ese centinela no es un dato y no debe entrar en la media. Si todos
    los valores son fallos, la media no existe y devuelve None.

    Parametros:
        columna: vector 1-D de enteros con los valores por laberinto.

    Devuelve:
        Media redondeada a 2 decimales, o None si no hay valores
        validos.
    """
    validos = columna[columna >= 0]
    if len(validos) == 0:
        return None
    return round(float(validos.mean()), 2)


def resumir(resultados):
    """Resume una matriz de resultados en porcentajes y medias.

    Parametros:
        resultados: matriz (N, 8) con [mano_p, mano_l, dfs_p, dfs_l,
            bfs_p, bfs_l, astar_p, astar_l] por fila.

    Devuelve:
        Diccionario con victorias y empates en pisadas, medias de
        pisadas y de camino (excluyendo los fallos de la mano, -1),
        fracasos de la mano y camino mas corto medio (BFS).
    """
    n = len(resultados)
    nombres = ("mano", "dfs", "bfs", "astar")
    pisadas = np.stack([resultados[:, 0], resultados[:, 2],
                        resultados[:, 4], resultados[:, 6]], axis=1)
    pisadas = np.where(pisadas < 0, 10 ** 9, pisadas)  # La mano que no llega pierde.
    minimo = pisadas.min(axis=1)
    ganadores = pisadas == minimo[:, None]
    n_ganadores = ganadores.sum(axis=1)
    victorias = {nombre: int(ganadores[:, i].sum())
                 for i, nombre in enumerate(nombres)}
    victorias_unicas = {nombre: int(((ganadores[:, i]) & (n_ganadores == 1)).sum())
                        for i, nombre in enumerate(nombres)}
    return {
        "n": int(n),
        "victorias": victorias,
        "victorias_unicas": victorias_unicas,
        "porcentaje_victoria_unica": {
            nombre: round(100.0 * victorias_unicas[nombre] / n, 2)
            for nombre in nombres},
        "empates": int((n_ganadores > 1).sum()),
        "mano_falla": int((resultados[:, 0] < 0).sum()),
        "media_pisadas": {nombre: _media_sin_fallos(resultados[:, j])
                          for nombre, j in zip(nombres, (0, 2, 4, 6))},
        "media_camino": {nombre: _media_sin_fallos(resultados[:, j])
                         for nombre, j in zip(nombres, (1, 3, 5, 7))},
        "camino_mas_corto_medio": round(float(resultados[:, 5].mean()), 2),
    }


def corrida(n=20000, semilla_base=0, filas=FILAS, columnas=COLUMNAS,
            bucles=BUCLES, procesos=None, guardar=None):
    """Corre la estadistica en N laberintos y la resume.

    Parametros:
        n: numero de laberintos (semillas semilla_base .. +n-1).
        semilla_base: primera semilla del lote.
        filas, columnas, bucles: como en generar_laberinto.
        procesos: numero de procesos (por defecto, nucleos de la maquina).
        guardar: ruta base (sin extension) donde escribir el resumen
            JSON y el CSV con los N resultados; None no guarda nada.

    Devuelve:
        Tupla (resumen, resultados) con el diccionario de resumir() y
        la matriz (N, 8).
    """
    semillas = list(range(semilla_base, semilla_base + n))
    procesos = procesos or os.cpu_count() or 1
    if procesos <= 1 or n < 2 * procesos:
        resultados = _lote(semillas, filas, columnas, bucles)
    else:
        lotes = np.array_split(np.array(semillas), procesos)
        with ProcessPoolExecutor(max_workers=procesos) as pool:
            partes = list(pool.map(_lote, [list(l) for l in lotes],
                                   [filas] * procesos, [columnas] * procesos,
                                   [bucles] * procesos))
        resultados = np.concatenate(partes, axis=0)
    resumen = resumir(resultados)
    resumen.update({"semilla_base": semilla_base, "filas": filas,
                    "columnas": columnas, "bucles": bucles})
    if guardar:
        with open(guardar + ".json", "w", encoding="utf-8") as f:
            json.dump(resumen, f, indent=2, ensure_ascii=False)
        np.savetxt(guardar + ".csv", resultados, fmt="%d", delimiter=",",
                   header="mano_p,mano_l,dfs_p,dfs_l,bfs_p,bfs_l,astar_p,astar_l",
                   comments="")
    return resumen, resultados
