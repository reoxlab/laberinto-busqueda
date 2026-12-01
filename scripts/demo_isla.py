# -*- coding: utf-8 -*-
"""Demo de la isla interior: la mano no llega nunca.

Construccion: en el laberinto de la semilla 12229, la mano derecha
recorre un circuito cerrado (su tour) que no pasa por todas las
celdas. Se mueve la meta a la celda no visitada por la mano mas
cercana a la esquina opuesta: la mano da vueltas en su circuito para
siempre (se detecta por repeticion de estado celda+direccion), mientras
BFS, A* y DFS llegan sin problema. Es el limite topologico del
seguidor de pared: solo recorre la componente de paredes donde empieza.

La busqueda de la meta isla reutiliza resolver_mano: la caminata de
la mano no depende de la meta hasta topar con ella, asi que probar
las celdas en orden de distancia a la esquina opuesta y quedarse con
la primera donde resolver_mano devuelve pisadas None es quedarse con
la primera celda fuera del tour. El recorrido de ese intento fallido
es el tour, y su numero de celdas distintas es el tamano del tour.

Uso: python scripts/demo_isla.py  (escribe out/isla_*.png/json)
"""
import json
import sys
sys.path.insert(0, '.')

from laberinto.core import (generar_laberinto, resolver_astar,
                            resolver_bfs, resolver_dfs, resolver_mano)
from laberinto.viz import figura_2x2

SEMILLA = 12229


def buscar_meta_isla(abierto, esquina=None):
    """Busca la celda fuera del tour de la mano mas cercana a la esquina.

    Sondea las celdas en orden de distancia Manhattan a la esquina
    con resolver_mano: la primera con pisadas None esta fuera del
    tour de la mano (la mano entra en ciclo antes de llegar a ella).

    Parametros:
        abierto: mascara de direcciones abiertas.
        esquina: celda de referencia (por defecto, la esquina opuesta).

    Devuelve:
        Tupla (meta_isla, celdas_del_tour): la meta isla y el numero
        de celdas distintas del tour de la mano.
    """
    filas, columnas = abierto.shape
    if esquina is None:
        esquina = (filas - 1, columnas - 1)
    candidatas = sorted(
        (abs(f - esquina[0]) + abs(c - esquina[1]), f, c)
        for f in range(filas) for c in range(columnas))
    for _distancia, f, c in candidatas:
        intento = resolver_mano(abierto, meta=(f, c))
        if intento["pisadas"] is None:
            tour = len(set(intento["recorrido"]))
            return (f, c), tour
    raise RuntimeError("todas las celdas estan en el tour de la mano")


def main():
    """Genera la demo de la isla y escribe sus salidas en out/."""
    m = generar_laberinto(SEMILLA)
    filas, columnas = m.shape
    meta_isla, celdas_tour = buscar_meta_isla(m)
    print(f"meta original (20,24) en el tour de la mano: "
          f"{resolver_mano(m)['pisadas'] is not None}")
    print(f"celdas visitadas por la mano: {celdas_tour} "
          f"de {filas * columnas}")
    print(f"meta isla: {meta_isla} (distancia Manhattan a (20,24): "
          f"{abs(meta_isla[0] - (filas - 1)) + abs(meta_isla[1] - (columnas - 1))})")

    res = {
        "mano": resolver_mano(m, meta=meta_isla),
        "dfs": resolver_dfs(m, meta=meta_isla),
        "bfs": resolver_bfs(m, meta=meta_isla),
        "astar": resolver_astar(m, meta=meta_isla),
    }
    for k, v in res.items():
        print(k, "pisadas:", v["pisadas"], "camino:", v["longitud"])
    assert res["mano"]["pisadas"] is None, "la mano deberia no llegar"
    assert res["bfs"]["pisadas"] is not None, "BFS deberia llegar"

    # Figura 2x2 con la meta en la isla (la mano muestra su circuito).
    figura_2x2(m, res, "out/isla_2x2.png",
               titulo="Isla interior: la mano da vueltas sin llegar nunca",
               meta=meta_isla)
    with open("out/isla.json", "w", encoding="utf-8") as f:
        json.dump({"semilla": SEMILLA, "meta_isla": list(meta_isla),
                   "celdas_visitadas_mano": celdas_tour,
                   "resultados": {k: {"pisadas": v["pisadas"],
                                      "longitud": v["longitud"]}
                                  for k, v in res.items()}},
                  f, indent=2, ensure_ascii=False)
    print("figuras y JSON en out/")
    return res


if __name__ == "__main__":
    main()
