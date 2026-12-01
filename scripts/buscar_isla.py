# -*- coding: utf-8 -*-
"""Busca semillas donde la mano no llega nunca (isla interior).

Recorre semillas en lotes con procesos y reporta las primeras donde
la mano entra en ciclo (pisadas -1 en Numba) mientras BFS si llega.
Uso: python scripts/buscar_isla.py [inicio] [fin] [cuantas]
"""
import sys
sys.path.insert(0, '.')
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from laberinto.stats import _lote

inicio = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
fin = int(sys.argv[2]) if len(sys.argv) > 2 else 220000
cuantas = int(sys.argv[3]) if len(sys.argv) > 3 else 3
halladas = []
paso = 8000
for base in range(inicio, fin, paso):
    lotes = np.array_split(np.arange(base, min(base + paso, fin)), 8)
    with ProcessPoolExecutor(max_workers=8) as pool:
        partes = list(pool.map(_lote, [list(l) for l in lotes]))
    res = np.concatenate(partes, axis=0)
    for i, fila in enumerate(res):
        if fila[0] < 0:  # La mano no llego.
            halladas.append(base + i)
            print(f"ISLA semilla={base + i} mano=-1 dfs={fila[2]}/{fila[3]} "
                  f"bfs={fila[4]}/{fila[5]} astar={fila[6]}/{fila[7]}",
                  flush=True)
            if len(halladas) >= cuantas:
                print("halladas:", halladas)
                sys.exit(0)
    print(f"revisadas hasta {min(base + paso, fin)}: {len(halladas)} islas",
          flush=True)
print("halladas:", halladas)
