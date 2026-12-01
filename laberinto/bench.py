# -*- coding: utf-8 -*-
"""Interfaz de linea de comandos (benchmark para la serie de lenguajes).

El problema es autocontenido: dada una semilla (o un laberinto en
ASCII por stdin), genera o lee el laberinto, lo resuelve con los
cuatro algoritmos y emite JSON con las metricas y el tiempo de cada
uno. El tiempo de ejecucion se mide aparte del conteo de casillas:
son dos metricas distintas (ver README).

Uso:
    python -m laberinto.bench --seed 12229 [--filas 21] [--columnas 25]
                               [--bucles 40] [--ascii] [--json out.json]
    python -m laberinto.bench --from-ascii < laberinto.txt
    python -m laberinto.bench --stats 20000 [--procesos 8]
                               [--guardar out/estadistica_20000]
"""

import argparse
import hashlib
import json
import sys
import time

from laberinto.core import (BUCLES, COLUMNAS, FILAS, SEMILLA, a_ascii,
                            comparar, desde_ascii, generar_laberinto)
# "corrida" (laberinto.stats) se importa de forma perezosa dentro de
# main(): la estadistica exige numba, pero "bench --seed" solo usa el
# nucleo y no debe pedirlo.


def _resultado_json(abierto, inicio=(0, 0), meta=None):
    """Resuelve el laberinto y arma el JSON de salida con tiempos.

    Parametros:
        abierto: mascara de direcciones abiertas.
        inicio, meta: celdas de entrada y salida.

    Devuelve:
        Diccionario con el hash SHA-256 del ASCII, las metricas de los
        cuatro algoritmos y el tiempo en ms de cada uno (medido aparte
        del conteo de casillas).
    """
    filas, columnas = abierto.shape
    if meta is None:
        meta = (filas - 1, columnas - 1)
    texto = a_ascii(abierto, inicio, meta)
    salida = {
        "filas": int(filas),
        "columnas": int(columnas),
        "inicio": list(inicio),
        "meta": list(meta),
        "ascii_sha256": hashlib.sha256(texto.encode("utf-8")).hexdigest(),
        "algoritmos": {},
    }
    from laberinto.core import (resolver_astar, resolver_bfs, resolver_dfs,
                                resolver_mano)
    from laberinto.core import ORDEN_DFS
    resolvedores = (
        ("mano", lambda: resolver_mano(abierto, inicio, meta)),
        ("dfs", lambda: resolver_dfs(abierto, inicio, meta,
                                     orden=ORDEN_DFS, contar="push")),
        ("bfs", lambda: resolver_bfs(abierto, inicio, meta)),
        ("astar", lambda: resolver_astar(abierto, inicio, meta)),
    )
    for nombre, fn in resolvedores:
        t0 = time.perf_counter()
        res = fn()
        ms = (time.perf_counter() - t0) * 1000.0
        salida["algoritmos"][nombre] = {
            "pisadas": res["pisadas"],
            "longitud": res["longitud"],
            "tiempo_ms": round(ms, 3),
        }
    return salida


def main(argv=None):
    """Punto de entrada del CLI (ver docstring del modulo)."""
    parser = argparse.ArgumentParser(
        description="Laberinto de busqueda: benchmark de 4 algoritmos.")
    parser.add_argument("--seed", type=int, default=SEMILLA,
                        help="semilla del laberinto (defecto: 12229)")
    parser.add_argument("--filas", type=int, default=FILAS)
    parser.add_argument("--columnas", type=int, default=COLUMNAS)
    parser.add_argument("--bucles", type=int, default=BUCLES)
    parser.add_argument("--ascii", action="store_true",
                        help="imprimir tambien el laberinto en ASCII")
    parser.add_argument("--from-ascii", action="store_true",
                        help="leer el laberinto en ASCII desde stdin")
    parser.add_argument("--json", dest="json_ruta", default=None,
                        help="guardar el JSON de salida en esta ruta")
    parser.add_argument("--stats", type=int, default=0,
                        help="correr la estadistica en N laberintos")
    parser.add_argument("--procesos", type=int, default=None)
    parser.add_argument("--guardar", default=None,
                        help="base para guardar resumen JSON y CSV de --stats")
    args = parser.parse_args(argv)
    if args.stats:
        from laberinto.stats import corrida  # Perezosa: solo --stats usa numba.
        resumen, _ = corrida(args.stats, guardar=args.guardar,
                             procesos=args.procesos)
        print(json.dumps(resumen, indent=2, ensure_ascii=False))
        return 0
    if args.from_ascii:
        abierto = desde_ascii(sys.stdin.read())
    else:
        abierto = generar_laberinto(args.seed, filas=args.filas,
                                    columnas=args.columnas,
                                    bucles=args.bucles)
    salida = _resultado_json(abierto)
    salida["semilla"] = args.seed if not args.from_ascii else None
    salida["bucles"] = args.bucles if not args.from_ascii else None
    if args.ascii:
        salida["ascii"] = a_ascii(abierto)
    texto = json.dumps(salida, indent=2, ensure_ascii=False)
    if args.json_ruta:
        with open(args.json_ruta, "w", encoding="utf-8") as f:
            f.write(texto)
    print(texto)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
