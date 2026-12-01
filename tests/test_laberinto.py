# -*- coding: utf-8 -*-
"""Tests del proyecto laberinto-busqueda (pytest)."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from laberinto.core import (_quitar_bucles, a_ascii, comparar, desde_ascii,
                            generar_laberinto, resolver_astar, resolver_bfs,
                            resolver_dfs, resolver_mano, ORDEN_DFS)
from laberinto.stats import _resolver_todo_nb, resumir

RAIZ = Path(__file__).resolve().parent.parent

# Numeros canonicos propios en la semilla 12229 (ver README: no son
# los del reel, que no se pudieron reproducir exactamente).
CANON_12229 = {
    "mano": (325, 110),
    "dfs": (371, 158),
    "bfs": (510, 70),
    "astar": (454, 70),
}
# Isla interior (ver scripts/demo_isla.py): en el laberinto de la
# semilla 12229, la meta (18, 21) no esta en el recorrido infinito de la
# mano, asi que la mano da vueltas sin llegar nunca; los demas si llegan.
ISLA_SEMILLA = 12229
ISLA_META = (18, 21)


def _camino_valido(abierto, camino):
    """Comprueba que un camino une la entrada con la salida por pasajes.

    Parametros:
        abierto: mascara de direcciones abiertas.
        camino: lista de celdas del inicio a la meta.

    Devuelve:
        True si el camino es valido, False si no.
    """
    if not camino or camino[0] != (0, 0):
        return False
    filas, columnas = abierto.shape
    if camino[-1] != (filas - 1, columnas - 1):
        return False
    for (f0, c0), (f1, c1) in zip(camino, camino[1:]):
        if abs(f0 - f1) + abs(c0 - c1) != 1:
            return False
        bit = {( -1, 0): 1, (0, 1): 2, (1, 0): 4, (0, -1): 8}[(f1 - f0, c1 - c0)]
        if not abierto[f0, c0] & bit:
            return False
    return True


def _n_aristas(abierto):
    """Numero de pasajes (paredes abiertas) del laberinto.

    Cada pared abierta se cuenta en las dos celdas que une.

    Parametros:
        abierto: mascara de direcciones abiertas.

    Devuelve:
        Entero con el numero de aristas del grafo del laberinto.
    """
    return int(sum(bin(int(v)).count("1") for v in abierto.flat) // 2)


def test_determinismo_por_semilla():
    """La misma semilla da el mismo laberinto; otra, uno distinto."""
    a = generar_laberinto(12229)
    b = generar_laberinto(12229)
    c = generar_laberinto(7)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a_ascii(a) == a_ascii(b)


def test_ascii_ida_y_vuelta():
    """El ASCII reconstruye exactamente la misma mascara."""
    for semilla in (12229, 1, 42):
        m = generar_laberinto(semilla)
        assert np.array_equal(desde_ascii(a_ascii(m)), m)


def test_paredes_simetricas():
    """Cada pared abierta lo esta en ambos lados."""
    m = generar_laberinto(12229)
    filas, columnas = m.shape
    for f in range(filas):
        for c in range(columnas):
            if c + 1 < columnas:
                assert bool(m[f, c] & 2) == bool(m[f, c + 1] & 8)
            if f + 1 < filas:
                assert bool(m[f, c] & 4) == bool(m[f + 1, c] & 1)


def test_los_cuatro_resuelven_12229():
    """Los cuatro algoritmos llegan a la meta en la semilla 12229."""
    m = generar_laberinto(12229)
    res = comparar(m)
    for nombre, r in res.items():
        assert r["pisadas"] is not None, nombre
        assert r["longitud"] is not None, nombre
        assert _camino_valido(m, r["camino"]), nombre


def test_numeros_canonicos_12229():
    """Los numeros propios en 12229 son los documentados en el README."""
    m = generar_laberinto(12229)
    res = comparar(m)
    for nombre, (pisadas, longitud) in CANON_12229.items():
        assert res[nombre]["pisadas"] == pisadas, nombre
        assert res[nombre]["longitud"] == longitud, nombre


def test_bfs_y_astar_dan_el_camino_mas_corto():
    """BFS y A* dan la misma longitud minima en varios laberintos."""
    for semilla in range(20):
        m = generar_laberinto(semilla)
        b = resolver_bfs(m)
        a = resolver_astar(m)
        assert a["longitud"] == b["longitud"]
        assert _camino_valido(m, a["camino"])
        assert _camino_valido(m, b["camino"])
        # Ningun camino puede ser mas corto que el de BFS.
        assert resolver_dfs(m)["longitud"] >= b["longitud"]
        assert resolver_mano(m)["longitud"] >= b["longitud"]


def test_mano_cuenta_repetidas():
    """La mano pisa mas celdas (con repetidas) que su camino final."""
    m = generar_laberinto(12229)
    r = resolver_mano(m)
    assert r["pisadas"] >= r["longitud"] + 1
    assert len(r["recorrido"]) == r["pisadas"]
    assert _camino_valido(m, r["camino"])


def test_numba_igual_que_python():
    """Los resolvedores Numba dan exactamente lo mismo que Python."""
    for semilla in (0, 1, 2, 3, 12229):
        m = generar_laberinto(semilla)
        res = comparar(m)
        esperado = np.array([
            res["mano"]["pisadas"], res["mano"]["longitud"],
            res["dfs"]["pisadas"], res["dfs"]["longitud"],
            res["bfs"]["pisadas"], res["bfs"]["longitud"],
            res["astar"]["pisadas"], res["astar"]["longitud"],
        ], dtype=np.int64)
        got = _resolver_todo_nb(np.ascontiguousarray(m).reshape(-1), 21, 25)
        assert np.array_equal(esperado, got), semilla


def test_isla_interior_mano_no_llega():
    """Con la salida en una isla interior la mano no llega nunca."""
    m = generar_laberinto(ISLA_SEMILLA)
    mano = resolver_mano(m, meta=ISLA_META)
    assert mano["pisadas"] is None
    assert mano["camino"] is None
    # Los demas si llegan: la isla es un limite de la mano, no del laberinto.
    assert resolver_bfs(m, meta=ISLA_META)["pisadas"] is not None
    assert resolver_astar(m, meta=ISLA_META)["pisadas"] is not None
    assert resolver_dfs(m, meta=ISLA_META)["pisadas"] is not None


def test_isla_numba_vs_python():
    """El camino de fallo de la mano coincide en Numba y Python.

    La meta es interior (18, 21): con meta en la esquina opuesta la
    mano llega siempre (la esquina toca el muro exterior, que es el
    que sigue la mano), asi que no hay semilla de isla con meta en
    la esquina que probar: 0 en 100.000 semillas de 21x25 y 0 en
    20.000 mascaras aleatorias de 5x5. El resolvedor Numba acepta
    la meta como parametro solo para este caso.
    """
    m = generar_laberinto(ISLA_SEMILLA)
    res = {
        "mano": resolver_mano(m, meta=ISLA_META),
        # El resolvedor Numba usa siempre el orden DFS canonico.
        "dfs": resolver_dfs(m, meta=ISLA_META, orden=ORDEN_DFS),
        "bfs": resolver_bfs(m, meta=ISLA_META),
        "astar": resolver_astar(m, meta=ISLA_META),
    }
    assert res["mano"]["pisadas"] is None
    esperado = np.array([
        -1, -1,
        res["dfs"]["pisadas"], res["dfs"]["longitud"],
        res["bfs"]["pisadas"], res["bfs"]["longitud"],
        res["astar"]["pisadas"], res["astar"]["longitud"],
    ], dtype=np.int64)
    got = _resolver_todo_nb(np.ascontiguousarray(m).reshape(-1), 21, 25,
                            meta=ISLA_META[0] * 25 + ISLA_META[1])
    assert np.array_equal(esperado, got)


def test_comparar_walk_no_envenena_bfs():
    """comparar(contar='walk') no contamina a BFS con el modo walk."""
    m = generar_laberinto(12229)
    res = comparar(m, contar="walk")
    # BFS no entiende "walk": vuelve a su defecto (pop) y da 510.
    assert res["bfs"]["pisadas"] == CANON_12229["bfs"][0]
    assert res["bfs"]["longitud"] == CANON_12229["bfs"][1]
    # DFS si entiende "walk": 539 pisadas en 12229 (inicial incluida).
    assert res["dfs"]["pisadas"] == 539
    # La mano y A* no dependen de "contar".
    assert res["mano"]["pisadas"] == CANON_12229["mano"][0]
    assert res["astar"]["pisadas"] == CANON_12229["astar"][0]


def test_dfs_caminata_cuenta_inicial():
    """La caminata DFS cuenta la celda inicial como 1 pisada."""
    from laberinto.core import ORDEN_DFS
    m = generar_laberinto(12229)
    r = resolver_dfs(m, orden=ORDEN_DFS, contar="walk")
    assert r["pisadas"] == 539
    assert len(r["orden"]) == r["pisadas"]
    assert r["orden"][0] == (0, 0)
    assert _camino_valido(m, r["camino"])


def test_quitar_bucles():
    """_quitar_bucles deja un camino simple sin repetidas."""
    assert _quitar_bucles([(0, 0), (0, 1), (0, 2)]) == [
        (0, 0), (0, 1), (0, 2)]
    # Bucle simple: (0, 1) se repite y se corta lo de en medio.
    assert _quitar_bucles([(0, 0), (0, 1), (1, 1), (0, 1), (0, 2)]) == [
        (0, 0), (0, 1), (0, 2)]
    # Dos bucles seguidos y una celda repetida al final.
    assert _quitar_bucles([(0, 0), (1, 0), (1, 0), (1, 1), (1, 0),
                           (2, 0)]) == [(0, 0), (1, 0), (2, 0)]
    assert _quitar_bucles([]) == []


def test_resumir_excluye_fallos_mano():
    """resumir() no promedia el centinela -1 de la mano que no llega."""
    resultados = np.array([
        [-1, -1, 300, 150, 400, 70, 350, 70],
        [200, 100, 300, 150, 400, 70, 350, 70],
        [300, 120, 250, 140, 400, 70, 300, 70],
    ], dtype=np.int64)
    r = resumir(resultados)
    assert r["n"] == 3
    assert r["mano_falla"] == 1
    # Medias de la mano solo con las 2 filas validas.
    assert r["media_pisadas"]["mano"] == 250.0
    assert r["media_camino"]["mano"] == 110.0
    # Las demas medias no cambian (no hay fallos).
    assert r["media_pisadas"]["dfs"] == round((300 + 300 + 250) / 3, 2)
    assert r["camino_mas_corto_medio"] == 70.0
    # Victorias: fila 1 DFS, fila 2 mano, fila 3 DFS.
    assert r["victorias_unicas"] == {"mano": 1, "dfs": 2, "bfs": 0,
                                     "astar": 0}
    assert r["empates"] == 0


def test_resumir_todo_fallos_mano_da_none():
    """Si la mano falla siempre, sus medias son None (no hay datos)."""
    resultados = np.array([
        [-1, -1, 300, 150, 400, 70, 350, 70],
        [-1, -1, 280, 140, 390, 68, 340, 68],
    ], dtype=np.int64)
    r = resumir(resultados)
    assert r["mano_falla"] == 2
    assert r["media_pisadas"]["mano"] is None
    assert r["media_camino"]["mano"] is None
    assert r["media_pisadas"]["dfs"] == 290.0


def test_generador_numero_de_bucles():
    """El generador abre exactamente 'bucles' ciclos extra."""
    n = 21 * 25
    for semilla in (0, 1, 12229):
        # Sin bucles el laberinto es perfecto: n-1 aristas.
        assert _n_aristas(generar_laberinto(semilla, bucles=0)) == n - 1
        # Con 40 bucles: n-1+40 aristas (un ciclo nuevo por apertura).
        assert _n_aristas(generar_laberinto(semilla, bucles=40)) == n - 1 + 40


def test_prim_generador():
    """Prim genera laberintos validos y deterministas."""
    a = generar_laberinto(12229, metodo="prim")
    b = generar_laberinto(12229, metodo="prim")
    assert np.array_equal(a, b)
    assert not np.array_equal(a, generar_laberinto(12229, metodo="hunt"))
    assert _n_aristas(a) == 21 * 25 - 1 + 40
    # Conectado: BFS llega a la meta.
    assert resolver_bfs(a)["pisadas"] is not None


def test_bench_cli_seed():
    """El CLI bench --seed emite el JSON con los numeros canonicos."""
    proc = subprocess.run(
        [sys.executable, "-m", "laberinto.bench", "--seed", "12229"],
        cwd=RAIZ, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    salida = json.loads(proc.stdout)
    assert salida["semilla"] == 12229
    assert salida["ascii_sha256"] == (
        "53912008e1aad87abf47e5da8657dd27672346e3e389d32e2cff41ff41e07e5e")
    for nombre, (pisadas, longitud) in CANON_12229.items():
        assert salida["algoritmos"][nombre]["pisadas"] == pisadas, nombre
        assert salida["algoritmos"][nombre]["longitud"] == longitud, nombre


def test_bench_seed_sin_numba():
    """bench --seed no exige numba (importacion perezosa de stats)."""
    with tempfile.TemporaryDirectory() as tmp:
        # Un "numba" que siempre falla al importar.
        Path(tmp, "numba.py").write_text(
            'raise ImportError("numba bloqueado a proposito para el test")\n',
            encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONPATH"] = tmp + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [sys.executable, "-m", "laberinto.bench", "--seed", "12229"],
            cwd=RAIZ, capture_output=True, text=True, timeout=120, env=env)
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout)["algoritmos"]["astar"]["pisadas"] == 454
        # Pero --stats si lo necesita y debe fallar sin numba.
        proc_stats = subprocess.run(
            [sys.executable, "-m", "laberinto.bench", "--stats", "2"],
            cwd=RAIZ, capture_output=True, text=True, timeout=120, env=env)
        assert proc_stats.returncode != 0
        assert "numba" in proc_stats.stderr.lower()


def test_frames_progreso_paso_absoluto(tmp_path):
    """frames_progreso genera los 4 frames por paso absoluto."""
    from laberinto.viz import frames_progreso
    m = generar_laberinto(12229)
    res = comparar(m)
    rutas = frames_progreso(m, res, str(tmp_path / "carrera"))
    assert len(rutas) == 4
    for ruta in rutas:
        assert Path(ruta).is_file()
        assert Path(ruta).stat().st_size > 0
