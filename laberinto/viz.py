# -*- coding: utf-8 -*-
"""Visualizacion para el reel (matplotlib, fondo oscuro).

Cuadricula 2x2 con los cuatro corredores sobre el mismo laberinto,
cada uno con su rastro (celdas visitadas, en orden) y su camino final.
Tambien exporta los datos de animacion (orden de visita por algoritmo)
en JSON para montar el reel, y frames de progreso.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Colores por algoritmo (fondo oscuro, como el reel de referencia).
COLORES = {
    "mano": "#f2c14e",   # Dorado: la mano.
    "dfs": "#4ea8f2",    # Azul: profundidad.
    "bfs": "#58c96b",    # Verde: anchura.
    "astar": "#ef5350",  # Rojo: A*.
}
ETIQUETAS = {
    "mano": "LA MANO",
    "dfs": "PROFUNDIDAD",
    "bfs": "ANCHURA",
    "astar": "A ESTRELLA",
}
ORDEN_CUADRANTES = ("mano", "dfs", "bfs", "astar")
FONDO = "#141414"
PARED = "#e8e8e8"


def _dibujar_paredes(ax, abierto):
    """Dibuja las paredes del laberinto en el eje dado.

    Parametros:
        ax: eje de matplotlib.
        abierto: mascara de direcciones abiertas.

    Devuelve:
        Nada.
    """
    filas, columnas = abierto.shape
    ax.set_xlim(0, columnas)
    ax.set_ylim(filas, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    for f in range(filas):
        for c in range(columnas):
            if not abierto[f, c] & 1:  # Norte.
                ax.plot([c, c + 1], [f, f], color=PARED, lw=1.2)
            if not abierto[f, c] & 2:  # Este.
                ax.plot([c + 1, c + 1], [f, f + 1], color=PARED, lw=1.2)
            if not abierto[f, c] & 4:  # Sur.
                ax.plot([c, c + 1], [f + 1, f + 1], color=PARED, lw=1.2)
            if not abierto[f, c] & 8:  # Oeste.
                ax.plot([c, c], [f, f + 1], color=PARED, lw=1.2)


def _dibujar_rastro(ax, celdas, color, alfa=0.55, tam=140):
    """Pinta las celdas de un rastro como puntos en el eje.

    Parametros:
        ax: eje de matplotlib.
        celdas: lista de (fila, columna) en orden de visita.
        color: color de los puntos.
        alfa: transparencia.
        tam: tamano de los puntos.

    Devuelve:
        Nada.
    """
    if not celdas:
        return
    xs = [c + 0.5 for _f, c in celdas]
    ys = [f + 0.5 for f, _c in celdas]
    ax.scatter(xs, ys, s=tam, c=color, alpha=alfa, linewidths=0)


def _dibujar_camino(ax, camino, color, lw=2.2):
    """Dibuja el camino final como una linea continua.

    Parametros:
        ax: eje de matplotlib.
        camino: lista de (fila, columna) del inicio a la meta.
        color: color de la linea.
        lw: grosor de la linea.

    Devuelve:
        Nada.
    """
    if not camino:
        return
    xs = [c + 0.5 for _f, c in camino]
    ys = [f + 0.5 for f, _c in camino]
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round")


def _dibujar_extremos(ax, inicio, meta):
    """Marca la entrada (S) y la salida (G) del laberinto.

    Parametros:
        ax: eje de matplotlib.
        inicio, meta: tuplas (fila, columna).

    Devuelve:
        Nada.
    """
    ax.scatter([inicio[1] + 0.5], [inicio[0] + 0.5], s=220, c="#ffffff",
               marker="s", linewidths=0, zorder=5)
    ax.text(inicio[1] + 0.5, inicio[0] + 0.5, "S", ha="center",
            va="center", fontsize=9, fontweight="bold", color="#141414",
            zorder=6)
    ax.scatter([meta[1] + 0.5], [meta[0] + 0.5], s=220, c="#ffffff",
               marker="*", linewidths=0, zorder=5)


def figura_2x2(abierto, resultados, ruta, titulo=None, meta=None,
               paso_absoluto=None):
    """Guarda la figura 2x2 con los cuatro corredores.

    Cada cuadrante muestra el mismo laberinto con el rastro del
    algoritmo hasta el paso absoluto pedido y su camino final cuando
    ya llego a la meta. El paso es absoluto (el mismo numero de
    celdas visitadas en los cuatro cuadrantes), no una fraccion del
    recorrido propio de cada uno: asi los frames comparan el mismo
    instante de la carrera.

    Parametros:
        abierto: mascara de direcciones abiertas.
        resultados: diccionario de comparar() con los 4 algoritmos.
        ruta: ruta del PNG de salida.
        titulo: titulo de la figura (None usa uno por defecto).
        meta: celda de salida que se marca (por defecto, la esquina
            opuesta).
        paso_absoluto: numero de celdas visitadas que se muestran en
            cada cuadrante (None = recorrido completo).

    Devuelve:
        La ruta del PNG guardado.
    """
    filas, columnas = abierto.shape
    if meta is None:
        meta = (filas - 1, columnas - 1)
    fig, ejes = plt.subplots(2, 2, figsize=(12, 11))
    fig.patch.set_facecolor(FONDO)
    for ax, clave in zip(ejes.flat, ORDEN_CUADRANTES):
        ax.set_facecolor(FONDO)
        _dibujar_paredes(ax, abierto)
        res = resultados[clave]
        rastro = res.get("orden") or res.get("recorrido") or []
        if paso_absoluto is None:
            n = len(rastro)
        else:
            n = min(paso_absoluto, len(rastro))
        _dibujar_rastro(ax, rastro[:n], COLORES[clave])
        if n >= len(rastro) and res.get("camino"):
            _dibujar_camino(ax, res["camino"], COLORES[clave])
        _dibujar_extremos(ax, (0, 0), meta)
        pisadas = res["pisadas"] if res["pisadas"] is not None else "—"
        longitud = res["longitud"] if res["longitud"] is not None else "—"
        ax.set_title(f"{ETIQUETAS[clave]}  ·  {pisadas} pisadas  ·  "
                     f"camino {longitud}", color="white", fontsize=13,
                     fontweight="bold", pad=8)
    if titulo is None:
        titulo = "Cuatro algoritmos, un laberinto (21×25, semilla 12229)"
    fig.suptitle(titulo, color="white", fontsize=16, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(ruta, dpi=150, facecolor=FONDO)
    plt.close(fig)
    return ruta


def frames_progreso(abierto, resultados, ruta_base, fracciones=(0.25, 0.5, 0.75, 1.0)):
    """Guarda un PNG 2x2 por cada fraccion de progreso pedida.

    La fraccion se aplica al recorrido MAS LARGO de los cuatro: el
    paso absoluto es el mismo en los cuatro cuadrantes, asi cada
    frame muestra el mismo instante de la carrera (el algoritmo que
    ya llego muestra su recorrido completo y su camino final; los
    demas, solo hasta ese paso).

    Parametros:
        abierto: mascara de direcciones abiertas.
        resultados: diccionario de comparar().
        ruta_base: base de las rutas (se anade _25, _50, ... y .png).
        fracciones: fracciones del recorrido mas largo que se muestran.

    Devuelve:
        Lista de rutas de los PNG guardados.
    """
    rastros = []
    for clave in ORDEN_CUADRANTES:
        res = resultados[clave]
        rastros.append(res.get("orden") or res.get("recorrido") or [])
    maximo = max((len(r) for r in rastros), default=0)
    rutas = []
    for fraccion in fracciones:
        sufijo = f"_{int(fraccion * 100):02d}"
        paso = int(round(fraccion * maximo))
        ruta = figura_2x2(abierto, resultados, ruta_base + sufijo + ".png",
                          paso_absoluto=paso)
        rutas.append(ruta)
    return rutas


def guardar_animacion(abierto, resultados, ruta):
    """Exporta los datos de animacion en JSON para montar el reel.

    Parametros:
        abierto: mascara de direcciones abiertas.
        resultados: diccionario de comparar().
        ruta: ruta del JSON de salida.

    Devuelve:
        La ruta del JSON guardado.
    """
    filas, columnas = abierto.shape
    datos = {
        "filas": int(filas),
        "columnas": int(columnas),
        "inicio": [0, 0],
        "meta": [int(filas - 1), int(columnas - 1)],
        "algoritmos": {},
    }
    for clave in ORDEN_CUADRANTES:
        res = resultados[clave]
        rastro = res.get("orden") or res.get("recorrido") or []
        datos["algoritmos"][clave] = {
            "etiqueta": ETIQUETAS[clave],
            "pisadas": res["pisadas"],
            "longitud": res["longitud"],
            "recorrido": [[int(f), int(c)] for f, c in rastro],
            "camino": ([[int(f), int(c)] for f, c in res["camino"]]
                       if res.get("camino") else None),
        }
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False)
    return ruta


def figura_resumen_tabla(resumen, ruta):
    """Guarda un PNG con la tabla resumen de la estadistica.

    Parametros:
        resumen: diccionario de stats.resumir() / stats.corrida().
        ruta: ruta del PNG de salida.

    Devuelve:
        La ruta del PNG guardado.
    """
    nombres = ("mano", "dfs", "bfs", "astar")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    fig.patch.set_facecolor(FONDO)
    ax.axis("off")
    ax.set_facecolor(FONDO)
    datos = [[ETIQUETAS[n],
              f"{resumen['porcentaje_victoria_unica'][n]:.1f} %",
              f"{resumen['media_pisadas'][n]:.0f}",
              f"{resumen['media_camino'][n]:.0f}"]
             for n in nombres]
    tabla = ax.table(cellText=datos,
                     colLabels=["Estrategia", "Gana en pisadas",
                                "Pisadas medias", "Camino medio"],
                     loc="center", cellLoc="center")
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(13)
    tabla.scale(1, 2.0)
    for (_f, c), celda in tabla.get_celld().items():
        celda.set_facecolor("#222222" if _f else "#3a2b12")
        celda.set_text_props(color="white")
    ax.set_title(f"En {resumen['n']:,} laberintos, ¿quien pisa menos?  "
                 f"(empates: {resumen['empates']:,})",
                 color="white", fontsize=14, fontweight="bold", pad=16)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150, facecolor=FONDO)
    plt.close(fig)
    return ruta
