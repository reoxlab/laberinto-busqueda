# -*- coding: utf-8 -*-
"""Regenera las figuras y datos del reel en out/.

Genera el laberinto canonico (semilla 12229), lo resuelve con los
cuatro algoritmos y escribe: la figura 2x2 final, los frames de
progreso (por paso absoluto, ver viz.frames_progreso), el JSON de
animacion con el orden de visita y la tabla resumen de la estadistica
de 20,000 laberintos (lee out/estadistica_20000.json, que debe
existir; generarla antes con bench --stats 20000).

Uso: python scripts/generar_figuras.py
"""
import json
import sys
sys.path.insert(0, '.')

from laberinto.core import comparar, generar_laberinto
from laberinto.viz import (figura_2x2, figura_resumen_tabla,
                           frames_progreso, guardar_animacion)


def main():
    """Genera todas las figuras del reel en out/."""
    m = generar_laberinto(12229)
    res = comparar(m)
    for nombre, r in res.items():
        print(f"{nombre}: pisadas {r['pisadas']}, camino {r['longitud']}")
    figura_2x2(m, res, "out/carrera_2x2.png")
    print("out/carrera_2x2.png")
    for ruta in frames_progreso(m, res, "out/carrera"):
        print(ruta)
    guardar_animacion(m, res, "out/animacion_12229.json")
    print("out/animacion_12229.json")
    with open("out/estadistica_20000.json", encoding="utf-8") as f:
        resumen = json.load(f)
    figura_resumen_tabla(resumen, "out/tabla_resumen.png")
    print("out/tabla_resumen.png")


if __name__ == "__main__":
    main()
