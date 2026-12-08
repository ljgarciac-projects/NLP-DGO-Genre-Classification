"""
Punto de entrada para Streamlit Community Cloud.

Community Cloud instala las dependencias que encuentra primero en la carpeta del archivo principal y después en la
raíz, y prefiere `uv.lock`. El `uv.lock` de la raíz instala torch con CUDA (varios GB), pensado para entrenar en GPU.
Por eso el despliegue usa este archivo como entrada: así toma `deploy/requirements.txt` (torch solo CPU) y ejecuta
la misma app de la raíz, sin duplicar código.

En local se sigue usando:  uv run streamlit run app.py
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent.parent / "app.py"), run_name="__main__")
