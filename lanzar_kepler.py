"""Abre la app KEPLER descargada en el navegador."""
import os
import shutil
import socket
import subprocess
import sys
import time
import webbrowser


def carpeta_app():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def comando_python():
    if not getattr(sys, "frozen", False):
        return [sys.executable]
    lanzador = shutil.which("py")
    if lanzador:
        return [lanzador, "-3"]
    python = shutil.which("python")
    if python and os.path.abspath(python) != os.path.abspath(sys.executable):
        return [python]
    raise SystemExit("No se encontro Python en este computador.")


def puerto_abierto(puerto):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex(("127.0.0.1", puerto)) == 0


def main():
    raiz = carpeta_app()
    app = os.path.join(raiz, "ui", "intro.py")
    requisitos = os.path.join(raiz, "requirements.txt")
    if not os.path.isfile(app):
        raise SystemExit(f"No esta el programa: {app}")

    python = comando_python()
    prueba = subprocess.run(
        python + ["-c", "import streamlit, pandas, plotly, openpyxl, databricks.sql"],
        cwd=raiz,
    )
    if prueba.returncode != 0:
        print("Instalando lo que falta para KEPLER...")
        subprocess.check_call(python + ["-m", "pip", "install", "-r", requisitos], cwd=raiz)

    puerto = 8501
    if puerto_abierto(puerto):
        webbrowser.open(f"http://127.0.0.1:{puerto}")
        print("KEPLER ya estaba abierto. Se abrio el navegador.")
        return

    entorno = os.environ.copy()
    entorno["PYTHONUTF8"] = "1"
    entorno["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    proceso = subprocess.Popen(
        python
        + [
            "-m",
            "streamlit",
            "run",
            app,
            "--server.port",
            str(puerto),
            "--server.headless",
            "true",
            "--server.address",
            "127.0.0.1",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=raiz,
        env=entorno,
    )

    for _ in range(60):
        if puerto_abierto(puerto):
            break
        if proceso.poll() is not None:
            raise SystemExit("KEPLER se cerro antes de abrir.")
        time.sleep(0.5)
    else:
        proceso.terminate()
        raise SystemExit("KEPLER no respondio a tiempo.")

    webbrowser.open(f"http://127.0.0.1:{puerto}")
    print("KEPLER esta abierto en el navegador.")
    print("Cierra esta ventana para detener el programa.")
    try:
        proceso.wait()
    except KeyboardInterrupt:
        proceso.terminate()


if __name__ == "__main__":
    main()
