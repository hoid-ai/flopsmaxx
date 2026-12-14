from pathlib import Path
from zipfile import ZipFile


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    version = Path("VERSION").read_text().strip()
    base = f"flopsmaxx-{version}"
    wheel = f"{base}-py3-none-any.whl"
    info = f"{base}.dist-info"
    files = {
        "flopsmaxx.py": (
            "from importlib.metadata import version\n\n"
            "def main():\n"
            '    print(version("flopsmaxx"))\n'
        ),
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: flopsmaxx\nVersion: {version}\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{info}/entry_points.txt": "[console_scripts]\nflopsmaxx = flopsmaxx:main\n",
    }
    record = f"{info}/RECORD"
    files[record] = "".join(f"{name},,\n" for name in (*files, record))
    with ZipFile(Path(wheel_directory) / wheel, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return wheel
