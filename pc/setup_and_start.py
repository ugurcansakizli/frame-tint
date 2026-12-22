"""Sets up and starts the PC color helper: everything lands inside this folder, nothing else on the PC is changed.

Started by 1-start-pc-colors.bat. The first run downloads a few GB, later runs start right away.
"""

import ipaddress
import os
import shutil
import socket
import subprocess
import sys
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = os.path.join(HERE, "env")
PY = os.path.join(ENV, "Scripts", "python.exe") if os.name == "nt" else os.path.join(ENV, "bin", "python")
CODE = os.path.join(HERE, "DDColor")
WEIGHTS = os.path.join(HERE, "ddcolor-large")
PORT = 8765
CODE_VERSION = "2adb63f2656ac41cbdf7b894cddd94121a3faf13"
CODE_URL = f"https://github.com/piddnad/DDColor/archive/{CODE_VERSION}.zip"
TORCH = ["torch==2.14.1", "torchvision==0.29.1"]


class Problem(Exception):
    pass


def run(cmd, what):
    if subprocess.run(cmd, cwd=HERE).returncode:
        raise Problem(f"{what} failed. The lines above say why. Starting this file again continues where it stopped.")


def graphics_card():
    """(name, driver number such as 581) of the NVIDIA card."""
    exe = shutil.which("nvidia-smi") or r"C:\Windows\System32\nvidia-smi.exe"
    try:
        out = subprocess.run([exe, "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout
        name, driver = out.strip().splitlines()[0].rsplit(",", 1)
        return name.strip(), int(driver.strip().split(".")[0])
    except (OSError, IndexError, ValueError):
        raise Problem("No NVIDIA graphics card found (nvidia-smi did not answer). Is the NVIDIA driver installed?") from None


def env_ready():
    test = "import torch, torchvision, cv2, numpy, huggingface_hub, sys; sys.exit(0 if torch.cuda.is_available() else 3)"
    return os.path.exists(PY) and subprocess.run([PY, "-c", test], capture_output=True).returncode == 0


def set_up_python(driver):
    uv = os.environ.get("FT_UV") or shutil.which("uv")
    if not uv:
        raise Problem("Please start this with 1-start-pc-colors.bat.")
    if not os.path.exists(PY):
        run([uv, "venv", ENV, "--python", "3.12"], "Setting up Python")
    # CUDA 13 needs driver 580 or newer
    index = "https://download.pytorch.org/whl/" + ("cu130" if driver >= 580 else "cu126")
    run([uv, "pip", "install", "--python", PY, *TORCH, "--index-url", index], "Installing PyTorch")
    run([uv, "pip", "install", "--python", PY, "numpy", "opencv-python-headless", "huggingface-hub"], "Installing OpenCV")
    if not env_ready():
        raise Problem("PyTorch is installed but cannot use the graphics card. Updating the NVIDIA driver usually fixes this.")


def get_code():
    if os.path.exists(os.path.join(CODE, "ddcolor", "model.py")):
        return
    archive = os.path.join(HERE, "ddcolor-code.zip")
    try:
        with urllib.request.urlopen(CODE_URL, timeout=60) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f)
        with zipfile.ZipFile(archive) as z:
            top = z.namelist()[0].split("/")[0]
            z.extractall(HERE, [n for n in z.namelist() if n.startswith((f"{top}/ddcolor/", f"{top}/basicsr/", f"{top}/LICENSE"))])
        os.replace(os.path.join(HERE, top), CODE)
    except OSError as exc:
        raise Problem(f"Could not download the DDColor code: {exc}") from None
    finally:
        if os.path.exists(archive):
            os.remove(archive)


def get_weights():
    model = os.path.join(WEIGHTS, "pytorch_model.bin")
    if os.path.exists(model) and os.path.getsize(model) > 900_000_000 and os.path.exists(os.path.join(WEIGHTS, "config.json")):
        return
    fetch = (
        "import sys; from huggingface_hub import snapshot_download; "
        "snapshot_download('piddnad/ddcolor_modelscope', local_dir=sys.argv[1], allow_patterns=['config.json', 'pytorch_model.bin'])"
    )
    run([PY, "-c", fetch, WEIGHTS], "Downloading the color model")


def my_addresses():
    """This PC's home-network addresses, the one that leads to the internet first."""
    found = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 53))  # sends nothing, only asks which way it would go
            found.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        found += [a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    except OSError:
        pass
    ok = [a for a in dict.fromkeys(found) if ipaddress.ip_address(a).is_private and not a.startswith(("127.", "169.254."))]
    return ok[:6]


def main():
    os.chdir(HERE)
    name, driver = graphics_card()
    print(f"Graphics card: {name} (driver {driver})")
    if not env_ready():
        print("\n[1/3] Installing PyTorch and OpenCV. This is a few GB: time for a coffee.")
        set_up_python(driver)
    print("\n[2/3] DDColor code")
    get_code()
    print("[3/3] Large color model (912 MB on the first run)")
    get_weights()

    places = ",".join(f"{a}:{PORT}" for a in my_addresses())
    if not places:
        raise Problem("This PC does not seem to be on a home network.")
    with open(os.path.join(HERE, "address.txt"), "w", encoding="ascii") as f:
        f.write(places + "\n")
    print("\nStarting. If Windows asks about the firewall, click Allow.")
    print("Leave this window open while you use Frame Tint. Close it to stop.")
    print(f"Address for the headset (2-install-on-frame.bat fills it in by itself): FT_REMOTE={places}\n", flush=True)
    server = os.path.join(HERE, "colorize_server.py")
    return subprocess.run([PY, "-u", server, "--ddcolor", CODE, "--weights", WEIGHTS, "--port", str(PORT)]).returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Problem as exc:
        print(f"\nPROBLEM: {exc}")
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(0)
