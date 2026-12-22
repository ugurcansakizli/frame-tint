"""Copies this Frame Tint to the headset over the network and installs it there, set to use this PC's colors.

Started by 2-install-on-frame.bat. Uses the ssh and scp programs that come with Windows.
"""

import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PARTS = ("config", "launcher", "models", "scripts", "share", "src", "third_party", "install.sh", "uninstall.sh", "requirements.txt", "README.md")
FOLDER = "frame-tint-from-pc"  # on the headset; never touches a frame-tint folder you may have there already


def pack(path):
    def tidy(info):
        if "__pycache__" in info.name:
            return None
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mode = 0o755 if info.isdir() or info.name.endswith(".sh") or info.name.startswith("launcher/") else 0o644
        return info

    with tarfile.open(path, "w") as t:
        for part in PARTS:
            t.add(os.path.join(ROOT, part), part, filter=tidy)


def main():
    try:
        with open(os.path.join(HERE, "address.txt"), encoding="ascii") as f:
            address = f.read().strip()
    except OSError:
        address = ""
    if not address:
        print("Please start 1-start-pc-colors.bat first and leave it running.")
        return 1
    for tool in ("ssh", "scp"):
        if not shutil.which(tool):
            print(f"PROBLEM: {tool} is missing. In Windows Settings, add the optional feature 'OpenSSH Client'.")
            return 1

    print("This installs Frame Tint on your Steam Frame and restarts SteamVR on it.")
    print("Switch the headset on first. It will ask for its password twice, and shows nothing while you type it.\n")
    frame = input("Name or IP address of the headset [just press Enter for: frame] ").strip() or "frame"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", frame):
        print("PROBLEM: that does not look like a name or an IP address.")
        return 1
    where = f"steamos@{frame}"

    with tempfile.TemporaryDirectory() as tmp:
        archive = os.path.join(tmp, "frame-tint.tar")
        pack(archive)
        print(f"\nCopying ({os.path.getsize(archive) / 1e6:.0f} MB)...", flush=True)
        if subprocess.run(["scp", archive, f"{where}:frame-tint.tar"]).returncode:
            print(f"\nPROBLEM: could not copy to {where}. Is the headset on, in the same network, and is SSH switched on there?")
            return 1
    print("\nInstalling...", flush=True)
    steps = f"mkdir -p {FOLDER} && tar -xf frame-tint.tar -C {FOLDER} && rm frame-tint.tar && cd {FOLDER} && bash install.sh --restart --pc {address}"
    if subprocess.run(["ssh", "-t", where, steps]).returncode:
        print("\nPROBLEM: the installation on the headset did not finish. The lines above say why.")
        return 1
    print("\nDone. Put the headset on and start Frame Tint.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(1)
