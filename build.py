"""Builds the standalone program with PyInstaller, as build.spec describes it."""

import subprocess
import sys

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "build.spec"],
                   check=True)
    print("\nDone. The program is in the dist folder.")
