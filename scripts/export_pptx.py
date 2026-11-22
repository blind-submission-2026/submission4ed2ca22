"""Render PowerPoint figures with PowerPoint itself (Windows PowerPoint, called from WSL).

For every .pptx given, writes next to it (or into --out): a vector PDF saved by PowerPoint, a PNG of the slide at
--dpi, and an LZW-compressed TIFF with the same pixels. The files are copied to the Windows temporary folder for the
export, because PowerPoint opens files from the WSL share in Protected View. A running PowerPoint is not closed and
its open presentations are not touched.

  python scripts/export_pptx.py figures/pptx/Figure1.pptx [more.pptx ...] [--out DIR] [--dpi 600]
"""
import argparse
import shutil
import subprocess
from pathlib import Path

from PIL import Image

PS1 = r'''
param([string]$dir, [int]$dpi = 600)
$ErrorActionPreference = "Stop"
$running = @(Get-Process POWERPNT -ErrorAction SilentlyContinue).Count
$ppt = New-Object -ComObject PowerPoint.Application
try {
  Get-ChildItem -Path $dir -Filter *.pptx | ForEach-Object {
    $pres = $ppt.Presentations.Open($_.FullName, -1, 0, 0)
    $w = [int][math]::Round($pres.PageSetup.SlideWidth / 72 * $dpi)
    $h = [int][math]::Round($pres.PageSetup.SlideHeight / 72 * $dpi)
    $base = $_.FullName.Substring(0, $_.FullName.Length - 5)
    $pres.Slides.Item(1).Export($base + ".png", "PNG", $w, $h)
    $pres.SaveAs($base + ".pdf", 32)
    $pres.Close()
    Write-Output ("exported " + $_.Name + " " + $w + "x" + $h)
  }
} finally {
  if ($running -eq 0 -and $ppt.Presentations.Count -eq 0) { $ppt.Quit() }
  [System.Runtime.InteropServices.Marshal]::ReleaseComObject($ppt) | Out-Null
}
'''


def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.replace("\r", "").strip()


def export(files, out=None, dpi=600, tiff=True):
    files = [Path(f).resolve() for f in files]
    win_tmp = run(["powershell.exe", "-NoProfile", "-Command", "$env:TEMP"])
    tmp = Path(run(["wslpath", "-u", win_tmp])) / "hgnn_pptx_export"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        for f in files:
            shutil.copyfile(f, tmp / f.name)
        (tmp / "export.ps1").write_text(PS1)
        print(run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                   win_tmp + r"\hgnn_pptx_export\export.ps1", "-dir", win_tmp + r"\hgnn_pptx_export", "-dpi", str(dpi)]))
        for f in files:
            dst = Path(out) if out else f.parent
            dst.mkdir(parents=True, exist_ok=True)
            for ext in ("pdf", "png"):
                shutil.copyfile(tmp / f"{f.stem}.{ext}", dst / f"{f.stem}.{ext}")
            if tiff:
                im = Image.open(dst / f"{f.stem}.png").convert("RGB")
                im.save(dst / f"{f.stem}.tiff", compression="tiff_lzw", dpi=(dpi, dpi))
                im.save(dst / f"{f.stem}.png", dpi=(dpi, dpi))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("files", nargs="+")
    a.add_argument("--out", default=None)
    a.add_argument("--dpi", type=int, default=600)
    a.add_argument("--no_tiff", action="store_true")
    args = a.parse_args()
    export(args.files, args.out, args.dpi, not args.no_tiff)
