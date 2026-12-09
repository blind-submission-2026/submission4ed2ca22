"""Convert iscience_v2 vector SVGs (live text, svg.fonttype='none') into editable native PowerPoint slides (.pptx).

Uses Windows PowerPoint COM automation + ExecuteMso('SVGEdit') ('Convert to Shape') so every axis, line, marker,
box, and text label becomes a native editable PowerPoint object at the exact printed figure dimensions.
Files are staged in Windows %TEMP% to avoid Protected View on WSL UNC shares.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import FIG  # noqa: E402

PS1 = r'''
param([string]$dir)
$ErrorActionPreference = "Stop"
$running = @(Get-Process POWERPNT -ErrorAction SilentlyContinue).Count
$ppt = New-Object -ComObject PowerPoint.Application
$ppt.Visible = -1
try {
  Get-ChildItem -Path $dir -Filter *.svg | Sort-Object Name | ForEach-Object {
    $svg = $_.FullName
    $raw = (Get-Content -Path $svg -TotalCount 20) -join " "
    $wm = [regex]::Match($raw, 'width="([0-9.]+)pt"')
    $hm = [regex]::Match($raw, 'height="([0-9.]+)pt"')
    $wpt = if ($wm.Success) { [double]$wm.Groups[1].Value } else { 493.23 }
    $hpt = if ($hm.Success) { [double]$hm.Groups[1].Value } else { 360.0 }
    $pres = $ppt.Presentations.Add(-1)
    $pres.PageSetup.SlideWidth = $wpt
    $pres.PageSetup.SlideHeight = $hpt
    $sl = $pres.Slides.Add(1, 12)
    $shp = $sl.Shapes.AddPicture($svg, 0, -1, 0, 0, $wpt, $hpt)
    $pres.Windows.Item(1).Activate()
    $shp.Select()
    Start-Sleep -Milliseconds 350
    $converted = $false
    try {
      $ppt.CommandBars.ExecuteMso("SVGEdit")
      Start-Sleep -Milliseconds 700
      $converted = $true
    } catch {
      Write-Output ("WARN SVGEdit skipped for " + $_.Name + ": " + $_)
    }
    $out = $svg.Substring(0, $svg.Length - 4) + ".pptx"
    $pres.SaveAs($out)
    $pres.Close()
    Write-Output ("pptx " + $_.BaseName + " " + [math]::Round($wpt,1) + "x" + [math]::Round($hpt,1) + "pt editable=" + $converted)
  }
} finally {
  if ($running -eq 0 -and $ppt.Presentations.Count -eq 0) { $ppt.Quit() }
  [System.Runtime.InteropServices.Marshal]::ReleaseComObject($ppt) | Out-Null
}
'''


def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.replace("\r", "").strip()


def export_svgs(svg_files, out_dir=FIG):
    svg_files = [Path(f).resolve() for f in svg_files]
    if not svg_files:
        raise FileNotFoundError("No SVG files to convert")
    win_tmp = run(["powershell.exe", "-NoProfile", "-Command", "$env:TEMP"])
    tmp = Path(run(["wslpath", "-u", win_tmp])) / "iscience_v2_pptx"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        for f in svg_files:
            shutil.copy2(f, tmp / f.name)
        ps = tmp / "convert.ps1"
        ps.write_text(PS1, encoding="utf-8")
        win_ps = run(["wslpath", "-w", str(ps)])
        win_dir = run(["wslpath", "-w", str(tmp)])
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", win_ps, "-dir", win_dir],
            capture_output=True,
        )
        out_txt = res.stdout.decode("utf-8", errors="replace").replace("\r", "").strip()
        err_txt = res.stderr.decode("gb18030", errors="replace").replace("\r", "").strip()
        if out_txt:
            print(out_txt)
        if err_txt:
            print("STDERR:", err_txt)
        if res.returncode != 0:
            raise RuntimeError(f"PowerShell failed (rc={res.returncode})")
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in svg_files:
            src = tmp / (f.stem + ".pptx")
            if not src.exists():
                raise RuntimeError(f"Expected {src} was not created")
            shutil.copy2(src, out_dir / src.name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    targets = [Path(p) for p in sys.argv[1:]] if len(sys.argv) > 1 else sorted(FIG.glob("*.svg"))
    export_svgs(targets, FIG)
