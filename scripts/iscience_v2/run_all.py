"""One-command reproducible runner for the complete Phase 4 (iscience_v2) figures, tables, and editable PPTX suite."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "01_build_tables.py",
    "fig1_design.py",
    "fig2_act1_internal.py",
    "fig3_transport.py",
    "fig4_masking.py",
    "fig5_retrain_law.py",
    "fig6_calibration_dca_cost.py",
    "fig_graphical_abstract.py",
    "figS1_flow.py",
    "figS2_obsgnn_ablation.py",
    "figS3_sicdb_sensitivity.py",
    "export_editable_pptx.py",
]


def main():
    py = sys.executable
    for s in SCRIPTS:
        print(f"=== Running {s} ===", flush=True)
        subprocess.run([py, str(HERE / s)], check=True)
    print("ALL PHASE 4 ASSETS BUILT SUCCESSFULLY.")


if __name__ == "__main__":
    main()
