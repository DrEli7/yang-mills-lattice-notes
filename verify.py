"""Run the shorter offline research checks. See each checks/ directory for longer runs."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
CHECKS = {
    "hamiltonian": (
        "check_bounds.py", "certificate.py", "check_estimates.py", "check_cutoff.py",
        "check_local.py", "haar_fourth.py", "reproduce.py --case smoke",
    ),
    "plaquette": (
        "check_free.py", "check_group.py", "check_strips.py", "check_rectangles.py",
        "check_chains.py", "check_powers.py",
    ),
    "sources": ("check_strips.py", "check_cubes.py", "check_coulomb.py", "check_green.py"),
    "heatbath": (
        "certify_face.py", "certify_extension.py", "certify_mixed.py", "check_geometry.py",
        "check_layer.py",
    ),
    "transfer": ("verify.py",),
    "weak": ("identities.py", "scaling.py"),
    "purity": ("constants.py", "examples.py"),
    "infrared": ("binary.py", "spectral.py"),
    "flux": (
        "check_features.py", "check_paths.py", "check_marked.py", "check_spectral.py",
        "check_blocks.py", "check_heights.py",
    ),
    "perimeter": ("check_transfer.py", "check_paths.py", "check_insertions.py"),
    "moments": ("check_polar.py", "check_frames.py", "check_paths.py", "check_tree.py"),
    "overlap": ("check_cuts.py", "check_time.py"),
    "vortex": ("check_tube.py", "check_color.py", "check_binary.py"),
    "multiscale": ("check_paths.py", "check_analysis.py"),
    "packet": ("check_allocation.py", "check_packets.py", "check_increment.py"),
    "fan": ("check_fan.py",),
    "barrier": ("check_geometry.py", "check_moments.py"),
    "screening": (
        "check_switch.py", "check_coefficients.py", "check_reflections.py", "check_weak.py",
    ),
    "neutral": ("check_frame.py", "check_variations.py", "check_maxwell.py"),
    "doublefan": ("check_doublefan.py",),
    "averages": ("check_threshold.py", "check_sector.py", "check_local.py", "check_orbits.py"),
    "taper": ("check_entropy.py", "check_reflect.py"),
    "onewall": ("check_grid.py", "check_prediction.py"),
    "cloud": ("check_connectors.py",),
    "sharper": (
        "check_geometry.py", "check_gaussian.py", "check_moments.py", "check_spectrum.py",
    ),
    "slab": ("check_geometry.py", "check_entropy.py", "check_kernel.py"),
    "leading": ("check_currents.py", "check_information.py", "check_cuts.py"),
    "cone": ("check_cone.py",),
    "bands": ("check_bands.py",),
    "shell": ("check_chart.py", "check_support.py"),
    "coulomb": ("check_paths.py", "check_witnesses.py", "check_trial.py", "check_secants.py"),
    "split": ("check_bounds.py", "check_structure.py"),
    "dual": ("check_vertices.py", "check_twists.py"),
    "pressure": ("check_entropy.py", "check_blocks.py"),
    "rates": ("check_boxes.py", "check_repair.py"),
    "window": ("check_modes.py", "check_pairs.py"),
    "products": ("check_padding.py", "check_geometry.py", "check_reflection.py"),
    "cuts": ("check_kernel.py",),
    "fraction": ("check_fraction.py",),
    "sparsevacuum": ("check_sparsevacuum.py",),
    "logward": ("check_logward.py",),
    "allshapes": ("check_allshapes.py",),
    "oddresponse": ("check_oddresponse.py",),
    "alternating": ("check_alternating.py",),
    "kernelgram": ("check_kernelgram.py",),
    "pinnedbulk": ("check_pinnedbulk.py",),
    "vacuumwindow": ("check_vacuumwindow.py",),
    "criticalgauge": ("check_criticalgauge.py",),
    "shapetrace": ("check_shapetrace.py",),
    "jointlevels": ("check_jointlevels.py",),
    "jointflux": ("check_jointflux.py",),
    "localcurve": ("check_localcurve.py",),
    "walk": ("check_walk.py",),
    "semisimple": ("check_semisimple.py",),
    "coldratio": ("check_coldratio.py",),
    "instanton": ("check_instanton.py",),
    "windowlaw": ("check_windowlaw.py",),
    "pairbridge": ("check_pairbridge.py",),
    "tunnel": ("check_tunnel.py",),
    "sparsecut": ("check_sparsecut.py",),
    "hypercolumn": ("check_hypercolumn.py",),
    "pinnedgreen": ("check_pinnedgreen.py",),
    "gaussstep": ("check_gaussstep.py",),
    "forceprobe": ("check_forceprobe.py",),
    "linkgap": ("check_linkgap.py",),
    "reveal": ("check_reveal.py",),
    "heatinfo": ("check_heatinfo.py",),
    "nulltest": ("check_nulltest.py",),
    "clover": ("check_clover.py",),
    "boxentropy": ("check_boxentropy.py",),
    "pressuregap": ("check_pressuregap.py",),
    "rigidity": ("check_rigidity.py",),
    "stressrate": ("check_stressrate.py",),
    "intensity": ("check_intensity.py",),
    "thermallift": ("check_thermallift.py",),
    "affiliation": ("check_affiliation.py",),
    "ordered": ("check_ordered.py",),
    "pointlimit": ("check_pointlimit.py",),
    "pointcone": ("check_pointcone.py",),
    "visible": ("check_visible.py",),
    "coding": ("check_coding.py",),
    "causal": ("check_causal.py",),
    "planes": ("check_planes.py",),
    "batches": ("check_batches.py",),
    "packets": ("check_packets.py",),
    "cells": ("check_cells.py",),
    "smear": ("check_smear.py",),
    "predict": ("check_predict.py",),
    "modular": ("check_modular.py",),
    "recursion": ("check_recursion.py",),
    "chart": ("check_chart.py",),
    "gridfields": ("check_gridfields.py",),
    "information": ("check_information.py",),
    "logtest": ("check_logtest.py",),
    "covers": ("check_covers.py",),
    "vacuum": ("check_vacuum.py", "check_jacobian.py"),
    "screw": ("check_screw.py",),
    "charge": ("check_charge.py",),
    "shift": ("check_shift.py",),
    "signatures": ("check_signatures.py",),
    "volume": ("check_volume.py",),
    "partitions": ("check_partitions.py",),
    "parity": ("check_parity.py",),
    "onebox": ("check_onebox.py",),
    "six": ("check_six.py",),
    "ranks": ("check_ranks.py",),
    "shear": ("check_shear.py",),
    "ward": ("check_ward.py",),
    "stress": ("check_stress.py",),
    "thermal": ("check_thermal.py", "check_counts.py"),
    "cylinder": ("check_cylinder.py",),
    "growing": ("check_growing.py",),
    "torons": ("check_torons.py",),
    "momentum": ("check_momentum.py",),
    "seam": ("check_seam.py",),
    "phases": ("check_phases.py",),
    "running": ("check_running.py",),
    "slow": ("check_slow.py",),
    "surface": ("check_surface.py",),
    "boundary": ("check_boundary.py", "check_small.py", "check_embedding.py"),
}
LEAN = ("Schur.lean", "Doubling.lean", "TwoCuts.lean")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="*", help="Defaults to all of " + ", ".join(CHECKS))
    parser.add_argument("--lean", action="store_true", help="Also check the Lean arguments.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Re-run with assertions on. Remove -O and unset PYTHONOPTIMIZE.")
    groups = args.groups or CHECKS.keys()
    for group in groups:
        if group not in CHECKS:
            parser.error("Unknown group " + group)
    count = 0
    start = time.monotonic()
    for group in groups:
        for command in CHECKS[group]:
            print(f"\n[{group}] {command}", flush=True)
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", *command.split()],
                cwd=ROOT / "checks" / group, check=True,
            )
            count += 1
    if args.lean:
        for name in LEAN:
            print(f"\n[lean] {name}", flush=True)
            subprocess.run(
                ["lean", "-DwarningAsError=true", str(Path("checks") / "lean" / name)],
                cwd=ROOT, check=True,
            )
            count += 1
    print(f"\nCompleted {count} commands in {time.monotonic()-start:.1f} s.")
    print("These checks exercise parts of the arguments. They do not establish the full claims.")


if __name__ == "__main__":
    main()
