#!/usr/bin/env python3
"""
Download all large data files required for the masterthesis analysis.

Usage:
    python download.py --dest /path/to/your/data/directory

The destination should match _DATA_BASE in paths.py at the repo root.
After downloading, update paths.py to point _DATA_BASE to that directory.

Files downloaded here:
  Planck/  — HFI frequency maps (PR3) + CMB common mask
  galaxy/  — NOTE: unWISE maps are NOT publicly downloadable.
             Contact Alex Krolewski (krolewski@astro.wisc.edu) or the author
             to request the blue-sample maps, weights, and mask.
  Planck_sims/ — FFP10 CMB+noise simulations (100/143/217/353 GHz, 300 realisations each)
  CIB/     — Lenz et al. (2019) HI-cleaned CIB maps at 353/545/857 GHz
  y/       — Planck NILC Compton-y map and mask

Total download size: ~O(100 GB) for the simulations.
"""

import argparse
import os
import subprocess
import sys


PLA_BASE = "http://pla.esac.esa.int/pla/aio/product-action"

PLANCK_MAPS = {
    "HFI_SkyMap_100_2048_R3.01_full.fits":     f"{PLA_BASE}?MAP.MAP_ID=HFI_SkyMap_100_2048_R3.01_full.fits",
    "HFI_SkyMap_143_2048_R3.01_full.fits":     f"{PLA_BASE}?MAP.MAP_ID=HFI_SkyMap_143_2048_R3.01_full.fits",
    "HFI_SkyMap_217_2048_R3.01_full.fits":     f"{PLA_BASE}?MAP.MAP_ID=HFI_SkyMap_217_2048_R3.01_full.fits",
    # Note: the PSB-only 353 GHz map was used in the thesis analysis. The full
    # 353 GHz map (HFI_SkyMap_353_2048_R3.01_full.fits) would have been the more
    # conventional choice, but the noise difference is negligible at the multipoles
    # used here (ℓ ~ 600–2500), where foreground scatter dominates the covariance.
    # The cross-spectrum g×T is unbiased regardless of which map is used.
    "HFI_SkyMap_353-psb_2048_R3.01_full.fits": f"{PLA_BASE}?MAP.MAP_ID=HFI_SkyMap_353-psb_2048_R3.01_full.fits",
    "COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits": f"{PLA_BASE}?MAP.MAP_ID=COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits",
}

COMPTON_Y = {
    "COM_CompMap_Compton-SZMap-nilc-ymaps_2048_R2.00.fits":
        f"{PLA_BASE}?MAP.MAP_ID=COM_CompMap_Compton-SZMap-nilc-ymaps_2048_R2.00.fits",
    "COM_CompMap_Compton-SZMap-masks_2048_R2.01.fits":
        f"{PLA_BASE}?MAP.MAP_ID=COM_CompMap_Compton-SZMap-masks_2048_R2.01.fits",
}


def wget(url, dest_path):
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    if os.path.exists(dest_path):
        print(f"  [skip] {os.path.basename(dest_path)} already exists")
        return
    print(f"  Downloading {os.path.basename(dest_path)} ...")
    subprocess.run(["wget", "-q", "--show-progress", "-O", dest_path, url], check=True)


def download_planck_sims(dest, freqs=("100", "143", "217", "353"), n_sims=300):
    """Download Planck FFP10 CMB + noise simulations."""
    for freq in freqs:
        sim_dir = os.path.join(dest, f"freq{freq}")
        os.makedirs(sim_dir, exist_ok=True)
        print(f"\n  Planck sims {freq} GHz  ({n_sims} CMB + {n_sims} noise):")
        for i in range(n_sims):
            tag4 = f"{i:04d}"
            # CMB
            cmb_name = f"febecop_ffp10_lensed_scl_cmb_{freq}_mc_{tag4}.fits"
            cmb_url  = (f"{PLA_BASE}?SIMULATED_MAP.FILE_ID="
                        f"febecop_ffp10_lensed_scl_cmb_{freq}_mc_{tag4}.fits")
            wget(cmb_url, os.path.join(sim_dir, cmb_name))
            # Noise
            noise_name = f"ffp10_noise_{freq}_full_map_mc_0{tag4}.fits"
            noise_url  = (f"{PLA_BASE}?SIMULATED_MAP.FILE_ID="
                          f"ffp10_noise_{freq}_full_map_mc_0{tag4}.fits")
            wget(noise_url, os.path.join(sim_dir, noise_name))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", required=True, help="Base data directory (set _DATA_BASE in paths.py to this)")
    parser.add_argument("--no-sims", action="store_true", help="Skip the large FFP10 simulations (~100 GB)")
    args = parser.parse_args()

    dest = os.path.abspath(args.dest)
    print(f"Downloading to: {dest}")

    # Planck frequency maps + common mask
    print("\n=== Planck HFI maps + common mask ===")
    planck_dir = os.path.join(dest, "Planck")
    for fname, url in PLANCK_MAPS.items():
        wget(url, os.path.join(planck_dir, fname))

    # Planck Compton-y map and mask
    print("\n=== Planck Compton-y (NILC) map + mask ===")
    y_dir = os.path.join(dest, "y")
    for fname, url in COMPTON_Y.items():
        wget(url, os.path.join(y_dir, fname))

    # Lenz CIB maps — Harvard Dataverse
    print("\n=== Lenz et al. (2019) HI-cleaned CIB maps ===")
    print("  These are on Harvard Dataverse. Download manually from:")
    print("  https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/8A1SR3")
    print("  Save the 353/545/857 GHz CIB maps and masks to:")
    print(f"  {os.path.join(dest, 'CIB/')}")

    # unWISE galaxy maps
    print("\n=== unWISE galaxy maps (blue sample) ===")
    print("  The unWISE blue-sample maps, weights, and mask are NOT publicly downloadable.")
    print("  Contact Alex Krolewski (krolewski@astro.wisc.edu) to request these files.")
    print("  Place them in:")
    print(f"  {os.path.join(dest, 'galaxy', 'blue/')}")
    print("  Required files:")
    print("    numcounts_map1_2048-r1-v2_flag.fits")
    print("    blue_star_weights.fits")
    print("    blue_w2_5sig_weights.fits")
    print("    mask_unWISE_full_v10.fits  (in galaxy/)")

    # Planck FFP10 simulations
    if not args.no_sims:
        print("\n=== Planck FFP10 simulations (~100 GB) ===")
        sims_dir = os.path.join(dest, "CMB_freq_sims")
        download_planck_sims(sims_dir)
    else:
        print("\n[Skipped] Planck FFP10 simulations (--no-sims)")

    print("\nDone. Update _DATA_BASE in paths.py to point to:")
    print(f"  {dest}")


if __name__ == "__main__":
    main()
