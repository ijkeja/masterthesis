# data/

Small data files that are committed to the repository, plus a script to download the large maps.

## Files included in the repo

| File | Description |
|------|-------------|
| `filtered_snu_planck.fits` | Planck HFI bandpass-filtered point-source SEDs (S_ν), used by the CIB halo model |
| `unWISE_blue_xmatch_dndz.txt` | Spectroscopic cross-match dN/dz for the unWISE blue sample |
| `fiducials_Tnu_covariance.npz` | Fiducial and smoothed spectra needed for the g×T covariance simulation |
| `fiducials_Compton_covariance.npz` | Fiducial spectra for the g×y and g²×y covariance |
| `fiducials_CIB_covariance.npz` | Fiducial spectra for the g×CIB and g²×CIB covariance |

### `fiducials_Tnu_covariance.npz` — keys

| Key | Description |
|-----|-------------|
| `ells` | Multipole bandpower centres |
| `cl_blue_auto_1h`, `cl_blue_auto_2h`, `cl_blue_auto_fid` | Galaxy auto-spectrum (1-halo, 2-halo, total fiducial) |
| `cl_bluex100_fid`, `cl_bluex143_fid`, `cl_bluex217_fid`, `cl_bluex353_fid` | Galaxy × T_ν fiducial cross-spectra |
| `Cl_s{i}s{j}` (10 pairs) | Signal (foreground) auto- and cross-spectra for T_ν sim injection |
| `cl_T{i}T{j}_fid` (10 pairs) | Smoothed T_ν auto- and cross-spectra (CMB+noise+foreground) |

### `fiducials_Compton_covariance.npz` — keys

Contains theory and measured spectra for g×y, including `Cl_gg_theory`, `Cl_gy_theory`, `Cl_yy_theory`, `S_g2y_total` (skew spectrum), and the measured bandpowers.

### `fiducials_CIB_covariance.npz` — keys

Contains theory and measured spectra for g×CIB at 353/545/857 GHz.

## Subdirectories

These directories exist as placeholders for intermediate outputs that are not committed:

- `effective_SED/` — can hold plots or intermediate CIB SED products
- `fiducial_smoothened_spectra/` — can hold intermediate smoothed spectrum files
- `unWISE_redshift_distribution/` — can hold dN/dz plots

## Files to download separately

Run the download script from the repo root:

```bash
bash data/download.sh /scratch/your_username/data              # maps + simulations
bash data/download.sh /scratch/your_username/data --no-sims    # maps only (faster)
```

Then set `_DATA_BASE` in `paths.py` to the directory you downloaded into.

### Planck HFI frequency maps (PR3, auto-downloaded)

Expected at `_DATA_BASE/Planck/`:
- `HFI_SkyMap_100_2048_R3.01_full.fits`
- `HFI_SkyMap_143_2048_R3.01_full.fits`
- `HFI_SkyMap_217_2048_R3.01_full.fits`
- `HFI_SkyMap_353-psb_2048_R3.01_full.fits`
- `COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits` (common CMB mask)

### Planck NILC Compton-y map (auto-downloaded)

Expected at `_DATA_BASE/y/`:
- `COM_CompMap_Compton-SZMap-nilc-ymaps_2048_R2.00.fits`
- `COM_CompMap_Compton-SZMap-masks_2048_R2.01.fits`

### Planck FFP10 simulations (auto-downloaded unless `--no-sims`)

Expected at `_SIM_BASE/freq{100,143,217,353}/`:
- `febecop_ffp10_lensed_scl_cmb_{freq}_mc_{NNNN}.fits` (CMB realisation)
- `ffp10_noise_{freq}_full_map_mc_0{NNNN}.fits` (noise realisation)

`_SIM_BASE` is configured separately in `paths.py` (it may live on a different storage system from the main data).

### Lenz et al. (2019) CIB maps (manual download)

Available from Harvard Dataverse. Save the 353/545/857 GHz maps and masks to `_DATA_BASE/CIB/`. The download script prints the exact URL.

### unWISE blue-sample galaxy maps (not public)

Contact Alex Krolewski (krolewski@astro.wisc.edu). Expected at `_DATA_BASE/galaxy/blue/`:
- `numcounts_map1_2048-r1-v2_flag.fits` — galaxy count map
- `blue_star_weights.fits` — stellar contamination weights
- `blue_w2_5sig_weights.fits` — W2 depth weights
- `mask_unWISE_full_v10.fits` (in `_DATA_BASE/galaxy/`) — survey mask
