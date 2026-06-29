# halo_and_utils/

Halo-model library and NaMaster utility functions used by the analysis scripts. All scripts that do halo-model or power-spectrum computation import from here.

Scripts that need these modules add the following to their import block:

```python
sys.path.insert(0, os.path.join(_REPO_ROOT, "halo_and_utils"))
```

after which both `halomodel.*` and `utils.*` are importable.

---

## halomodel/

Halo occupation distribution (HOD) + halo-model framework for galaxy, CIB, and tSZ power spectra.

| File | Description |
|------|-------------|
| `__init__.py` | Package init |
| `config.py` | Physical and numerical constants used throughout the halo model |
| `cosmology.py` | Cosmology class wrapping CAMB: matter power spectra, growth factor, angular diameter distances |
| `halo.py` | Halo mass function, halo bias, NFW profiles |
| `galaxy.py` | HOD for the unWISE blue sample; galaxy 1-halo and 2-halo terms |
| `cib_MminCIB.py` | CIB emissivity model following Maniyar et al. (2021), including Planck bandpass-filtered SEDs from `data/filtered_snu_planck.fits` |

The SED file path in `cib_MminCIB.py` is resolved at import time via `paths.SNU_PATH`, so `paths.py` must be importable (i.e., the repo root must be on `sys.path` before importing this module).

---

## utils/

NaMaster helper functions and beam/pixel window utilities.

| File | Description |
|------|-------------|
| `__init__.py` | Package init |
| `configuration.py` | Physical constants and instrument parameters: `TCMB`, `LMAX`, `NSIDE`, `beam_fwhm_arcmin` for the four HFI frequencies |
| `namaster.py` | Convenience wrappers around `pymaster`: workspace creation, mode-coupling matrix application, bandpower binning |
