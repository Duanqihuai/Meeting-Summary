# Vendored Guided Source Separation core

- Upstream: <https://github.com/desh2608/gss>
- Revision: `10fad18cae85e2e4342c77421abc70c9c5da23ed`
- License: MIT, copied verbatim to `GSS_LICENSE`
- Paper: <https://arxiv.org/abs/2212.05271>

Only the numerical core is vendored: STFT/ISTFT, WPE, cACGMM, and
Souden MVDR beamforming. The Lhotse data loader, CLI, recipes, and test
profiling file are intentionally omitted. Internal imports were rewritten
from `gss.*` to `overlap_gss.vendor.gss.*`, and two compatibility fixes were
applied for the current Windows CuPy/NumPy versions.
