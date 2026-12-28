r"""
Zoeppritz equations and approximations
======================================
This example shows how to compute the PP and PS reflection coefficients of an
interface between two half-spaces using the Zoeppritz equations
(:py:func:`pylops.avo.avo.zoeppritz_scattering`,
:py:func:`pylops.avo.avo.zoeppritz_element`, and
:py:func:`pylops.avo.avo.zoeppritz_pp`), and how these compare with the
approximations available in :py:mod:`pylops.avo.avo`.
"""

import matplotlib.pyplot as plt
import numpy as np

from pylops.avo.avo import (
    akirichards,
    approx_zoeppritz_pp,
    fatti,
    ps,
    zoeppritz_element,
    zoeppritz_pp,
    zoeppritz_scattering,
)

plt.close("all")

###############################################################################
# Let's start by defining the elastic properties of the upper and lower
# half-spaces and the range of P-wave incidence angles

# Upper half-space
vp_up, vs_up, rho_up = 2200.0, 1100.0, 2.2

# Lower half-space
vp_lw, vs_lw, rho_lw = 2500.0, 1300.0, 2.3

# Incidence angles
theta = np.linspace(0.0, 45.0, 46)

###############################################################################
# The full scattering matrix contains the reflection and transmission
# coefficients for all combinations of incident and scattered waves. Single
# elements can be extracted by name, where ``PdPu`` is the reflected P-wave and
# ``PdSu`` is the reflected S-wave for a downgoing incident P-wave
scattering = zoeppritz_scattering(vp_up, vs_up, rho_up, vp_lw, vs_lw, rho_lw, theta)
print(f"Scattering matrix shape: {scattering.shape}")

###############################################################################
# A few convenience wrapper routines are provided to return a single element of
# the matrix. Note that, under the hood, the entire matrix is computed first.
rpp = zoeppritz_pp(vp_up, vs_up, rho_up, vp_lw, vs_lw, rho_lw, theta)
rps = zoeppritz_element(
    vp_up, vs_up, rho_up, vp_lw, vs_lw, rho_lw, theta, element="PdSu"
)

###############################################################################
# We now compute the PP reflection coefficient with different
# approximations. The linearized ones require the average VS/VP ratio and the
# relative contrasts of the elastic parameters across the interface


def contrast(upper, lower):
    """Relative contrast between lower and upper half-spaces"""
    return 2.0 * (lower - upper) / (lower + upper)


vsvp = (vs_up + vs_lw) / (vp_up + vp_lw)
dvp = contrast(vp_up, vp_lw)
dvs = contrast(vs_up, vs_lw)
drho = contrast(rho_up, rho_lw)
dai = contrast(vp_up * rho_up, vp_lw * rho_lw)
dsi = contrast(vs_up * rho_up, vs_lw * rho_lw)

# Approximate Zoeppritz
rpp_approx = approx_zoeppritz_pp(vp_up, vs_up, rho_up, vp_lw, vs_lw, rho_lw, theta)

# Aki-Richards
G1, G2, G3 = akirichards(theta, vsvp)
rpp_aki = G1 * dvp + G2 * dvs + G3 * drho

# Fatti
G1, G2, G3 = fatti(theta, vsvp)
rpp_fatti = G1 * dai + G2 * dsi + G3 * drho

###############################################################################
# For the PS reflection coefficient we use the linearized approximation,
# whose first term is always zero
_, G2, G3 = ps(theta, vsvp)
rps_approx = G2 * dvs + G3 * drho

###############################################################################
# Finally, we compare all of the results
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
axs[0].plot(theta, rpp, "k", lw=4, label="Zoeppritz")
axs[0].plot(theta, rpp_approx, "--r", lw=2, label="Approx. Zoeppritz")
axs[0].plot(theta, rpp_aki, "--g", lw=2, label="Aki-Richards")
axs[0].plot(theta, rpp_fatti, ":b", lw=2, label="Fatti")
axs[0].set(xlabel=r"$\theta$ [°]", ylabel="Reflection coefficient", title="PP")
axs[1].plot(theta, rps, "k", lw=4, label="Zoeppritz")
axs[1].plot(theta, rps_approx, "--r", lw=2, label="PS approx.")
axs[1].set(xlabel=r"$\theta$ [°]", title="PS")
for ax in axs:
    ax.grid()
    ax.legend()
plt.tight_layout()
