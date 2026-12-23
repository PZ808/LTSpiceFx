# FuzzDynamics

Perturbative and numerical analysis of nonlinear
analog guitar effects using Julia and LTspice.

## Current circuits

- Silicon Dallas-Arbiter Fuzz Face
- Diode-clipping transistor distortion

## Methods

- DC operating point analysis
- Small-signal linearization
- Frequency-domain nonlinear perturbation theory
- Recursive harmonic generation
- Comparison with SPICE transient simulations
- Harmonic scaling and THD
- Analysis of nonlinear transistor feedback

## Usage

julia Dallas_Perturbation.jl --order=5

## Initial results

For the Fuzz Face, the normalized second and
third harmonics scale approximately as A and A²
in the weakly nonlinear regime.
