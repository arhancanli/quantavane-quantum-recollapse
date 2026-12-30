# Quantum recollapse with probability one in homogeneous Wheeler–DeWitt cosmology with a scalar field as clock

**Arhan Canli** (Quantavane). Preprint, version 1.0, 31 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

## The question
With a massless scalar field φ as clock, the quantum constraint of a homogeneous universe is

    −∂²Ψ/∂φ² = ΘΨ,   Θ = p² − |q|² − U(a, y),

where a is a multiple of the logarithm of the volume V, y the shape of space, and p, q are their momenta. For many models Θ has exactly one self-adjoint extension, so this equation alone fixes the evolution (earlier preprints, see below). What does this evolution do? Does the universe bounce, or does its volume go to zero?

## The results
Assumptions: exactly one self-adjoint extension, and the strong energy condition for the sources (vacuum curvature, free fields, fluids p = wρ with −(d−2)/d ≤ w ≤ 1 in d space dimensions, cosmological constant Λ ≤ 0). The potential of the shape is arbitrary. For every state:

1. **Nothing stays in between.** The probability that the volume lies in a bounded range away from zero tends to 0 for φ → +∞ and for φ → −∞. There are no bound states.
2. **A bound on a bounce.** The history "large in the far past and large in the far future" has at most the probability ⟨exp(−4π p_φ/k)⟩, where e^{ka} is the power of the volume in the curvature term, with a = ±φ in the flat isotropic model. For three space dimensions and a fixed momentum P of the scalar field this is about exp(−1.53 P/(√G ħ)) (c = 1).
3. **Recollapse.** If the walls of the potential grow in all directions of shape space, the probability of V < ε tends to 1 at both ends of the clock, for every ε > 0. This includes the mixmaster universe (Bianchi IX), products of spheres with hyperbolic spaces and tori (for example Kantowski–Sachs), compact spaces G/H whose isotropy group fixes no direction, and all diagonal Bianchi models of class A with Λ < 0.
4. **Rate.** The volume falls at least as fast as in the flat isotropic universe, and the mean energy density of the clock field tends to infinity.

The proofs rest on an exact formula for the commutator of Θ with coth(πp/k).

## What this does not say
- The results concern these models, this clock and this quantisation (Wheeler–DeWitt equation, Laplace–Beltrami ordering, probabilities at a fixed value of the clock). The two ends are the limits φ → ±∞ of this clock, not moments of proper time. The results do not say that our universe began with a singularity, and they say nothing about the full theory of quantum gravity.
- They say nothing against **loop quantum cosmology**. There Θ is a difference operator in the volume, and the theorems do not apply. For the flat isotropic model with the same clock Abhay Ashtekar, Tomasz Pawłowski and Parampreet Singh found a bounce (2006), and Ashtekar, Alejandro Corichi and Singh proved it in a soluble version (2008).
- With another clock the answer can be different. For Λ > 0 nothing is shown.
- The statements are about probabilities. Whether the *mean* volume tends to zero is open, except for isotropic models.

## What was known
- **Mark Gotay** and **Jacques Demaret** conjectured in 1983 that a unitary quantum evolution with a "fast" clock, one that needs infinite time to reach the classical singularity, always leads to collapse. The scalar field is such a clock. **Nivaldo Lemos** (1996) objected with wave packets in the flat isotropic model. The present results prove cases of the conjecture, in the sense of probabilities.
- **Donald Marolf** (1995) found that the quantum Bianchi IX universe recollapses, in vacuum, in an approximation of WKB type and assuming a self-adjoint extension, after a proof for Kantowski–Sachs. **David Craig** and **James Hartle** (2004) studied Bianchi IX with decoherent histories.
- For the flat isotropic model **David Craig** and **Parampreet Singh** (2010) proved that every state is singular with probability one. For the closed isotropic model **Ashtekar, Pawłowski, Singh** and **Kevin Vandersloot** (2007) computed such wave packets.
- With other rules other answers are found: **Nelson Pinto-Neto** and coauthors (Bohmian trajectories), **Claus Kiefer, Nick Kwidzinski** and **Dennis Piontek** (criteria on the wave function at the singularity), **Hervé Bergeron** and coauthors (affine quantisation), **Steffen Gielen** and **Lucía Menéndez-Pidal** (other clocks).
- Positive commutators: **Tosio Kato**, **Calvin Putnam**, **Richard Lavine**, **Eric Mourre**.
- That there is exactly one extension is taken from earlier preprints: [mixmaster](https://github.com/arhancanli/quantavane-quantum-mixmaster), [static shapes](https://github.com/arhancanli/quantavane-when-is-quantum-cosmology-unique), [Bianchi models](https://github.com/arhancanli/quantavane-unique-quantum-cosmology), [exponential potentials](https://github.com/arhancanli/quantavane-cosmological-completeness).

The search for earlier work was limited. We make no claim of priority.

## Program
The proofs are by hand. `programs/checks.py` (Python 3.9 or newer with numpy, a few seconds) tests the commutator formula, compares 165 reflection amplitudes with the bound of result 2, and follows one closed universe with two coupled shapes. These are floating-point tests, not proofs. The program contains controls, false statements that it has to reject. Results 3 and 4 are not tested by a program.

    cd programs
    pip install numpy
    ./run_and_check.sh python3 checks.py

## Status
Not peer reviewed, and nobody outside the project has checked it. The proofs have not been formalized in a proof assistant. AI tools were used for assistance in all parts of this work: finding and writing the proofs, the program, the literature search, the internal checks and the text. The author takes responsibility for the content.

## Licence
Copyright (c) 2026 Arhan Canli (Quantavane). Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
