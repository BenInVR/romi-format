# Separated representation and parametric regression

This document gives the equations implemented by the model builder and by any
`.romi` consumer. The method follows the non-intrusive separated
representation (PGD/HOSVD) combined with data-driven regression described in
[1–3].

## 1. Problem

A field `T(x, p)` (here the 3D displacement of the moulded part at the end of
the process) is defined on the part domain `x ∈ Ωx ⊂ ℝ³` and depends on a set
of parameters `p = (p1, …, pn) ∈ Ωp ⊂ ℝⁿ`. A design of experiments (DOE)
gives `T` for `J` parameter combinations `p_j`.

The discrete snapshot matrix is

$$
T_{ij} = T(x_i, p_j), \qquad i = 1 \dots 3N_\text{nodes},\; j = 1 \dots J
$$

(the three displacement components of each node are interleaved along `i`).

## 2. Space–parameter separated representation (static fields) — *supported*

The field is written as a finite sum of products of a spatial function and a
parametric function:

$$
T(x, p) \approx \sum_{k=1}^{K} F_k(x)\, H_k(p)
\qquad\Longleftrightarrow\qquad
T_{ij} \approx \sum_{k=1}^{K} F_{ik} H_{jk},
\qquad \mathbf{T} \approx \sum_{k=1}^{K} \mathbf{F}_k \otimes \mathbf{H}_k
$$

### 2.1 Greedy enrichment (fixed point)

Assume the first `k−1` couples are known and let the residual be

$$
\mathbf{T}' = \mathbf{T} - \sum_{m=1}^{k-1} \mathbf{F}_m \otimes \mathbf{H}_m
$$

The new couple `(F_k, H_k)` is the fixed point of the alternating updates

$$
F_{ik} = \frac{\sum_j T'_{ij} H_{jk}}{\sum_j H_{jk}^2},
\qquad
H_{jk} = \frac{\sum_i T'_{ij} F_{ik}}{\sum_i F_{ik}^2}
$$

Enrichment stops when `‖T'‖` falls below a user tolerance, after `K` couples.

### 2.2 Implementation note

For two dimensions (space × parameters) the fixed point above converges to the
leading singular triplets, so the builder computes the result directly with a
truncated SVD:

$$
\mathbf{T} \approx \mathbf{U}_K \boldsymbol{\Sigma}_K \mathbf{V}_K^\top,
\qquad \mathbf{F} = \mathbf{U}_K,\quad \mathbf{H} = (\boldsymbol{\Sigma}_K \mathbf{V}_K^\top)^\top
$$

`F` is then orthonormal. `K = 10` modes is used in the delivered models; the
builder reports the cumulative energy `Σσ_k² / ‖T‖²_F` of each mode. One
model is built per material family.

## 3. Space–time–parameter representation — *documented, not implemented*

For time-dependent outputs (pressure, temperature, weight curves) the method
extends to three functions using a high-order SVD [2, 3]:

$$
T(x, t, p) \approx \sum_{k=1}^{K} F_k(x)\, G_k(t)\, H_k(p),
\qquad
T_{ijh} \approx \sum_{k=1}^{K} F_{ik} G_{jk} H_{hk}
$$

with the fixed point

$$
F_{ik} = \frac{\sum_{j,h} T'_{ijh} G_{jk} H_{hk}}{\sum_j G_{jk}^2 \sum_h H_{hk}^2},\quad
G_{jk} = \frac{\sum_{i,h} T'_{ijh} F_{ik} H_{hk}}{\sum_i F_{ik}^2 \sum_h H_{hk}^2},\quad
H_{hk} = \frac{\sum_{i,j} T'_{ijh} F_{ik} G_{jk}}{\sum_i F_{ik}^2 \sum_j G_{jk}^2}
$$

The `.romi` format does not carry time modes in version 2.

## 4. Parametric regression

The DOE gives `H_k` only at the trained points `p_j`. A regression learns
`H_k(p)` from the couples `(p_j, H_{jk})` so the field can be rebuilt at any new
`p_new`:

$$
T(x, p_\text{new}) \approx \sum_{k=1}^{K} F_k(x)\, H_k(p_\text{new})
$$

### 4.1 Input variables

The material is not encoded as a category but through physical descriptors,
so that the model can be used for materials outside the DOE:

| Variable | Meaning | Unit |
|---|---|---|
| x1 | Density of the material | g/cm³ |
| x2 | Viscosity coefficient `a(T)` | – |
| x3 | Viscosity coefficient `b(T)` | – |
| x4 | Process (melt) temperature `T` | °C |
| x5 | Injection flow rate | cm³/s |
| x6 | Packing pressure | MPa |
| x7 | Viscosity coefficient `c(T)` (3-basis families only) | – |

### 4.2 Regression model

A second-order polynomial with selected interactions, fitted by linear least
squares on the `J` DOE points for each mode `k`:

$$
H_k(p) = a_{1k} + a_{2k}x_1 + a_{3k}x_2 + a_{4k}x_3 + a_{5k}x_4 + a_{6k}x_5 + a_{7k}x_6
       + a_{8k}x_1x_2 + a_{9k}x_1x_3 + a_{10,k}x_1^2 + a_{11,k}x_2^2
       \;\big[\, + a_{12,k}x_7 + a_{13,k}x_1x_7 + a_{14,k}x_7^2 \,\big]
$$

In matrix form, with `Φ` the `J × P` feature matrix: `A = argmin ‖Φ A − H‖²`.
`A` is the content of `aa.bin`.

## 5. Viscosity descriptors

Each material's shear-thinning viscosity `η(γ̇, T)` is projected on
family-wide basis functions of `x = log10(γ̇)`:

$$
\log_{10}\eta(\dot\gamma, T) = a(T)\,F_1(\dot\gamma) + b(T)\,F_2(\dot\gamma)\;\big[+\,c(T)\,F_3(\dot\gamma)\big],
\qquad a(T) = a_0 + a_1T,\; b(T) = b_0 + b_1T,\; c(T) = c_0 + c_1T
$$

### 5.1 Basis functions

**PP family** (2 bases):

| | Coefficients, highest degree first |
|---|---|
| F1 (deg 3) | 0.001689650893807, −0.020141973523350, −0.011548758215166, 0.402116129240042 |
| F2 (deg 5) | −0.004062128094291, 0.059407219948120, −0.301000855109094, 0.506096838186120, 0.247997234554958, −0.787542221111500 |

**PBT-GF25 family** (3 bases, deg 5):

| | Coefficients, x⁵ → x⁰ |
|---|---|
| F1 | −0.000027531836391, 0.000053358631797, 0.001520790581399, −0.000235609185578, 0.004058513778416, −0.296742750606145 |
| F2 | −0.002024990920195, 0.023168087601619, −0.073424311955460, 0.030009085515556, −0.094468735857169, 0.535720822650723 |
| F3 | 0.000800391014453, 0.001378812379281, −0.089704147862658, 0.292345063011461, 0.048829970703885, −0.403384145809666 |

### 5.2 Fitting a material

From `M` measured or computed points `(γ̇_m, T_m, η_m)`, solve in the least-squares sense:

$$
\begin{bmatrix} F_1(\dot\gamma_m) & F_2(\dot\gamma_m) & F_1(\dot\gamma_m)T_m & F_2(\dot\gamma_m)T_m \end{bmatrix}
\begin{bmatrix} a_0 \\ b_0 \\ a_1 \\ b_1 \end{bmatrix} = \log_{10}\eta_m
$$

(three-basis case: `[F1, F2, F3, F1·T, F2·T, F3·T] → [a0, b0, c0, a1, b1, c1]`).

When only Cross-WLF parameters `(n, τ*, D1, D2, D3, A1, A2)` are available, 54
points are generated (18 shear rates × 3 temperatures) with

$$
\eta_0 = D_1 \exp\!\left(-\frac{A_1 (T - D_2)}{A_2 + (T - D_2)}\right),\qquad
\eta = \frac{\eta_0}{1 + (\eta_0\dot\gamma/\tau^*)^{1-n}}
$$

(`T` in K; the pressure-dependent term `D3·p` of the reference temperature `D2 + D3·p` is neglected, `p = 0`), at shear rates 1, 10, 50, 100, 200, 300, 1000, 2000, 5500,
6000, 6500, 7000, 8000, 8500, 9000, 9500, 10000, 100000 s⁻¹ and temperatures
`T_min`, `(T_min+T_max)/2`, `T_max`.

## References

[1] M. Nouri, J. Artozoul, A. Caillaud, A. Ammar, F. Chinesta, O. Köser.
*Shrinkage porosity prediction empowered by physics-based and data-driven hybrid models.*
International Journal of Material Forming, 15(3), 2022.
doi:[10.1007/s12289-022-01677-5](https://doi.org/10.1007/s12289-022-01677-5)

[2] A. Sancarlos, V. Champaney, E. Cueto, F. Chinesta.
*Regularized regressions for parametric models based on separated representations.*
Advanced Modeling and Simulation in Engineering Sciences, 10(1):4, 2023.
doi:[10.1186/s40323-023-00240-4](https://doi.org/10.1186/s40323-023-00240-4)

[3] A. Ammar, M. Ben Saada, E. Cueto, F. Chinesta.
*Casting hybrid twin: physics-based reduced order models enriched with data-driven models enabling the highest accuracy in real-time.*
International Journal of Material Forming, 17(2), 2024.
doi:[10.1007/s12289-024-01812-4](https://doi.org/10.1007/s12289-024-01812-4)
