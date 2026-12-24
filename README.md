<img src="media/regroup_logo.png" alt="R3GROUP" height="60">

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25595353.svg)](https://doi.org/10.5281/zenodo.25595353)

# `.romi` — reduced-order models for injection moulding

Open specification of the `.romi` file format and of the software that builds
it: a parametric reduced-order model of the final 3D displacement (warpage) of
an injection-moulded part, obtained from a design of experiments (DOE) of
process simulations with a PGD / high-order SVD separated representation and a
regression on process and material descriptors.

https://github.com/user-attachments/assets/dd712868-a19a-47c1-8c62-a0b3944c5d90



*▶ [Watch the 30-second explainer](https://beninvr.github.io/romi-format/media/romi_explainer.mp4): from a DOE of 245 simulations (4.3 GB) to a 7.9 MB `.romi` file in 25 s, then real-time prediction in the browser.*

## Contents

| Path | Content |
|---|---|
| [`docs/romi-format.md`](docs/romi-format.md) | Binary specification of the `.romi` package (v2) |
| [`docs/software-spec.md`](docs/software-spec.md) | Model builder: DOE input format, material configuration, processing, outputs, accuracy, acceptance tests |
| [`docs/pgd-method.md`](docs/pgd-method.md) | Equations: separated representation, regression, viscosity descriptors |
| [`viewer/`](viewer/) | Minimal web viewer to test a `.romi` file in the browser |
| [`examples/IPC_PP_demo.romi`](examples/IPC_PP_demo.romi) | Example model: polypropylene part, 53 647 nodes, 10 modes |
| [`tools/pgd_model_builder.py`](tools/pgd_model_builder.py) | Model builder: DOE database → `.romi` (GUI and command line) |
| [`tools/romi_reader.py`](tools/romi_reader.py) | Reference reader and evaluator (Python + numpy) |
| [`tools/accuracy_study.py`](tools/accuracy_study.py) | Accuracy study on a DOE (training, leave-one-out, leave-one-material-out) |
| [`CITATION.cff`](CITATION.cff), [`references.bib`](references.bib) | How to cite |

## In short

For parameters `p = (density, a(T), b(T)[, c(T)], T, flow rate, packing pressure)`:

```
u(x, p) ≈ Σ_{k=1..K} F_k(x) · H_k(p),       H_k(p) = φ(p)ᵀ · A[:, k]
```

`F` (spatial modes) and `A` (regression coefficients) are stored per material
family in the `.romi` file, together with the tetrahedral mesh. Rebuilding the
field is a single matrix–vector product (about 1 ms in a browser).

## Try it: web viewer

The viewer is a static page (HTML + JavaScript, [three.js](https://threejs.org) from a CDN):
the `.romi` file is read and the model evaluated entirely in the browser.

**Online: [https://beninvr.github.io/romi-format/viewer/](https://beninvr.github.io/romi-format/viewer/)** (no installation). To run it locally:

```bash
git clone https://github.com/BenInVR/romi-format.git
cd romi-format
python -m http.server 8000
# open http://localhost:8000/viewer/   (loads examples/IPC_PP_demo.romi)
```

Or with Docker:

```bash
docker run --rm -p 8000:80 -v "$PWD":/usr/share/nginx/html:ro nginx:alpine
```

Any `.romi` file can be dropped on the left panel. The page must be served
over HTTP (as above): browsers block its JavaScript modules when
`index.html` is opened directly from disk.

The viewer lets you move the process parameters and the density within the
validity range of the model (`bounds.json`, i.e. the DOE range), switch
material, and scale the displacement. The viscosity descriptors a(T), b(T)
are shown read-only: they are computed from the material's viscosity law and
the melt temperature, and are inputs of the model, not user settings.

## Build a model from your DOE

```bash
pip install numpy scipy        # scipy is optional (faster SVD)
python tools/pgd_model_builder.py                          # graphical interface
python tools/pgd_model_builder.py --db DOE.db --template materials.json      # config template
python tools/pgd_model_builder.py --db DOE.db --config materials.json --out build        --nodes nodes.csv --elements elements.csv --name my_part         # -> build/my_part.romi
```

Input formats (DOE table, mesh files, material configuration) are described in
[`docs/software-spec.md`](docs/software-spec.md).

## Read a model in Python

Python ≥ 3.10 and numpy:

```bash
pip install numpy
python tools/romi_reader.py examples/IPC_PP_demo.romi --eval --x4 245 --x5 20 --x6 35
```

```python
# run from the tools/ directory, or add it to PYTHONPATH
from romi_reader import read_romi, evaluate
r = read_romi("examples/IPC_PP_demo.romi")
u = evaluate(r.families["PP"], x1=0.90, x2=8.5, x3=-0.29, x4=235, x5=20, x6=35)
deformed = r.mesh.positions + u          # (n_nodes, 3), mm
```

## How to cite

To cite the `.romi` format and software (all versions; each release also has its own DOI on Zenodo):

> B. Poussard. *R3GROUP .romi — reduced-order model format for injection moulding.* Zenodo. [doi:10.5281/zenodo.25595353](https://doi.org/10.5281/zenodo.25595353)

Please also cite the reference article of the method:

> A. Ammar, M. Ben Saada, E. Cueto, F. Chinesta. *Casting hybrid twin: physics-based reduced order models enriched with data-driven models enabling the highest accuracy in real-time.* International Journal of Material Forming 17(2), 2024. [doi:10.1007/s12289-024-01812-4](https://doi.org/10.1007/s12289-024-01812-4)

Related work:

- M. Nouri, J. Artozoul, A. Caillaud, A. Ammar, F. Chinesta, O. Köser. *Shrinkage porosity prediction empowered by physics-based and data-driven hybrid models.* Int. J. Material Forming 15(3), 2022. [doi:10.1007/s12289-022-01677-5](https://doi.org/10.1007/s12289-022-01677-5)
- A. Sancarlos, V. Champaney, E. Cueto, F. Chinesta. *Regularized regressions for parametric models based on separated representations.* Adv. Model. Simul. Eng. Sci. 10:4, 2023. [doi:10.1186/s40323-023-00240-4](https://doi.org/10.1186/s40323-023-00240-4)

BibTeX entries are in [`references.bib`](references.bib).

## License

[MIT](LICENSE).

## Funding

<img src="media/eu_flag.png" alt="EU flag" height="40">

The R3GROUP project has received funding from the European Union's Horizon
Europe programme under grant agreement No 101091869.

## Contact

Benjamin Poussard — Arts et Métiers (ENSAM), Laval
