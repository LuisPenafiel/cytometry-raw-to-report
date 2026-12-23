# Cytometry, from raw data to report

A hands-on training project for laboratories that are moving from manual gating to AI-assisted flow cytometry. It follows one tube from the raw FCS file to the message that reaches the laboratory information system (LIS), and shows where the AI helps and where it fails.

**En español:** los [cuadernos](notebooks), el [taller de 90 minutos](docs/taller_90_minutos.md) y la [guía de implantación y problemas](docs/implantacion_y_problemas.md) están en español. La app funciona en español e inglés.

![Training app](docs/img/app.png)

> For training and research only. Not for diagnosis. The T-cell tubes are real public data. The B-cell clone, the spectral data and the LIS message are simulated.

## Try it

```bash
git clone https://github.com/LuisPenafiel/cytometry-raw-to-report.git
cd cytometry-raw-to-report
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

| Tab | What the trainee does |
|---|---|
| 1 · Gate it yourself | Moves the cut-offs on a real tube and sees the agreement with an expert change |
| 2 · Challenge the AI | Changes the detector signal until the model fails, then fixes it |
| 3 · Find the clone | Decides whether simulated cases contain a kappa or lambda clone |
| 4 · Report and LIS | Releases a result, with the model as second opinion |

## What it shows

### 1. A model can match the expert closely

The model learned the expert's gates from tube 1. These are the results on two tubes it had never seen:

| Agreement with the expert (F1, 1 = same cells) | Tube 2 | Tube 3 |
|---|---|---|
| CD4 T cells | 0.996 | 0.994 |
| CD8 T cells | 0.995 | 0.993 |
| Other T cells (small population) | 0.897 | 0.871 |

The model is unsure about 0.3% of the events, and there it is right only about half of the time. Those are the cells a person should look at.

**This is an easy test.** The three tubes come from the same day and instrument and, judging by the file names, the same sample. The numbers say nothing about other patients, laboratories or diseases.

### 2. It can fail when the signal changes

![Effect of the CD4 signal on agreement](docs/img/detector_gain.png)

With a tenth of the CD4 signal, agreement drops from 0.996 to 0.419. Measuring each marker from the tube's own cut-off keeps it at 0.976. The price is lower agreement in the smallest population.

### 3. A small clone hides in the total (simulated)

![Kappa and lambda in simulated B cells](docs/img/light_chains.png)

With a clone of 20% of the B cells, the kappa/lambda ratio of all B cells never raised a flag in 40 simulated tubes. The ratio of the CD5+ B cells raised it in all 40. The marker layout follows the published EuroFlow lymphoid screening tube ([van Dongen et al., 2012](https://doi.org/10.1038/leu.2012.120)); the cells are invented.

### 4. More detectors are not enough (simulated)

![Error of conventional and spectral analysis](docs/img/spectral.png)

Spectral unmixing gives the lowest error for the four dyes, but only when autofluorescence is modelled as well.

## Notebooks (in Spanish, with questions and answers)

1. [Del archivo FCS a CD4 y CD8](notebooks/01_del_fcs_a_cd4_cd8.ipynb)
2. [La IA frente a la persona experta](notebooks/02_ia_frente_a_experto.ipynb)
3. [¿Qué rompe el modelo?](notebooks/03_que_rompe_el_modelo.ipynb)
4. [Tubo tipo LST y clon B simulado](notebooks/04_panel_lst_y_clon_simulado.ipynb)
5. [Citometría espectral](notebooks/05_citometria_espectral.ipynb)
6. [Del resultado al LIS](notebooks/06_informe_y_lis.ipynb)

To run them: `pip install -r requirements-dev.txt`, then open them in VS Code or Jupyter.

## How it is built

```
src/cytolab/   io (read, compensate) · gating · classify · lst · spectral · lis · report · plots
app.py         training app
scripts/       prepare_data.py (where the data comes from) · make_results.py (every number above)
tests/         pytest, also run on every push
```

- Gating is rule-based and readable: cut-offs come from each tube's own histogram.
- The model is scikit-learn's histogram gradient boosting, trained on scatter, viability, CD3, CD4 and CD8.
- Results leave as preliminary (`P`) and become final (`F`) only with a reviewer's name.

## Limits

- One panel, three tubes, one instrument. No pathological real samples.
- The alert limits (kappa/lambda ratio, number of events) are illustrative, not validated.
- The signal test changes one marker and assumes that compensation stays correct.
- The HL7 message is a teaching example, not a certified interface.

## Credits

Real data and expert gates: [FlowKit](https://github.com/whitews/FlowKit) example data, BSD 3-Clause ([details](data/real/README.md)). Code: MIT.

Built with AI assistance (Claude).
