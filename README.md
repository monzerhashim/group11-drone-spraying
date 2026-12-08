# Group 11: Certificate-guided adaptive GA and ACO for agricultural drone spraying

Code, data and run-level results for the course paper *Certificate-Guided Adaptive Genetic and Ant Colony Search for Agricultural Drone Spraying with Shared Batteries, Chargers and Crew*.

**Start here:** open [`Group11_Notebook.ipynb`](Group11_Notebook.ipynb), or run it in Colab:
https://colab.research.google.com/github/monzerhashim/group11-drone-spraying/blob/main/Group11_Notebook.ipynb

The notebook downloads the code and data from this repository over HTTPS and checks their SHA-256 hashes. It reruns a deterministic subset of every experiment and checks the results against the archive, then rebuilds all tables and figures. No credentials or uploads are needed.

## Contents

| Path | What it is |
|---|---|
| `spray_core.py` | Sortie model, greedy split, event-driven depot dispatcher, independent schedule validator |
| `global_bound.py`, `certify.py` | Route-independent LP lower bound with the compulsory recharge window; exact integer replay of the dual certificate; bottleneck (dual-share) profile |
| `algorithms.py` | Greedy, ILS, GA-F/GA-A/GA-AOS/GA-BA, ACO-F/ACO-A/ACO-BA (plus ACO-BA ablations) |
| `power_exact.py`, `power_core.py`, `exact.py` | Complete-route CP-SAT exact model for small instances |
| `instances.py` | Resource regimes; generated layouts; derivation of blocks from IGN RPG parcels |
| `experiments.py` | All experiments (`python experiments.py {bounds,main,params,ablation,exact,upgrade}`) |
| `analysis.py` | Paired layout-bootstrap statistics, figures, LaTeX numbers |
| `data/layouts.json` | The 24 layouts used in the paper |
| `data/ign_2023/*.geojson` | Raw RPG 2023 parcel snapshots (IGN/ASP, Licence Ouverte / Etalab 2.0) |
| `results/` | Run-level CSV/JSON results of every experiment in the paper |
| `MANIFEST.json` | SHA-256 of every file the notebook downloads |

## Local run

```sh
python -m pip install -r requirements.txt
python experiments.py main --quick      # smoke test
python analysis.py                      # tables, figures, macros from results/
```

Fixed-evaluation results are deterministic for a given seed; wall-clock times vary by machine. The operating parameters are modeled from published equipment values. They are not field measurements.

Data attribution: Registre parcellaire graphique 2023, IGN and ASP, via the Géoplateforme WFS (`https://data.geopf.fr/wfs/ows`), Licence Ouverte / Etalab 2.0.
