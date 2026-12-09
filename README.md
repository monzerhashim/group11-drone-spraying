# Group 11: Certificate-guided adaptive GA and ACO for agricultural drone spraying

Code, data and run-level results for the course paper *Certified Optimality Gaps for Adaptive Genetic and Ant Colony Search in Agricultural Drone Spraying with Shared Batteries, Chargers and Crew* (A. Sharfy, M. Khalid, A. Magzoub; King Fahd University of Petroleum & Minerals).

**Start here:** open [`Group11_Notebook.ipynb`](Group11_Notebook.ipynb), or run it in Colab:
https://colab.research.google.com/github/monzerhashim/group11-drone-spraying/blob/main/Group11_Notebook.ipynb

The notebook downloads the code and data from this repository over HTTPS and checks their SHA-256 hashes. It reruns a deterministic subset of every experiment and checks the results against the archive, then rebuilds all tables and figures. No credentials or uploads are needed.

## Contents

| Path | What it is |
|---|---|
| `spray_core.py` | Sortie model, greedy split, event-driven depot dispatcher, independent schedule validator |
| `global_bound.py`, `certify.py` | Route-independent LP lower bound with the compulsory recharge window; exact integer replay of the dual certificate; bottleneck (dual-share) profile |
| `algorithms.py` | Greedy, ILS, GA-F/GA-A/GA-AOS/GA-BA, ACO-F/ACO-A/ACO-BA, and the ablation variants |
| `power_exact.py`, `power_core.py`, `exact.py` | Complete-route CP-SAT exact model for small instances |
| `instances.py` | Resource regimes; generated layouts; derivation of blocks from IGN RPG parcels |
| `experiments.py` | All experiments: E1 `main`, E2 `params`, E3 `ablation`, E4 `exact`, E5 `bounds`, E6 `upgrade` |
| `analysis.py` | Paired layout-bootstrap statistics, figures, LaTeX numbers |
| `data/layouts.json` | The 28 layouts used in the paper: 4 real, 16 generated (32 to 128 blocks), 8 small |
| `data/ign_2023/*.geojson` | Raw RPG 2023 parcel snapshots (IGN/ASP, Licence Ouverte / Etalab 2.0) |
| `results/` | Run-level CSV/JSON results of every experiment in the paper |
| `MANIFEST.json` | SHA-256 of every file the notebook downloads |

## Local run

```sh
python -m pip install -r requirements.txt
python experiments.py main --quick       # smoke test (a few minutes)
python analysis.py                       # tables, figures and numbers from results/
# full reproduction, in this order (about 3 h on 2 cores):
python experiments.py layouts            # rebuilds data/layouts.json (identical file)
python experiments.py bounds
python experiments.py main     --workers 2
python experiments.py params   --workers 2
python experiments.py ablation --workers 2
python experiments.py exact    --workers 2
python experiments.py upgrade
python analysis.py
```

Tested with Python 3.13, numpy 2.5.5, scipy 1.18.1 (HiGHS), matplotlib 3.11.2, shapely 2.2.0 and ortools 9.15.6755. The paper's runs used a 2-core Intel Xeon (2.3 GHz) virtual machine with 7 GB of RAM, one single-threaded run per core.

Fixed-evaluation results are deterministic for a given seed; wall-clock times vary by machine. The operating parameters are modeled from published equipment values. They are not field measurements.

Data attribution: Registre parcellaire graphique 2023, IGN and ASP, via the Géoplateforme WFS (`https://data.geopf.fr/wfs/ows`), Licence Ouverte / Etalab 2.0.
