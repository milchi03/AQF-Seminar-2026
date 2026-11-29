# AQF-Seminar-2026

Code for our seminar paper on reinforcement learning for index tracking under square-root market impact
(Applied Quantitative Finance Seminar, 2026). It builds on *Reinforcement Learning for Financial Index Tracking*
(Peng, Gong, He; arXiv 2308.02820).

1. Replicate the paper's PPO approach for tracking the S&P 500.
2. Add a square-root-law market impact cost to the rebalancing equation and compare policies trained with
   and without it.

## Layout

```
├── src/
│   ├── data/            WRDS pipeline: data I/O, market series, S&P 500 constituents, stock panel
│   └── rl/              environment and costs, networks, PPO training, evaluation, MM benchmark
├── configs/             experiment configs: development window, 1991–2021 replication with and without impact
├── tests/               pytest suite
├── notebooks/
│   ├── data/            overviews of the market series and S&P 500 constituents
│   └── rl/              training diagnostics and results
├── paper/
│   ├── literature/      references.bib
│   └── proof/           notes on the impact cost and the rebalancing equation
└── requirements.txt
```

## Data

The data is licensed through WRDS and is not part of this repo. It is rebuilt from WRDS with your own
account, which needs access to CRSP, Compustat, CBOE and Datastream. The WRDS username is read from
`--wrds-username`, `$WRDS_USERNAME` or `~/.pgpass`.

Everything is written below the data root `$AQF_DATA_DIR`, which defaults to `data/` in the repo and can be set
in `.env`.

## Setup

Python 3.11 or later:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data.build --all   # market series, constituents, stocks, corporate actions
python -m pytest
```

## Running experiments

```bash
python -m src.rl.experiment   # small synthetic example, no WRDS needed

python -m src.rl.experiment --config configs/replication_1991_2021.json \
    --mode train --iterations 44000 --workers 6 --run-id paper_44k
python -m src.rl.experiment --config configs/replication_1991_2021_impact.json \
    --mode train --iterations 44000 --workers 6 --run-id impact_44k
```

Runs save checkpoints and results under `$AQF_DATA_DIR/processed/rl_runs/<run-id>/`, and `--resume` continues
an interrupted run. The results are analysed in `notebooks/rl/experiment_results.ipynb`.

## Notebooks

Notebooks are committed without outputs, because their tables and charts are derived from licensed data. The
nbstripout filter in `.gitattributes` strips them on staging. Set it up once per clone:

```bash
git config filter.nbstripout.clean ".venv/bin/python -m nbstripout --keep-id"
git config filter.nbstripout.smudge cat
git config filter.nbstripout.required true
git config diff.ipynb.textconv ".venv/bin/python -m nbstripout --keep-id -t"
```
