# Repo turn monitor

Live app: [repo-turn-monitor.streamlit.app](https://repo-turn-monitor.streamlit.app/)

The app estimates how high SOFR, the US overnight Treasury repo benchmark, may print against the top of the Fed's target range on the coming month-ends and quarter-ends, up to 15 settlement days ahead. It also forecasts the next daily print, and scores every logged forecast once SOFR is published.

![The Forecast page](docs/screenshot.jpg)

Two models run walk-forward on public data (New York Fed, US Treasury, Federal Reserve implementation notes). The next print comes from a two-stage model, AR(1) then a LASSO on its residual, of the spread's gap to its 60-day median, capped at ±25 bp, with an 80% range from past errors. Turns come from linear quantile regression (50th, 90th and 95th percentiles) on a quarter-end flag, ON RRP, TGA as published when the forecast is issued, the 60-day median spread and, at horizons where it has helped on earlier turns, the last print, calibrated on its own past errors. Input and median choices are made walk-forward. Year-ends have no model.

Benchmarks: naive (last value), AR(1), the previous turn, a naive range, and a calendar-only historical premium. A GitHub Actions job runs the forecast on weekdays and commits the log to the `data` branch; the app reads it from there. Runs often start hours late; the Track record headline is how many forecasts were ready by a 10:00 a.m. ET desk cutoff.

## Run

Tested with Python 3.12 (CI) and 3.13.

    git clone https://github.com/olivettieugenie-prog/repo-turn-monitor.git
    cd repo-turn-monitor
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements-lock.txt
    python -m unittest discover -s tests -v
    streamlit run app.py

The tests also run on every push through `.github/workflows/tests.yml`. To rebuild the analysis from the frozen data in `data/processed`, see the Run section of [docs/research-notes.md](docs/research-notes.md). A fresh download (`src/fetch_data.py`) takes the latest data, so it will not reproduce the submitted sample exactly.

The full analysis and the results, including the weak ones, are in [docs/research-notes.md](docs/research-notes.md).

Individual project for Machine Learning with R (emlyon business school), built with Claude (Anthropic) and reviewed with OpenAI Codex. Not investment advice.
