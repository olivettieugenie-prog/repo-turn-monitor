# Repo turn monitor

Live app: [repo-turn-monitor.streamlit.app](https://repo-turn-monitor.streamlit.app/)

Every business day, before SOFR prints, the app forecasts the next print and the coming month-end and quarter-end turns, up to three weeks ahead, against the top of the Fed's target range. It then scores each call once the print is out.

![The Forecast page](docs/screenshot.jpg)

A GitHub Actions job runs the forecast each weekday and commits the log to the `data` branch. The app reads those files and the precomputed tables in `data/processed`, so it refits nothing at start. The model is a walk-forward two-stage LASSO on public data (New York Fed, US Treasury, Federal Reserve implementation notes), benchmarked against a naive forecast and AR(1).

    pip install -r requirements.txt
    streamlit run app.py

The full analysis, the scripts that rebuild the data and the results, including the weak ones, are in [docs/research-notes.md](docs/research-notes.md).

Individual project for Machine Learning with R (emlyon business school), built with help from Claude (Anthropic). Not investment advice.
