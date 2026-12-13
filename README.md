# Preliminary Football Expected Goals Edge Model

A Premier League match analyser that compares a Dixon-Coles-style goals model against bookmaker odds to flag possible value bets.

## What it does
- **Match Analyser:** Pick two teams and enter odds. It shows win/draw/loss probabilities, projected goals, likely scorelines, recent form, and a scoreline probability heatmap.
- **Gameweek Scanner:** Automatically analyses upcoming fixtures using Bet365 odds from the live feed, and can filter to value bets above a chosen edge threshold.

## How the model works
1. Pulls match results from football-data.co.uk (2022-23 through 2025-26).
2. Computes each team's attack and defense strength, weighting recent matches more heavily (exponential time decay).
3. Blends long-term strength with recent form.
4. Predicts expected goals for each side and builds a Poisson scoreline matrix, with the Dixon-Coles correction for low-scoring draws (0-0, 1-1).
5. Edge = model probability minus the probability implied by the odds.

Model parameters (time decay, form window, history/form weight, rho, edge threshold) are adjustable in the sidebar.

## Run it
```
pip install streamlit pandas numpy scipy matplotlib seaborn
streamlit run app.py
```
Needs an internet connection to load the data.

## Limitations
- A simplified Dixon-Coles: team strengths come from weighted average goals, not maximum-likelihood fitting, and rho is set manually.
- Not backtested, so an "edge" here doesn't mean the model beats the market.
- Implied probabilities include the bookmaker's margin.
- Only covers Premier League teams.
- For learning and experimentation, not betting advice.
