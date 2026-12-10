[![FastAPI](https://img.shields.io/badge/API-FastAPI-005571?style=flat-square&logo=fastapi)](https://fpl-fastapi.azurewebsites.net/docs)
[![React](https://img.shields.io/badge/Frontend-React-61DAFB?style=flat-square&logo=react)](https://ml-fpl.vercel.app/)
[![ML](https://img.shields.io/badge/ML-XGBoost-orange?style=flat-square)](https://xgboost.readthedocs.io/)
[![Azure](https://img.shields.io/badge/Hosted_on-Microsoft_Azure-0089D6?style=flat-square&logo=microsoft-azure&logoColor=white)](https://fpl-fastapi.azurewebsites.net/docs)

#  ML-FPL: Machine Learning Fantasy Premier League Optimal Team

> **Live Website:**[https://ml-fpl.vercel.app/](https://ml-fpl.vercel.app/)

**ML-FPL** is a full stack Machine Learning project built for Fantasy Premier League (FPL). It predicts players points for upcoming fixtures using XGBoost models trained on historical data and then uses Binary Linear Programming to optimizes the squad and substitutions with the max expected points based on multiple constraints under FPL rules.

---

## Features

- **xPts Predicting:** **XGBoost** models tuned with Scikit-Optimize Bayesian Search optimization to predict player points.
- **Defensive Returns:** Specific **XGBoost model** with Poisson to calculate the likelihood of defensive contribution points which were newly added to the game in 2025/2026 season.
- **Linear Optimization:** Uses **PuLP** Binary Linear Programming to find the mathematical best team and bench, adhering to the FPL budget, team limits, and formation constraints.
- **Custom Parameters:**
    - **GW Range:** Optimize for 1-5 next Gameweeks for short or long term insights.
    - **Team Strategy:** Choose between "Best XI" for maximum xPts or "Differential" for lesser owned players whose performances will rank you up the most in FPL.
- **React Website:** Frontend built with React and Tailwind for visualizing the optimal team, see players rankings, and get individual player stats.
- **Automated Updates:** The FastAPI backend has a background scheduler to check the FPL API at 1 AM each day and get the current Gameweek. If there is a change it triggers a rebuild of the master dataset and generates new predictions.

---

## Project Tech Stack

### ML Pipeline & Backend (Python)
- **Pandas and NumPy:** For data manipulation/cleanup and feature engineering.
- **XGBoost:** For Gradient boosting regression models (Predicting xPts/xDefcons).
- **Scikit-Optimize:** For Bayesian Search hyperparameter tuning for the XGBoost models.
- **Scipy Poisson:** Finds the probability for players to reach the defensive contribution points thresholds.
- **PuLP:** Python Binary Linear Programming library for the squad and bench optimization.
- **FastAPI:** For the RESTful API backend.

### Frontend
- **React:** JavaScript Component based framework.
- **Tailwind:** Styling for the Website.
- **Axios:** Promise-based HTTP client for API calls.

### Infrastructure
- **Microsoft Azure:** To host and deploy FastAPI backend.
- **Vercel:** To host React frontend.

---

## Project Pipeline

### 1. Data Ingestion
* **FPL Data:** Pulls historical and current season data from the official FPL API.
* **Defensive Data:** Merged detailed defensive statistics from GitHub community datasets.
* **Multi-Source Ingestion:** Combines and links the Official FPL API with the GitHub defensive data to create a more detailed feature set.

### 2. ML Modeling 
* **Feature Engineering:** Rolling averages, fixture difficulties, and form indicators.
* **XGBoost Models:**
    * **Base Model:** Predicts general expected points without defensive contribution points from new rules.
    * **Defensive Model:** Predicts defensive contributions.
* **Poisson Distribution:** Used for defensive model to calculate the probability of a player breaking defensive point thresholds (eg: a defender reaching 10 defensive contributions which results in an extra 2 pts).

### 3. Predictions
* Gets current season data and upcoming fixtures for every player.
* Predicts expected points for every player for the next 5 Gameweeks.

### 4. Best Team Optimization
* **Best XI:** Uses the **PuLP** library to solve the Binary Linear Programming squad and bench selection problem.
* **Constraints:**
    * Maximum 3 players from each team.
    * Total squad + bench cost cannot exceed €100m budget.
    * Team must use a valid FPL formation (1 GK, 3-5 DEF, 3-5 MID, 1-3 FWD, 11 total players).
* **Parameters:**
    * *Best XI:* Pure expected points maximization.
    * *Differential:* Limits player ownership percentages to find players with highest potential to rank you up relative to other fpl managers.

---

## FastAPI RESTful API Endpoints

* `GET /api/best_team`: Returns the highest expected points starting 11 and bench.
    * *Parameters:* `num_of_gw` (int), `differential` (bool)
* `GET /api/players`: Returns full list of players sorted by xPts or xPts/cost.
    * *Parameters:* `num_of_gw` (int), `sort_by` (str)
* `GET /api/players/{player_id}`: Returns specific detailed stats for a individual player.
* `GET /api/status`: Returns whether the site is in demo or not (during breaks between seasons) and the current gameweek.
* `GET /health`: Returns health status and total loaded player count.

> **Live Interactive API:** The API endpoints are testable live with the FastAPI UI https://fpl-fastapi.azurewebsites.net/docs.
---

## Installation / Setup

### Project Prerequisites:
* Python 3.12
* Node.js and npm

### FastAPI Backend Setup 

```bash
# change directory to backend from root
cd backend

# create virtual environment and activate it
python3 -m venv .venv

# (Linux / MacOS)
source .venv/bin/activate

# (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# install required dependencies
pip install -r requirements.txt

# run local fastapi server (accessible on http://localhost:8000/docs/)
python -m uvicorn app.main:app --reload
```
### React Frontend Setup 

```bash
# change directory to frontend from root
cd frontend

# install required dependencies
npm install

# run local react server (accessible on http://localhost:5173)
npm run dev
```
