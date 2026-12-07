# Infodemic: Evolved Prebunking Against Misinformation Spread

**Course:** IT142622 – Complex Systems Modelling and Optimization (Østfold University of Applied Sciences)  
**Group Members:** Tiana Cartier Catherine Maria Collingwood, Cynthia Gathoni Gichuki, Likhita Kolli  

## Overview
This project investigates whether an evolutionary algorithm can learn a better prebunking (early warning) strategy to stop misinformation on a social network than choosing users at random under the same budget.

We compare two spreading models on a 1,000-user social network:
- **Ordinary Information (Baseline):** Adapted from PyCX's `abm-epidemics.py` SIR model, where sharing users pass a story to friends with probability $0.10$ and stop sharing with probability $0.20$ per step.
- **Misinformation (Threshold Model):** Each user has a personal susceptibility $s_i \in [0, 1]$, which sets how many believing friends ($\varphi_i \in \{1, \dots, 4\}$) they need before believing and spreading the rumor themselves.

With a fixed budget of **50 prebunked users (5%)**, our genetic algorithm evolves weights over 8 user features (such as number of friends, personal susceptibility, and clustering) to decide who should be protected before an outbreak starts.

## Setup & Installation
Install the required Python packages:
```bash
pip install numpy scipy networkx matplotlib
```

https://github.com/user-attachments/assets/74f82e63-97cd-478d-a60c-4d041909dd65


