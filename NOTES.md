# Kaggle lessons

- **Feature engineering > model choice**. Spending a day on feature ideas beats swapping XGBoost for LightGBM.
- **CV must match the test split**. Random for IID, stratified for imbalanced, time-series for sequential.
- **Target transforms**. `log1p` for skewed prices, Box-Cox if really ugly. Always invert before submitting.
- **Stacking rarely helps in real life**. It helps on the LB by 0.001, costs you 5x compute, and generally overfits.
- **Read the data dictionary**. Every leak I missed was because I skipped reading it.
