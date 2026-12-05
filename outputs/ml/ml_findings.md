# Project 2 findings: predicting PM2.5 severity from weather

- Best model (chosen by cross-validation on the training data): Gradient boosting (CV macro F1 0.36 ± 0.11). On the final test set it reaches accuracy 51% and macro F1 0.36.
- The baseline that always guesses the most common class scores accuracy 55% but macro F1 only 0.18. Macro F1 is the fairer score here because it counts every class equally.
- The best model beats the baseline by +0.18 macro F1 on the test set. Weather and time of day carry real information about PM2.5 severity, but they do not explain all of it.
- Easiest class: Unhealthy (F1 0.60). Hardest class: Good/Moderate (F1 0.02, only 211 test hours).
- Most important input (permutation importance): Hour of day, shuffling it lowers macro F1 by 0.058; next is Wind speed (0.048). This shows what the model uses, not what causes pollution.
- With weather alone the test macro F1 is 0.33; adding hour and month gives 0.36. Time information helps.
- The data covers about 365 days, so the test months (September, October) never appear in the training set. The model must predict a part of the year it has not seen, which is a hard but honest test.
