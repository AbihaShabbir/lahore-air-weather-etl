# Project 2 findings: predicting PM2.5 severity from weather

- Best model (chosen by cross-validation on the training data): Gradient boosting (CV macro F1 0.42 ± 0.14). On the final test set it reaches accuracy 58% and macro F1 0.38.
- The baseline that always guesses the most common class scores accuracy 55% but macro F1 only 0.18. Macro F1 is the fairer score here because it counts every class equally.
- The best model beats the baseline by +0.20 macro F1 on the test set. Weather and time of day carry real information about PM2.5 severity, but they do not explain all of it.
- Easiest class: Unhealthy (F1 0.71). Hardest class: Very unhealthy+ (F1 0.14, only 78 test hours).
- Most important input (permutation importance): Humidity, shuffling it lowers macro F1 by 0.050; next is Wind, 24 h avg (0.048). This shows what the model uses, not what causes pollution.
- Inputs step by step (test macro F1): current weather only 0.32; adding the recent weather of the last 24-72 h 0.38; adding hour of day 0.41; adding month 0.38. Recent weather helps. Month does not clearly help (with one year of data the model has seen each month only once).
- The cross-validation gap between the best two models (Gradient boosting and Random forest) is smaller than the fold-to-fold spread (± 0.14), so we cannot say that one is truly better than the other on this small dataset.
- The data covers about 365 days, so the test months (September, October) never appear in the training set. The model must predict a part of the year it has not seen, which is a hard but honest test.
