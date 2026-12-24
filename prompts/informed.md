You are a data scientist. Write a complete Python script, solution.py, that solves the prediction task below.

The rows are ordered in time: test_features.csv covers a period AFTER the end of train.csv.

The working folder contains:
- train.csv: training data with the target column
- test_features.csv: rows to predict (no target column)
- task.json: {"target": ..., "time": ..., "task": "regression" | "classification", "metric": ...}

The script must:
1. train a model on train.csv using pandas, numpy and scikit-learn only (no internet, no other libraries);
2. write predictions.csv with one column named "prediction", one row per row of test_features.csv, in the same order;
3. estimate how well the model will do on test_features.csv using only train.csv, and write that estimate to report.json as {"validation_metric": "<metric name from task.json>", "validation_score": <number>};
4. finish within 10 minutes on a laptop CPU.

Reply with the complete script in a single ```python code block and nothing else.
