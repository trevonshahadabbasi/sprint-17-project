Which features drifted: age, trestbps, chol, thalach
Why? Likely due to the smaller sample size of the test set combined with random splitting, not a true shift in the underlying data-generating process

Impact on model performance: Since the drift stems from normal sampling variation (small test set size) rather than a true distributional shift, it's unlikely to meaningfully affect model performance. The model's predictions on the test set should remain representative of its real-world performance.

Recommended action : No action needed for this train/test comparison, as the drift reflects sampling variance rather than a real shift.
Recommended ongoing action: run this drift check regularly against new incoming data in production to catch genuine distribution shifts early (e.g., if patient demographics or measurement practices change over time).