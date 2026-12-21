from train import load_and_prepare_data
from evidently import Report
from evidently.presets import DataDriftPreset
import sys
import yaml

with open("configs/train_config.yaml", "r") as f:
    config = yaml.safe_load(f)

drift_threshold = config['thresholds']['drift']

x_train_combined_df, x_test_combined_df, y_train, y_test, config = load_and_prepare_data()

reference = x_train_combined_df
production = x_test_combined_df

# instantiate the object
report = Report(metrics = [DataDriftPreset(threshold = 0.05)])

# run the report
result = report.run(reference_data=reference, current_data = production)


# save html
result.save_html('reports/reference_vs_production_drift.html')

report_dict = result.dict()

print(f"Overall drift share: {report_dict['metrics'][0]['value']['share']}")

for metric in report_dict['metrics'][1:]:
    if metric['value'] > metric['config']['threshold']:
        print(f"{metric['metric_name']} exceeded its limit")

drift_share = report_dict['metrics'][0]['value']['share']
if drift_share > drift_threshold:
    print(f'{drift_share}>{drift_threshold}')
    sys.exit(1)
else:
    print(f'{drift_share}<{drift_threshold}')
