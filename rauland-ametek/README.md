# Modeling Presence of Physiological Alarms Using Telemetry and EMR Data

## Project Purpose

This project aims to analyze telemetry and electronic health record (EHR) data from a public database ([ALoTT dataset](https://physionet.org/content/alott/1.0.0/)) to predict the presence of physiological alarms. The ultimate goal is to provide insights for optimizing nurse staffing allocations based on patient conditions. The current repository provides a pipeline for processing alarm data and running logistic regression with cross-validation to model meaningful predictors of the presence of a physiological alarm.


## Setup Instructions

### 1. Clone Repository

git clone https://github.com/NUMLDS/rauland-ametek.git
cd rauland-amatek
git checkout nu_cohort
    
### 2. Install Environment and Dependencies

#### Create a Python virtual environment:

`python -m venv venv`
`source venv/bin/activate # Mac/Linux`
`venv\Scripts\activate # Windows`

#### Install required packages:

`pip install -r config/requirements.txt`

### 3. Download Intermediate Data

- Download intermediate data from the [shared link](https://drive.google.com/file/d/15xVP6j89y3piV7O3dh4ytagsAwrDFgNS/view?usp=sharing).
- Place the folder in `rauland-ametek` project home folder and unzip.

## Configuration

All paths and parameters are managed in `config/config.yaml`. Example:

```bash 
paths:
raw_root: "../shared/alott/physionet.org/files/alott/1.0.0/telemetry-data/"
processed_dir: "data/processed"
events_file: "data/processed/01_events_file/events_filtered.parquet"

collect_alarms:
out: "data/processed/01_batched_alarm_files/alarm_collapsed_3.parquet"
n: 750
seed: 42
resume: True

batching:
alarm_prefix: "alarm_collapsed_3"

modeling:
target: "had_phys_alarm"
results_file: "data/processed/results/lobo_results_1126.pkl"
```

## Running the Pipeline

### Full Run

- Point `raw_root` in `config.yaml` to raw data.
- Run the main scripts to generate processed batches and model outputs.

### Partial / Resumed Run

- Point `raw_root` and `processed_dir` to existing processed data.
- Enable `resume: True` in config to skip already processed batches.
- python run_pipeline.py

## Viusalization Alarm Timeline
Within `notebooks/visualisation_demo.ipynb`, the output interative html will be saved under `reports/figures/timeline_with_alarms_amrnXXXX.html`.

## Deliverables

- Assessment of data quality from the [ALoTT dataset](https://physionet.org/content/alott/1.0.0/).
- Defined assumptions for feature engineering, modeling options, and accuracy metrics.
- Trained model with documentation on hyperparameters, accuracy, and limitations.

## References

- [ALoTT Dataset on PhysioNet](https://physionet.org/content/alott/1.0.0/)
- Nursing shortage context: [USA.edu article](https://www.usa.edu/blog/nursing-shortage/#:~:text=Education%20is%20the%20bedrock%20for,typically%20have%20stronger%20job%20prospects)




