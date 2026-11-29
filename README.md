# Incremental value of in-process sensing in turning

Code, processed data and cut-level predictions for evaluating surface roughness (Ra and Rz) and diameter error under unseen cutting conditions and materials.

## Main analysis

The [nested analysis instructions](nested/REPRODUCE.txt) reproduce Tables 3 and 4 and Figures 3 and 4. Run those commands inside the `nested` directory. The primary comparison uses 453 cuts, 149 cutting recipes, five outer folds repeated with five seeds, and three recipe-grouped inner folds. Model selection uses only the outer training data.

| Target | Settings MAE (µm) | Required sensing MAE (µm) | Gain (µm), paired 95% interval |
| --- | ---: | ---: | --- |
| Ra | 0.07525 | 0.07230 | +0.00295 [−0.00063, 0.00660] |
| Rz | 0.38840 | 0.37559 | +0.01281 [−0.01006, 0.03439] |
| Diameter error | 1.85536 | 2.04077 | −0.18541 [−0.28277, −0.09520] |

[Cut-level predictions](nested/cut-predictions.csv) cover all four inner partitions. The [full comparison](nested/original/ozet_tablo.csv) includes the multiplicity-adjusted intervals. The [replay verification](nested/verification.json) compares the regenerated summaries against the supplied analysis outputs.

## Additional experiments

The [experiment protocol](experiments/PROTOCOL.txt) covers boundary tests, material transfer, feature representations and controls. The experiments directory includes model code, predictions, summary tables, baseline code and the independent Inconel analysis. For the additional experiments, use a separate Python 3.11 environment with `experiments/requirements.txt`. Run `python run.py --workers 6` and `python summarize.py` from that directory. The main nested analysis uses the versions listed in its own instructions.

## Data sources

Hannover turning data by Denkena and colleagues ([dataset](https://doi.org/10.25835/9xffqwnc), CC BY 3.0). Independent Inconel data by Harigovind, Nair and Sakthivel ([dataset](https://doi.org/10.17632/ybyhxv4czd.3), CC BY 4.0). See [data attribution](DATA_ATTRIBUTION.txt) for the transformations and original publications.
