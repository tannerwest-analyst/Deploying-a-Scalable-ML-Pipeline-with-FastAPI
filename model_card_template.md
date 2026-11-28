# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details
- Developed by Tanner West in conjunction with Udacity Project, "Deploying a Scalable ML Pipeline with FastAPI", 2026
- RandomForestClassifier
- This is a base model that uses default parameters.

## Intended Use
- For use in demonstrating ML Pipeline implementation.

## Training Data
- Trained with a 20% training split of the provided census.csv dataset.

## Evaluation Data
- Tested with the remaining 80% testing split of the provided census.csv dataset.

## Metrics
- Precision: 0.7408
- Recall: 0.6099
- F1: 0.6690

## Ethical Considerations
- Inferences should not be used to inform decisions in an attempt to manipulate one's salary.

## Caveats and Recommendations
- This data was donated in 1994, inferences thus may not be applicable to today's economic environment.
- This model can be further optimised for better metrics, the default parameter's were used for the model.