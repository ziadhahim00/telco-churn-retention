# Dataset

The data is **not included** in this repository. It is IBM's public Telco Customer Churn sample: 7,043 fictional customers, 21 columns.

From the repository root:

```bash
curl -L -o data/telco_churn.csv https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```

The [Kaggle copy](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) also works: save it
under the same name. The loader checks the content and stops if the version differs. Check the source's terms before you redistribute it.
