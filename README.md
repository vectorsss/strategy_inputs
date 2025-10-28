# Strategic inputs: feature selection from game-theoretic perspective <!-- omit in toc -->

### Quick start

Download the dataset and put it in the `./paper/data` folder.
```shell
mkdir local
wget https://huggingface.co/datasets/rototoHF/tabm-data/resolve/main/data.tar -O local/tabm-data.tar.gz
mkdir data
tar -xvf local/tabm-data.tar.gz -C data
```
Then run:
```
cd paper
./reproduce.sh # -- without feature selection
./sampler.sh   # -- with feature selection
```

### Datasets description

We selected 10 datasets from the `tabm-data` collection.

| Dataset | Task | Features | Training Samples | Description |
|---------|------|----------|------------------|-------------|
| **adult** | Binary Classification | 6 num, 7 cat, 1 bin | 26,048 | Census income prediction (>50K) |
| **california** | Regression | 8 num | 13,209 | California housing prices |
| **diamond** | Regression | 6 num, 3 cat | 34,521 | Diamond price prediction |
| **higgs-small** | Binary Classification | 28 num | 62,751 | Higgs boson detection |
| **house** | Regression | 16 num | 14,581 | House price prediction |
| **black-friday** | Regression | 4 num, 4 cat, 1 bin | 106,764 | Black Friday sales prediction |
| **churn** | Binary Classification | 7 num, 1 cat, 3 bin | 6,400 | Customer churn prediction |
| **covtype2** | Classification | Mixed | Varies | Forest cover type prediction |
| **microsoft** | Classification | Mixed | Varies | Microsoft dataset |
| **otto** | Multi-class Classification | 93 num | Varies | Otto Group product classification |


### References
> [!NOTE]
> The feature importance algorithm used in this repository is based on the following publications:
```
@article{zhao2024shapgnewfeatureimportance,
  title={{S}hap{G}: New feature importance method based on the {Shapley} value},
  author={Zhao, Chi and Liu, Jing and Parilina, Elena},
  journal={Engineering Applications of Artificial Intelligence},
  volume={148},
  pages={110409},
  year={2025},
  publisher={Elsevier}
}

@inproceedings{zhao2025complete,
  title={Complete-to-Sparse: A Novel Graph Construction Strategy for Efficient {S}hap{G}},
  author={Zhao, Chi and Liu, Jing and Parilina, Elena},
  booktitle={International Conference on Mathematical Optimization Theory and Operations Research},
  pages={180--194},
  year={2025},
  organization={Springer}
}
```