# Operands-Based Static Analysis

This is research about operands-aware malware static analysis using Pytorch. Based on 2-level transformer models and the [Microsoft BIG 2015](https://www.kaggle.com/c/malware-classification).

## Evaluation

Train/Test ratio is 3:1.

| opcode/operand | pooling   | emb_dim | dim_forward | num_encoders | Acc (%) | Conf (%) | F1 Score |
|----------------|-----------|---------|-------------|--------------|---------|----------|----------|
| operand aware  | attention | 64      | 512         | 6            | 98.71   | 97.19    | 0.9672   |
| opcode only    | attention | 64      | 512         | 6            | 99.06   | 98.05    | 0.9664   |

## Process

### Dataset Preprocess

After downloading the dataset, use the following script for dataset preprocessing, where it could take a while, it's ok to take a keyboard break and use `-s` to determine which file to restart from:

``python3 data_preprocess.py -i <dataset_path> -o <output_path> --train_weight <train_test_ratio>``


### Dataset Statistic

After dataset preprocessed, use the following script for statistic plt figs generation:

``python3 data_statistic.py -i <preprocessed_data_path> -o <output_path>``

### Pretrained Word2Vec

After dataset preprocessed, use the following script to generate the pretrained embedding layer based on Skip-gram.

``python3 word2vec.py -i <preprocessed_data_path> -o <output_path> -d <emb_dim>``

### Training

All the hyperparameters are in the **config.py**.

Use the following script for model training with `--opcode_only` to exclude the operands and `-t` for evaluation if required:

``python3 train.py -d "preprocessed_train_data_path" -l "label_path" -o "output_path" -w "pretrained_word2vec"``
