#!/bin/bash

datasets=('adult' 'black-friday' 'california' 'churn' 'covtype2' 'diamond' 'higgs-small' 'house' 'microsoft' 'otto')
# datasets=('adult' 'black-friday' 'california' 'churn' 'covtype2' 'diamond' 'higgs-small' 'house' 'microsoft' 'otto' 'why')
models=('mlp' 'mlp-piecewiselinear' \
	'tabm' 'tabm-piecewiselinear')
# models=('mlp' 'mlp-piecewiselinear' \
# 	'tabm' 'tabm-mini' 'tabm-mini-piecewiselinear' 'tabm-piecewiselinear')
# models=('mlp' 'mlp-periodic' 'mlp-periodiclite' 'mlp-piecewiselinear' \
#         'tabm' 'tabm-mini' 'tabm-mini-piecewiselinear' 'tabm-packed' 'tabm-piecewiselinear' 'tabm-sharetrainingbatches' \
#         'tabm-sharetrainingbatches-mini' 'tabm-sharetrainingbatches-mini-piecewiselinear' 'tabm-sharetrainingbatches-piecewiselinear')
for model in "${models[@]}"; do
    for dataset in "${datasets[@]}"; do
        python bin/evaluate_with_feature_selection.py exp/${model}/${dataset}/0-evaluation --no-feature-selection
    done
done

