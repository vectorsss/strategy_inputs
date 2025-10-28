#!/bin/bash

# reproduce results
# python bin/evaluate_with_feature_selection.py exp/mlp/california/0-evaluation --no-feature-selection
# datasets=('adult' 'black-friday' 'california' 'churn' 'covtype2' 'diamond' 'higgs-small' 'house' 'microsoft' 'otto' 'why')
# models=('mlp' 'mlp-periodic' 'mlp-periodiclite' 'mlp-piecewiselinear' \
#         'tabm' 'tabm-mini' 'tabm-mini-piecewiselinear' 'tabm-packed' 'tabm-piecewiselinear' 'tabm-sharetrainingbatches' \
#         'tabm-sharetrainingbatches-mini' 'tabm-sharetrainingbatches-mini-piecewiselinear' 'tabm-sharetrainingbatches-piecewiselinear')
#datasets=('black-friday' 'california' 'churn' 'covtype2' 'diamond' 'higgs-small' 'house' 'microsoft' 'otto')
datasets=('adult' 'black-friday' 'california' 'churn' 'covtype2' 'diamond' 'higgs-small' 'house' 'microsoft' 'otto')
models=('mlp' 'mlp-piecewiselinear' \
	'tabm' 'tabm-piecewiselinear')
# for model in "${models[@]}"; do
#     for dataset in "${datasets[@]}"; do
#         python bin/evaluate_with_feature_selection.py exp/${model}/${dataset}/0-evaluation --no-feature-selection
#     done
# done

explainer_types=('sampler')
#explainer_types=('shapley' 'permutation' 'sampler')
#metric_fns=('default' 'model_output' 'r2' 'accuracy' 'f1')
metric_fns=('default')
importance_thresholds=(0.0)

# use diversity sampler with fixed sample ratio 0.1
for model in "${models[@]}"; do
    for explainer_type in "${explainer_types[@]}"; do
        for importance_threshold in "${importance_thresholds[@]}"; do
            for dataset in "${datasets[@]}"; do
		echo "Evaluating ${model} ${explainer_type} ${importance_threshold} ${dataset}"
		python bin/evaluate_with_feature_selection.py exp/${model}/${dataset}/0-evaluation \
		    --explainer ${explainer_type} \
		    --metric-fn default \
		    --sampler diversity \
		    --generate-collaborators --top-k-percent 80 --n_seed 15 --max-collaborator-subset 5
            done
        done
    done
done

# Test with r2 metric (should work same as default for regression)
# python bin/evaluate_with_feature_selection.py exp/mlp/california/0-evaluation \
#     --explainer shapley \
#     --metric-fn default \
#     --sampler diversity \
#     --sample-ratio 0.1 \
#     --importance-threshold 0.0 \
#     --generate-collaborators \
#     --force

# Original test with default metric
# python bin/evaluate_with_feature_selection.py exp/mlp/california/0-evaluation \
#     --explainer sampler \
#     --metric-fn default \
#     --sampler diversity \
#     --sample-ratio 0.1 \
#     --importance-threshold 0.0 \
#     --generate-collaborators \
#     --force

