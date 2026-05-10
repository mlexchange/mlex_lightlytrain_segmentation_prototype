# =================Training Commands==================================== #
train_lightly_vits16_eomt:
	python mlex_lightly/main.py example_yamls/example_lightly_train.yaml --train

# =================Inference Commands==================================== #
segment_lightly_vits16_eomt:
	python mlex_lightly/main.py example_yamls/example_lightly_train.yaml