# CNN training instructions

1. Install dependencies:
   `python -m pip install -r requirements.txt`

2. Train both models sequentially:
   `python train.py --data outputs/gs_dataset --class-names outputs/class_names.txt --out models --epochs 30 --batch-size 8`

3. Evaluate:
   `python evaluate.py --data outputs/gs_dataset --class-names outputs/class_names.txt --models models`

Correct-key model trains on NPZ `correct` arrays. Attacker model trains on all five `wrong_train` key arrays per sample. Validation uses only original validation images and training wrong keys. Final attacker evaluation uses the two held-out `wrong_test` keys.

Training augmentations are included only in the training split. The models are trained sequentially to reduce memory usage. Start with batch size 8 on CPU.

Evaluation compares the authorized model on one correct-key view per each of 366 test images against the attacker model on two held-out wrong-key views per same source image (732 views). Interpret the comparison as experimental evidence, not proof of cryptographic security.
