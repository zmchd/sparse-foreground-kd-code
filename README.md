# Sparse-foreground segmentation and knowledge distillation

This code-only distribution supports evaluation of a support-conditioned teacher and a query-only student. It includes study-specific training, validation selection and evaluation scripts, plus a standalone CPU reducer. The scripts have portable path defaults. They do not contain model weights, images, frozen manifests, run logs, paper files or reviewer records.

## Run the independent CPU checks

Use Python 3.10 or later with SciPy installed. From the repository root run

    python -B tools/verify_repository.py

To compute metrics for your own masks, provide a JSON array with one dictionary per image. Each dictionary has four integer pixel counts named tp, fp, fn and tn, plus native_hw containing height and width. Include positive and empty images. Run

    python -B tools/metrics.py counts.json

The output uses percentages. The key nz is mean foreground intersection over union over positive images. The key fpr counts empty images with any false foreground. The key pixel pools the false foreground pixels of empty images. The utility is the equal-cost foreground gain over always predicting background, up to numerical smoothing. The module also provides paired mean intervals, exact sign tests, Holm adjustment and Pareto membership. Only the synthetic checks ship with this package.

## Training and evaluation entry points

The training scripts are integration code for a separate FSS-SAM3 project checkout. They require its sam3 and data packages, distillation student wrapper, loss modules, runtime_safety, train_kd_match_v2 and a compatible train_bnfix module. Training and GPU evaluation require these components and licensed assets. The environment folder lists the core package versions and the CUDA stack used by the study. The CPU checks do not require this stack.

Set REPRO_PROJECT_DIR to the absolute project path. Place train_kd_match_v3_clean.py under model/distillation and train_match_threeheads_clean.py under paper1 in a separate working copy of that checkout. Set REPRO_EXTENSION_DIR to the directory containing code/train_bnfix.py. Set REPRO_BPE, REPRO_TEACHER_CKPT, REPRO_YOLO_CKPT and REPRO_SAM3_CKPT to local asset files. Set REPRO_DATA_DIR, REPRO_MANIFEST_DIR and REPRO_OUTPUT_ROOT to absolute directories for the data, compatible user-provided episode manifests and a fresh writable output directory.

1. Inspect code/run_core_queue.py for the training command generator. code/run_parallel_queue.py provides the original multi-job scheduler for Linux hosts. Use a separate output directory and check your resource budget before running training.
2. Run code/select_checkpoints.py after training. This selects epochs from validation logs. Do not use official test images for training or selection.
3. Run code/evaluate_official_test.py only after freezing choices. The original study-specific evaluator expects three manifests under official_test named full.json, T-A.json and T-B.json.
4. Inspect the count reductions in code/accept_full_nokd.py or use the independent CPU reducer above.

No complete historical experiment can be reproduced from the code alone. Historical counts are necessary to verify the reported scores. A full retraining run requires data, episode lists, trained assets and external modules that are outside this distribution.

## License

MIT for the included source and documentation. See THIRD_PARTY_NOTICES.md for separate dependencies.

## Validation and future experiments

Historical comparisons match seed labels and episode order. Constructing a teacher before the student can consume a different sequence of random numbers. Check the initial trainable parameter digest in each log. For new matched-initialisation experiments, pass --match_student_init to the student trainer in **both** arms. This resets the student seed before construction and the episode seed before a fresh loop. For new teacher fits, --exact_background uses native mask counts for the validation reference. Without this switch the teacher uses the original proxy. Neither option changes published results. The historical queue omits both flags. Use the trainer entry points directly for the new protocol.

Resume from an epoch or latest checkpoint with the same training arguments. Logging frequency, output directory and the resume path can change. For a fully verified resume, use local training and validation manifests and explicit local pretrained student weights when applicable. The trainer records the hashes of these files, any supplied student initialisation checkpoint, and the resolved SAM3 checkpoint, matching head and tokenizer vocabulary when distillation is active. It checks these hashes before training. Changes to the underlying image files and external project code are outside this check. Keep them fixed across a run.

Older checkpoints lack these hashes. After independently confirming the original inputs, add `--allow_unpinned_resume` to resume from a trusted legacy checkpoint or use inputs for which a hash is unavailable. This option never permits different training arguments or changes to a recorded file hash. The resumed run records the hashes available to it. A matching recipe and episode order do not guarantee bitwise identical GPU training.

Step traces append after interruptions. Keep the last record for each epoch and step and verify the reconstructed mean loss against that epoch. The selector recomputes positive and empty episode counts from the fixed 500-episode validation manifest. It checks each epoch's counts and recomputes the false-alarm rate for selection. If the training log records the manifest hash, the selector verifies it as well.

Evaluation binds selections, checkpoints and test lists to hashes and rejects any existing evaluation folder or freeze. After interruption, keep the prior folder for audit and copy the unchanged selection index into a fresh output root to score again. Do not select again. Use only trusted local model files.
