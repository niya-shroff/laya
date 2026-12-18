from laya.train import TrainConfig, finetune

# Setting calib_frac=0.0 skips holding out a 10% calibration slice so all
# training items are used for gradient updates (temperature stays at 1.0 and
# abstention thresholds are not fitted).
cfg = TrainConfig(
    calib_frac=0.0,
    loss="soft-ce",
    epochs=12,
    micro_batch=4,
    grad_accum=4,
)

finetune(
    data="data/training/one/training.jsonl",
    output_dir="artifacts/exp1_encoder_ckpt",
    model_dir="convaiinnovations/laya-typed-decisions",
    config=cfg,
)
