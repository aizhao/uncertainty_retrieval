from data import DEFAULT_VOCAB_PATHS, create_dataloaders
from evaluators import get_evaluator_cls
from language import vocabulary_factory
from loggers.file_loggers import BestModelTracker
from loggers.wandb_loggers import WandbSimplePrinter, WandbSummaryPrinter
from losses import loss_factory
from models import create_models
from optimizers import create_optimizers, create_lr_schedulers
from options import get_experiment_config
from set_up import setup_experiment
from trainers import get_trainer_cls
from transforms import image_transform_factory, text_transform_factory


def dbg(msg):
    print(f"[DEBUG] {msg}", flush=True)


def main():
    dbg("start main")

    configs = get_experiment_config()
    dbg("config loaded")

    export_root, configs = setup_experiment(configs)
    dbg("setup_experiment done")

    if configs["text_encoder"] == "roberta":
        vocabulary = None
        dbg("roberta mode: skip vocabulary_factory")
    else:
        vocabulary = vocabulary_factory(config={
            "vocab_path": configs["vocab_path"] if configs["vocab_path"] else DEFAULT_VOCAB_PATHS[configs["dataset"]],
            "vocab_threshold": configs["vocab_threshold"],
        })
        dbg("vocabulary_factory done")

    image_transform = image_transform_factory(config=configs)
    dbg("image_transform_factory done")

    if configs["text_encoder"] == "roberta":
        text_transform = {"train": None, "val": None}
    else:
        text_transform = text_transform_factory(config={"vocabulary": vocabulary})
    dbg("text_transform ready")

    train_dataloader, test_dataloaders, train_val_dataloaders = create_dataloaders(
        image_transform,
        text_transform,
        configs
    )
    dbg("create_dataloaders done")

    criterions = loss_factory(configs)
    dbg("loss_factory done")


    models = create_models(configs, vocabulary)
    dbg("create_models done")

    import torch
    device = torch.device("cuda:{}".format(configs["device_idx"]))

    if configs["text_encoder"] == "roberta":
        print("[DEBUG] moving text_encoder to device in main", flush=True)
        import time
        t0 = time.time()
        models["text_encoder"].to(device)
        torch.cuda.synchronize()
        print(
            "[DEBUG] moved text_encoder to device in main, time={:.2f}s".format(time.time() - t0),
            flush=True
        )
    optimizers = create_optimizers(models=models, config=configs)
    dbg("create_optimizers done")

    lr_schedulers = create_lr_schedulers(optimizers, config=configs)
    dbg("create_lr_schedulers done")

    train_loggers = [WandbSimplePrinter("train/")]
    summary_keys = get_summary_keys(configs)
    best_metric_key = [key for key in summary_keys if "10" in key][0]

    val_loggers = [
        WandbSimplePrinter("val/"),
        WandbSummaryPrinter("best_", summary_keys),
        BestModelTracker(export_root, metric_key=best_metric_key)
    ]
    dbg("loggers ready")

    evaluators = {
        key: get_evaluator_cls(configs)(models, value, top_k=configs["topk"])
        for key, value in test_dataloaders.items()
    }
    dbg("evaluators ready")

    train_evaluators = {
        key: get_evaluator_cls(configs)(models, value, top_k=configs["topk"])
        for key, value in train_val_dataloaders.items()
    }
    dbg("train_evaluators ready")

    trainer = get_trainer_cls(configs)(
        models,
        train_dataloader,
        criterions,
        optimizers,
        lr_schedulers,
        configs["epoch"],
        train_loggers,
        val_loggers,
        evaluators,
        train_evaluators,
        start_epoch=0
    )
    dbg("trainer created")

    dbg("trainer.run start")
    trainer.run()
    dbg("trainer.run done")


def get_summary_keys(configs):
    summary_keys = ["recall_@{}".format(k) for k in configs["topk"].split(",")]
    return summary_keys


if __name__ == "__main__":
    main()