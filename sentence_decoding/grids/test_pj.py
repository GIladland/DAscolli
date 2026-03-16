"""Grid over different configurations.

Export SAVEPATH and DATAPATH environment variables before running.

export SAVEPATH=/data/engs-pnpl/lina4368/projects/brainai/saved && export DATAPATH=/data/engs-pnpl/datasets
"""

import argparse
import hashlib
import json
import os

import neuralset.studies.parkerjones2025

from sentence_decoding.main import Experiment as Exp

from neuraltrain.utils import update_config

from .defaults import default_config

# logging.getLogger("neuralset").setLevel(logging.DEBUG)

default_params = {
    "infra.cluster": None,
    "data.n_timelines": 91,
    "data.train_subsample_ratio": 1.0,
    "save_checkpoints": True, # Needed to load best ckpt
    "use_wandb": True,
    # "brain_model_config.time_agg_out": "eegnet",
    # "data.feature.model_name": "t5-large",
    # "loss": {"name": "MSELoss", "kwargs": {"reduction": "mean"}},
    # "data.num_workers": 1,
    # "reload_checkpoint": "/storage/users/sdascoli/results/sentence_decoding/paper/data.dataset=Armeni2022,usetransformer=True-e99bc806/best.ckpt",
    # "data.feature": {
    #     "name": "FastTextEmbedding",
    #     "model_folder": "/data/home/sdascoli/word2vec",
    #     "aggregation": "trigger",
    #     "infra": {"folder": default_config["infra"]["folder"]},
    # },
    # "transformer_config.heads": 6,
}
default = update_config(default_config, default_params)

params = {
    "data.dataset": "ParkerJones2025",
    "data.split_queries": {
        "val": 'task == "Sherlock1" and session == "11" and run == "2"',
        "test": 'task == "Sherlock1" and session == "12" and run == "2"',
    },
}


def make_job_name(params: dict) -> str:
    digest = hashlib.sha1(
        json.dumps(params, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:10]
    parts = [
        f"ds={params.get('data.dataset', 'na')}",
        f"ratio={params.get('data.train_subsample_ratio', 'na')}",
        f"seed={params.get('seed', 'na')}",
        f"mode={params.get('trainer_config.input_mode', 'na')}",
        f"noise={params.get('trainer_config.noise_scale', 'na')}",
        f"h={digest}",
    ]
    return "|".join(parts)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-subsample-ratio", type=float, default=1.0,
                        help="Ratio of training data to use (default: 1.0)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed (default: 0)")
    parser.add_argument(
        "--input-mode",
        type=str,
        choices=["neural", "gaussian_noise"],
        default="neural",
        help="Use real neural input or replace it with Gaussian noise.",
    )
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=1.0,
        help="Multiplier on the batch-matched Gaussian noise standard deviation.",
    )
    args = parser.parse_args()

    params["data.train_subsample_ratio"] = args.train_subsample_ratio
    params["seed"] = args.seed
    params["trainer_config.input_mode"] = args.input_mode
    params["trainer_config.noise_scale"] = args.noise_scale
    config = update_config(default, params)
    job_name = make_job_name(params)
    folder = os.path.join(config["infra"]["folder"], "test", job_name)
    config["infra"]["folder"] = folder
    if os.path.exists(folder):
        import shutil

        shutil.rmtree(folder)
    task = Exp(
        **config,
    )
    task.infra.clear_job()
    out = task.run()
