"""Grid config for T5 Mapping experiments."""

import argparse
import os

# Set default paths if not already set
if not os.getenv("SAVEPATH"):
    os.environ["SAVEPATH"] = "/data/engs-pnpl/lina4368/projects/brainai/saved"
if not os.getenv("DATAPATH"):
    os.environ["DATAPATH"] = "/data/engs-pnpl/datasets"

import neuralset.studies.parkerjones2025

from neuraltrain.utils import update_config

from sentence_decoding.t5_mapping.main import T5MappingExperiment

# Import defaults from sentence_decoding
PROJECT_NAME = "t5_mapping"

SLURM_PARTITION = os.getenv("SLURM_PARTITION", "")
DATADIR = os.getenv("DATAPATH", "")
BASEDIR = os.getenv("SAVEPATH", "")
CACHEDIR = os.path.join(BASEDIR, "cache", PROJECT_NAME)
SAVEDIR = os.path.join(BASEDIR, "results", PROJECT_NAME)
NUM_CPUS = 8

# Ensure cache directory exists
os.makedirs(CACHEDIR, exist_ok=True)


default_config = {
    "seed": 0,
    "use_wandb": True,
    "project": PROJECT_NAME,
    
    # Brain encoder checkpoint directory (must be set!)
    "brain_encoder_dir": "",  # Set this to your trained brain encoder
    
    # T5 model
    "t5_model_name": "t5-large",
    
    # Infrastructure
    "infra": {
        "cluster": "auto",
        "folder": SAVEDIR,
        "slurm_partition": SLURM_PARTITION,
        "timeout_min": 60 * 24 * 3,
        "gpus_per_node": 1,
        "cpus_per_task": NUM_CPUS,
        "job_name": PROJECT_NAME,
        "workdir": {
            "copied": ["neuralset", "neuraltrain"],
            "includes": ["*.py"],
        },
    },
    
    # Mapper configuration
    "mapper_config": {
        "input_dim": 1024,  # T5-large hidden size
        "dim": 1024,
        "num_layers": 4,
        "num_heads": 16,
        "attn_dropout": 0.1,
        "ff_dropout": 0.1,
        "max_seq_len": 512,
        "use_scalenorm": True,
        "rotary_pos_emb": False,  # We add sinusoidal after
    },
    
    # Trainer configuration
    "trainer_config": {
        "lr": 1e-4,
        "weight_decay": 0.01,
        "warmup_steps": 1000,
        "n_epochs": 100,
        "patience": 10,
        "monitor": "val_loss",
        "batch_size": 32,
        "gradient_clip_val": 1.0,
        "fast_dev_run": False,
        "val_generate_samples": 50,
        "max_generation_length": 64,
        "generation_num_beams": 5,
    },
    
    # Data configuration (same as sentence_decoding)
    "data": {
        "cache": CACHEDIR,
        "data_path": DATADIR,
        "dataset": "ParkerJones2025",
        "n_timelines": 10000,
        "neuro": {
            "name": "Meg",
            "scaler": "RobustScaler",
            "frequency": 50.0,
            "filter": (0.1, 40.0),
            "baseline": (0.0, 0.5),
            "offset": 0,
            "aggregation": "average",
            "clamp": 5,
            "infra": {
                "keep_in_ram": True,
                "folder": CACHEDIR,
                "cluster": None,
                "max_jobs": 10,
            },
        },
        "feature": {
            "name": "HuggingFaceText",
            "model_name": "t5-large",
            "aggregation": "trigger",
            "layers": 0.5,  # Layer 12 of 24 for T5-large
            "infra": {
                "keep_in_ram": True,
                "folder": CACHEDIR,
                "cluster": None,
            },
            "device": "cpu",
        },
        "start": 0.0,
        "duration": 3.0,
        "batch_size": 128,
        "num_workers": NUM_CPUS,
    },
    
    "save_checkpoints": True,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run T5 Mapping experiment")
    parser.add_argument(
        "--brain-encoder-dir",
        type=str,
        required=True,
        help="Path to trained brain encoder experiment directory",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (default: 0)",
    )
    parser.add_argument(
        "--fast-dev-run",
        action="store_true",
        help="Run a fast dev run for debugging",
    )
    parser.add_argument(
        "--n-timelines",
        type=int,
        default=None,
        help="Number of timelines to load (default: use config value)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Number of workers for data loading (default: 8, reduce if OOM)",
    )
    args = parser.parse_args()

    # Update config with arguments
    params = {
        "brain_encoder_dir": args.brain_encoder_dir,
        "seed": args.seed,
        "trainer_config.fast_dev_run": args.fast_dev_run,
    }
    if args.n_timelines is not None:
        params["data.n_timelines"] = args.n_timelines
    if args.num_workers is not None:
        params["data.num_workers"] = args.num_workers
    
    config = update_config(default_config, params)
    
    # Set output folder
    job_name = f"brain_encoder={os.path.basename(args.brain_encoder_dir)}"
    folder = os.path.join(config["infra"]["folder"], "test", job_name)
    config["infra"]["folder"] = folder
    
    # Clear existing folder if it exists
    if os.path.exists(folder):
        import shutil
        shutil.rmtree(folder)
    
    # Run experiment
    experiment = T5MappingExperiment(**config)
    experiment.run()
