"""SkyRL entrypoint for AgentClinic-MedQA GRPO (feasibility runs on a rented GPU node; see V2/cloud/README.md).

Same pattern as main_sdbench.py: register the env inside the Ray entrypoint task, then run the standard PPO/GRPO
experiment. The env config file path travels in V2_AC_CONFIG (set by V2/cloud/run_skyrl.sh ENV=agentclinic).
"""
import os
import sys

import ray
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.entrypoints.main_base import BasePPOExp, validate_cfg
from skyrl.train.utils import initialize_ray


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg: SkyRLTrainConfig):
    from tasks.v2_agentclinic.skyrl_env import register_env
    register_env()
    BasePPOExp(cfg).run()


def main() -> None:
    if not os.environ.get("V2_AC_CONFIG"):
        sys.exit("set V2_AC_CONFIG to the AgentClinic env config JSON")
    cfg = SkyRLTrainConfig.from_cli_overrides(sys.argv[1:])
    validate_cfg(cfg)
    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.remote(cfg))


if __name__ == "__main__":
    main()
