# Learning to Bet for Horizon-Aware Anytime-Valid Testing
This is an official implementation of [Learning to Bet for Horizon-Aware Anytime-Valid Testing (ICML 2026)](https://arxiv.org/abs/2603.19551).

This repository contains the codebase for training and evaluating Deep Q-Network betting agents for horizon-aware anytime-valid testing and confidence sequences on bounded means with strict deadlines. 

We provide the modular DQN package under `dqn/`, along with the entrypoint `dqn_entrypoint.py` and the bash scripts `train.sh` and `evaluate.sh` for training and evaluation. Checkpoints are written to `./checkpoints`. Please read the comments and directives in the bash scripts before launching a run. We expect Python >= 3.10 and the use of conda virtual environments. 

## Citation

```
@misc{taga2026learningbethorizonawareanytimevalid,
      title={Learning to Bet for Horizon-Aware Anytime-Valid Testing}, 
      author={Ege Onur Taga and Samet Oymak and Shubhanshu Shekhar},
      year={2026},
      eprint={2603.19551},
      archivePrefix={arXiv},
      primaryClass={stat.ME},
      url={https://arxiv.org/abs/2603.19551}, 
}
```
