from pathlib import Path
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg,load_runner_cls
task="Mjlab-RouladeDiveWall-Flat-MicroDuck"
cfg=load_env_cfg(task,play=False); cfg.scene.num_envs=8; cfg.seed=42
agent=load_rl_cfg(task); agent.seed=42
env=ManagerBasedRlEnv(cfg=cfg,device="cuda:0")
wrapped=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
run=load_runner_cls(task)(wrapped,asdict(agent),str(Path.home()/"EmbodiedAI/logs/a3-actor-smoke"),device="cuda:0")
run.load(str(Path.home()/"EmbodiedAI/models/upstream-roulade/bundles/microduck_roulade/blrqbcit_750/model_750.pt"),load_cfg={"actor":True},strict=True,map_location="cuda:0")
print("ACTOR_LOADED_ONLY",flush=True)
run.learn(num_learning_iterations=2,init_at_random_ep_len=True)
env.close()
