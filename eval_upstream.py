import os,torch,json
from dataclasses import asdict
from pathlib import Path
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg,load_runner_cls
task="Mjlab-Roulade-Flat-MicroDuck"
ckpt=Path("/home/qrh/EmbodiedAI/models/upstream-roulade/bundles/microduck_roulade/blrqbcit_750/model_750.pt")
out={}
for kind in ("standing","midroll"):
 cfg=load_env_cfg(task,play=True); cfg.seed=42; cfg.scene.num_envs=16
 cfg.curriculum.pop("roulade_spawn_mix",None)
 cfg.events["set_roulade_state"].params.update(standing_prob=float(kind=="standing"),midroll_prob=float(kind=="midroll"))
 env=ManagerBasedRlEnv(cfg=cfg,device="cuda:0"); wrapped=RslRlVecEnvWrapper(env,clip_actions=load_rl_cfg(task).clip_actions)
 runner=load_runner_cls(task)(wrapped,asdict(load_rl_cfg(task)),device="cuda:0")
 runner.load(str(ckpt),load_cfg={"actor":True},strict=True,map_location="cuda:0")
 policy=runner.get_inference_policy(device="cuda:0"); obs,_=wrapped.reset()
 initial=env._roulade_max.clone()
 peak=initial.clone()
 with torch.inference_mode():
  for step in range(200):
   actions=policy(obs); obs,_,_,_=wrapped.step(actions)
   peak=torch.maximum(peak,env._roulade_max)
 delta=(peak-initial).cpu()
 out[kind]={"samples":16,"steps":200,"initial_rad":initial.cpu().tolist(),"progress_delta_rad":delta.tolist(),"mean_delta_rad":float(delta.mean()),"full_revolution_from_start_count":int((delta>=6.283185).sum())}
 wrapped.close()
path=Path.home()/"EmbodiedAI/logs/roulade-upstream-eval.json"; path.write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
