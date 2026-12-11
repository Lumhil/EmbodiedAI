import os,torch,json
from mjlab_microduck.tasks import mdp
from dataclasses import asdict
from pathlib import Path
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg,load_runner_cls
task="Mjlab-Roulade-Flat-MicroDuck"
ckpt=Path("logs/rsl_rl/microduck_roulade/2026-11-13_09-56-33_microduck_roulade/model_2999.pt")
out={}
trace=[]
for kind in ("standing",):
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
   robot=env.scene["robot"]; q=robot.data.root_link_quat_w[0].cpu().tolist(); omega=robot.data.root_link_ang_vel_b[0].cpu().tolist(); z=float(robot.data.root_link_pos_w[0,2]); contact=mdp._sensor_any_contact(env,"robot_ground_contact"); lateral=mdp._lateral_axis_z(robot.data.root_link_quat_w); trace.append({"contact":bool(contact[0]) if contact is not None else None,"lateral_z":float(lateral[0]),"accum":float(env._roulade_accum[0]),"head_latch":bool(env._roulade_head_latch[0]),"step":step,"quat":q,"omega":omega,"height":z,"progress":float(env._roulade_max[0])})
 delta=(peak-initial).cpu()
 out[kind]={"samples":16,"steps":200,"initial_rad":initial.cpu().tolist(),"progress_delta_rad":delta.tolist(),"mean_delta_rad":float(delta.mean()),"full_revolution_from_start_count":int((delta>=6.283185).sum())}
 wrapped.close()
(Path.home()/"EmbodiedAI/logs/roulade-gates.json").write_text(json.dumps(trace,indent=2))
path=Path.home()/"EmbodiedAI/logs/roulade-gates-summary.json"; path.write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
