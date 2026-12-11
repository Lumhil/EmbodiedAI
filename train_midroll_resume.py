import os,time,subprocess,signal,datetime,shutil
from pathlib import Path
r=Path.home()/"EmbodiedAI"
os.chdir(r/"course/codes/practices/humanoid/microduck-rl")
e=os.environ.copy()
for k,v in {"UV_CACHE_DIR":"uv","XDG_CACHE_HOME":"xdg","TMPDIR":"tmp","TORCH_HOME":"torch","TRITON_CACHE_DIR":"triton","HF_HOME":"huggingface","WARP_CACHE_PATH":"warp","CUDA_CACHE_PATH":"cuda","WANDB_CONFIG_DIR":"wandb","WANDB_CACHE_DIR":"wandb"}.items(): e[k]=str(r/"cache"/v)
e.update(WANDB_DIR=str(r/"logs"),WANDB_MODE="offline",MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONUNBUFFERED="1")
log=r/"logs/roulade-midroll-resume.log"
mon=r/"logs/roulade-midroll-resume-monitor.log"
def note(x):
 with mon.open("a") as f: f.write(datetime.datetime.now().isoformat()+" "+x+"\n")
with log.open("ab",buffering=0) as f:
 p=subprocess.Popen([".venv/bin/train","Mjlab-Roulade-Flat-MicroDuck","--env.scene.num-envs","32","--env.seed","42","--agent.seed","42","--agent.max-iterations","2000","--env.rewards.roulade-progress.weight","12","--env.rewards.roulade-head-pivot.weight","4","--env.events.set-roulade-state.params.midroll-pitch-min","2.79","--env.events.set-roulade-state.params.midroll-pitch-max","4.01","--agent.resume","True","--agent.load-run","2026-11-13_15-36-40_microduck_roulade","--agent.load-checkpoint","model_999.pt","--agent.save-interval","100"],stdout=f,stderr=subprocess.STDOUT,env=e,start_new_session=True)
 note("started pid="+str(p.pid))
 try:
  while p.poll() is None:
   m={x.split(":")[0]:int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemAvailable:")}
   g=subprocess.run(["nvidia-smi","--query-gpu=memory.used,memory.total,temperature.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True,check=True,timeout=10).stdout.splitlines()[0].split(",")
   used,total,temp=map(int,g)
   free=shutil.disk_usage(r).free
   note(f"pid={p.pid} ram_avail_mib={m['MemAvailable']//1024} gpu_used_mib={used} gpu_temp={temp} disk_free_gib={free//(1024**3)}")
   if m["MemAvailable"]<1048576 or used>total-256 or temp>=87 or free<30*1024**3 or log.stat().st_size>200*1024**2:
    note("resource threshold reached; stopping"); os.killpg(p.pid,signal.SIGINT)
    try: p.wait(timeout=30)
    except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGTERM); p.wait()
    break
   time.sleep(15)
 except BaseException as ex:
  note("monitor error "+repr(ex))
  if p.poll() is None:
   os.killpg(p.pid,signal.SIGINT)
   try: p.wait(timeout=30)
   except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGTERM); p.wait()
  raise
 note("finished exit="+str(p.returncode))
