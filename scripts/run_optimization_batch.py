"""Run matched 300-round baselines, six fixed-300 TiDE versions, then compare logs."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback
import uuid

ROOT=Path(__file__).resolve().parents[1]
LOCAL=timezone(timedelta(hours=8))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path=Path(path);temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8");temp.replace(path)


def source_files():
    files=list((ROOT/"baselines").glob("*.py"))+list((ROOT/"baselines/deep").glob("*.py"))
    files += [ROOT/p for p in ["src/data_audit.py","src/validation_protocol.py","compare_experiments.py","scripts/run_optimization_batch.py"]]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def run(resume=None):
    batch_id=resume or datetime.now(LOCAL).strftime("%Y%m%dT%H%M%S%z")+"_"+uuid.uuid4().hex[:8]
    if Path(batch_id).name!=batch_id or any(c in batch_id for c in ["/","\\",":"]):raise ValueError("Invalid batch ID")
    folder=ROOT/"outputs/optimization_batches"/batch_id
    folder.mkdir(parents=True,exist_ok=True)
    manifest_path=folder/f"manifest_{batch_id}.json"
    progress_path=folder/f"progress_{batch_id}.json"
    code=source_files()
    if resume:
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["source_sha256"]!=code:raise ValueError("Resume requires unchanged source code")
        for p,value in manifest["config_sha256"].items():
            if sha(folder/p)!=value:raise ValueError("Frozen configuration changed")
    else:
        if manifest_path.exists():raise ValueError("Batch exists; use --resume")
        cpu=json.loads((ROOT/"baselines/config_cpu_compare_300.json").read_text(encoding="utf-8"))
        deep=json.loads((ROOT/"baselines/deep/config_optimization_v1.json").read_text(encoding="utf-8"))
        if cpu["windows"]!=deep["windows"] or cpu["seed"]!=deep["seed"] or cpu["protocol_run"]!=deep["protocol_run"]:
            raise ValueError("Batch windows, seed and protocol must match")
        cpu_id=batch_id+"_cpu300";deep_id=batch_id+"_tide300"
        deep["reference_run"]=f"outputs/baseline_experiments/_comparisons/{cpu_id}"
        write(folder/"cpu_config.json",cpu);write(folder/"deep_config.json",deep)
        snapshot=folder/"source_snapshot"
        for p in code:
            target=snapshot/p;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/p).read_bytes())
        manifest={"batch_id":batch_id,"status":"running","process_id":None,"started_local":datetime.now(LOCAL).isoformat(),
            "source_sha256":code,"config_sha256":{p:sha(folder/p) for p in ["cpu_config.json","deep_config.json"]},
            "baseline_run_id":cpu_id,"deep_run_id":deep_id,"completed_stages":[],"expected_baseline_tasks":len(cpu["models"])*len(cpu["windows"]),
            "expected_deep_fits":len(deep["models"])*len(deep["windows"]),"seed":42,"threads":4,"device":"cpu"}
        write(manifest_path,manifest)
    cpu_id,deep_id=manifest["baseline_run_id"],manifest["deep_run_id"]
    cpu_group=ROOT/"outputs/baseline_experiments/_comparisons"/cpu_id
    deep_group=ROOT/"outputs/backbone_pilot/_comparisons"/deep_id
    stages=[("baselines",cpu_id,cpu_group,folder/"cpu_config.json","baselines.launch_cpu"),
            ("deep_variants",deep_id,deep_group,folder/"deep_config.json","baselines.deep.launch")]
    log=(folder/f"console_{batch_id}.log").open("a",encoding="utf-8",buffering=1)
    def message(value):
        print(value,flush=True);log.write(value+"\n")
    try:
        for stage,run_id,group,config,module in stages:
            if source_files()!=code:raise ValueError("Source changed during frozen batch")
            child_manifest=group/f"manifest_{run_id}.json"
            previous=json.loads(child_manifest.read_text(encoding="utf-8")) if child_manifest.exists() else None
            if previous and previous.get("status")=="completed":
                if stage not in manifest["completed_stages"]:manifest["completed_stages"].append(stage)
                message(f"REUSE completed {stage} {run_id}")
                continue
            command=[sys.executable,"-m",module,"--config",str(config)]
            if module.endswith("deep.launch"):command += ["--mode","pilot"]
            command += ["--resume" if previous else "--run-id",run_id]
            manifest.update(status="running",active_stage=stage)
            write(manifest_path,manifest)
            write(progress_path,{"batch_id":batch_id,"status":"running","stage":stage,"child_run_id":run_id,
                 "child_progress":str(group/f"progress_{run_id}.json"),"baseline_tasks":manifest["expected_baseline_tasks"],
                 "deep_fits":manifest["expected_deep_fits"],"updated_local":datetime.now(LOCAL).isoformat()})
            message(f"STAGE {stage} run_id={run_id}")
            child=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",bufsize=1)
            manifest["process_id"]=child.pid;write(manifest_path,manifest)
            for line in child.stdout:message(line.rstrip())
            child.stdout.close()
            if child.wait()!=0:raise RuntimeError(f"Stage {stage} failed; preserved logs and completed tasks")
            final=json.loads(child_manifest.read_text(encoding="utf-8"))
            if final["status"]!="completed":raise ValueError("Worker did not complete all declared tasks")
            manifest["completed_stages"].append(stage);write(manifest_path,manifest)
        manifest["active_stage"]="comparison";write(manifest_path,manifest)
        write(progress_path,{"batch_id":batch_id,"status":"running","stage":"comparison","updated_local":datetime.now(LOCAL).isoformat()})
        command=[sys.executable,str(ROOT/"compare_experiments.py"),"--baseline-run",cpu_id,"--deep-run",deep_id]
        result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace")
        message(result.stdout);message(result.stderr)
        if result.returncode:raise RuntimeError("Comparison failed; training outputs retained")
        output=next(line.removeprefix("Saved comparison: ").strip() for line in result.stdout.splitlines() if line.startswith("Saved comparison: "))
        comparison=Path(output)
        summary=json.loads((comparison/"manifest.json").read_text(encoding="utf-8"))
        if summary["status"]!="completed":raise ValueError("Comparison incomplete")
        if source_files()!=code:raise ValueError("Source changed during batch")
        manifest.update(status="completed",active_stage="completed",comparison_directory=str(comparison),finished_local=datetime.now(LOCAL).isoformat())
        write(manifest_path,manifest)
        write(progress_path,{"batch_id":batch_id,"status":"completed","baseline_tasks":manifest["expected_baseline_tasks"],
              "deep_fits":manifest["expected_deep_fits"],"comparison_directory":str(comparison),"updated_local":datetime.now(LOCAL).isoformat()})
        message(f"BATCH FINISH {batch_id} comparison={comparison}")
    except Exception:
        manifest.update(status="incomplete",error=traceback.format_exc());write(manifest_path,manifest)
        write(progress_path,{"batch_id":batch_id,"status":"incomplete","stage":manifest.get("active_stage"),"error":manifest["error"]})
        raise
    finally:log.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume")
    run(parser.parse_args().resume)
