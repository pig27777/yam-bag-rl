"""Measure appearance independence, calibrated geometry, and dual-view throughput."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import warp as wp

from ..envs import surrogate_control as phases
from ..envs.surrogate_env import PHASE_TICKS
from ..envs.surrogate_v5 import V5Environment
from ..envs.surrogate_v5_physics import public_geometry
from .bag_physics_audit import AuditMemory, panel, write_json
from .models import Policy
from .parcel_appearance import APPEARANCE_SEED, Appearance, sample_domain, texture_data
from .phase_a import OUTPUT
from .rollout import collect_prefix
from .vision import AbcCameras

DEV_SEED, DEV_BASE = 44803, 2_637_000
MIN_SPEED_FRACTION = .80


def independence(device, worlds=65536):
    row = wp.empty(worlds,dtype=Appearance,device=device)
    wp.launch(sample_domain,worlds,[row,DEV_BASE,APPEARANCE_SEED],device=device)
    sample = row.numpy()
    _,bank = texture_data()
    tex = sample["texture"]
    assignment = {
        "texture":tex,
        "palette":np.array([p["palette"] for p in bank])[tex],
        "material_family":np.array([p["family"] for p in bank])[tex],
        "table":sample["table"],
        "morphology":sample["morphology"],
    }
    center = np.array([p["label_center_xy_px"] for p in bank])[tex]
    size = np.array([p["label_size_wh_px"] for p in bank])[tex]
    for name, measurement in (("label_x",center[:,0]),("label_y",center[:,1]),("label_area",size.prod(1)),
                              ("label_rotation",np.array([p["label_angle_deg"] for p in bank])[tex]),
                              ("lamp_strength",sample["light"][:,0]),("lamp_temperature",sample["light"][:,1]),
                              ("lamp_x",sample["light"][:,2]),("lamp_y",sample["light"][:,3])):
        assignment[name] = np.searchsorted(np.quantile(measurement,[.25,.50,.75]),measurement)
    display = {}
    regime = (DEV_BASE+np.arange(worlds))%4
    for name, values in assignment.items():
        categories,column = np.unique(values,return_inverse=True)
        table = np.bincount(len(categories)*regime+column,minlength=4*len(categories)).reshape(4,-1)
        expected = table.sum(1,keepdims=True)*table.sum(0,keepdims=True)/worlds
        stat = np.sum((table-expected)**2/expected)
        dof = 3*(table.shape[1]-1)
        p = torch.special.gammaincc(torch.tensor(dof/2,dtype=torch.float64),
                                    torch.tensor(stat/2,dtype=torch.float64))
        ratio = table/table.sum(1,keepdims=True)
        max_tv = .5*np.abs(ratio-table.sum(0)/worlds).sum(1).max()
        display[name] = dict(chi_square=float(stat),degrees_of_freedom=dof,p=float(p),
                             max_total_variation=float(max_tv),categories=categories.tolist(),
                             counts=table.tolist())
    passed = all(x["p"] > .01/len(display) and x["max_total_variation"] < .045 for x in display.values())
    return dict(status="PASS" if passed else "FAIL",trials=worlds,per_regime=worlds//4,
                appearance_seed=APPEARANCE_SEED,physical_labels_argument=False,pool_size=len(bank),checks=display)


@torch.no_grad()
def top_error(device, worlds=512):
    env = V5Environment(worlds,device,visual_dr=True,use_visual_cnn=False)
    errors, fits = {}, {}
    act = torch.zeros((worlds,13),device=device)
    drag = act.clone()
    drag[:,9],drag[:,11] = .68,-.42
    for key, observe in (
        ("v0", lambda: env.reset_policy(DEV_SEED,DEV_BASE,training=True)),
        ("h0", lambda: env.first(act)),
        ("vg", lambda: env.finish_try(drag)[0]),
    ):
        obs = observe()
        truth = wp.to_torch(env.visual_reference)
        xyz = (obs.geometry[:,:3]-truth[:,:3])*1000
        distance = xyz.norm(dim=1)
        errors[key] = dict(center_mae_mm=float(xyz.abs().mean()),mean_center_distance_mm=float(distance.mean()),
                           center_xyz_mae_mm=xyz.abs().mean(0).tolist(),
                           center_xyz_bias_mm=xyz.mean(0).tolist(),
                           center_p95_mm=float(torch.quantile(distance,.95)),
                           center_max_mm=float(distance.max()),
                           extent_xy_mae_mm=((obs.geometry[:,9:11]-truth[:,9:11]).abs()*1000).mean(0).tolist())
        fits[key] = int(env.own(env.top_geometry.usable).sum())
    total_mae = float(np.mean([row["center_mae_mm"] for row in errors.values()]))
    passed = all(row["center_mae_mm"] <= 1.5 for row in errors.values()) and min(fits.values()) >= .98*worlds
    return dict(status="PASS" if passed else "FAIL",worlds=worlds,
                center_mae_mm=total_mae,usable=fits,by_boundary=errors,
                top_resolution=[env.top_geometry.camera.width,env.top_geometry.camera.height],
                physics_steps=env.macro_steps)


def vision_gradient(device):
    env = V5Environment(8,device,visual_dr=True,use_visual_cnn=True)
    net = Policy(rgb=True).to(device)
    with torch.no_grad():
        env.reset_policy(DEV_SEED,DEV_BASE)
        obs = env.first(torch.zeros((8,13),device=device))
    images = obs.pixels.float().requires_grad_(True)
    command,_,hidden = net.step0(replace(obs,pixels=images))
    (command.square().mean()+hidden.square().mean()).backward()
    change = images.grad.abs().sum(dim=(0,2,3,4))
    nonzero = sum(int(p.grad.abs().sum()>0.) for p in net.camera.parameters() if p.grad is not None)
    passed = bool((change>0.).all()) and nonzero > 0 and images.is_cuda and obs.geometry.is_cuda
    return dict(status="PASS" if passed else "FAIL",top_wrist_shape=list(images.shape),
                per_camera_input_grad_l1=change.tolist(),camera_parameter_tensors_with_grad=nonzero,
                top_bag_pixels=int(obs.pixels[:,0,3].count_nonzero()),
                wrist_bag_pixels=int(obs.pixels[:,1,3].count_nonzero()))


@torch.no_grad()
def measure_throughput(device, *, rgb, appearance, worlds=2048):
    env = V5Environment(worlds,device,visual_dr=appearance,use_visual_cnn=rgb)
    policy = Policy(rgb=rgb).to(device)
    picks = torch.zeros(worlds,device=device,dtype=torch.long)
    timings, valid = [], []
    for i in range(3):
        start = perf_counter()
        collect_prefix(env,policy,DEV_SEED,DEV_BASE,probe="fixed",training=True)
        output = env.execute(picks)
        wp.synchronize_device(device)
        if i:
            timings.append(perf_counter()-start)
            valid.append(int(output["physics_validity"].sum()))
    step_count = worlds*20*sum(PHASE_TICKS)
    return dict(worlds=worlds,rgb=rgb,visual_domain=appearance,seconds=timings,
                valid=valid,substeps_per_second=step_count/median(timings),
                physics_steps=env.macro_steps)


@torch.no_grad()
def examples(device, output):
    worlds = 16
    env = V5Environment(worlds,device,visual_dr=True,use_visual_cnn=False)
    policy = Policy().to(device)
    collect_prefix(env,policy,DEV_SEED,DEV_BASE,probe="none")
    env.assign(env.motion.selected,torch.zeros(worlds,device=device,dtype=torch.int32))
    env._phase(phases.GRASP_PRE)
    env._phase(phases.GRASP_DOWN)
    env._launch(public_geometry,worlds,env.film,env.visual_reference)
    camera = AbcCameras(env,(560,336),appearance=env.appearance,close_range=True,crop_top=True)
    pixels = camera.capture(wp.to_torch(env.visual_reference),2).cpu().numpy()
    material = env.appearance.numpy()
    _, info = texture_data()
    coverage = (pixels[:,1,3]>0).sum((1,2))
    order = np.argsort(-coverage)
    picked, names = [], set()
    for i in order:
        label = info[material["texture"][i]]
        if label["palette"] not in names and coverage[i]>100:
            picked.append(i)
            names.add(label["palette"])
    if not picked:
        return dict(status="FAIL",states=[])
    rows, labels, cases = [], [], []
    for i in picked[:8]:
        label = info[material["texture"][i]]
        rows.append(pixels[i,:,:3].transpose(0,2,3,1))
        labels.append(label["material"])
        cases.append(dict(state=int(DEV_BASE+i),wrist_bag_pixels=int(coverage[i]),**label))
    panel(rows,2,"Yam_B | Parcel appearance domain",("Top","Wrist"),labels,width=480,height=288).save(
        output/"textured_parcel_samples.png")
    passed = len({row["family"] for row in cases}) == 3 and len(cases) >= 6
    return dict(status="PASS" if passed else "FAIL",states=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--check",choices=("all","core","throughput"),default="all")
    args = parser.parse_args()
    gate = json.loads((args.output/"calibration_and_penetration.json").read_text())
    if gate["phase_a"]["status"] != "PASS":
        raise SystemExit("Phase A measurements must pass before Phase B")
    report = args.output/"visual_dr_audit.json"
    rows = json.loads(report.read_text()) if report.exists() else {}
    wp.init()
    stream = torch.cuda.Stream(device=args.device)
    with AuditMemory(args.device,args.output,report="visual_memory.json") as memory, \
            torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        if args.check != "throughput":
            for name, check in (("independence",independence),("top_geometry",top_error),
                                ("visual_cnn",vision_gradient),("samples",lambda dev: examples(dev,args.output))):
                memory.phase = name
                rows[name] = check(args.device)
                print(name,rows[name]["status"],flush=True)
                write_json(report,rows)
        if args.check != "core":
            runs = {}
            for name,rgb,domain in (("physics",False,False),("degraded_top",False,True),
                                    ("rgb_undecorated",True,False),("rgb_textured",True,True)):
                memory.phase = name
                runs[name] = measure_throughput(args.device,rgb=rgb,appearance=domain)
                print(name,runs[name],flush=True)
            speed = {key:value["substeps_per_second"] for key,value in runs.items()}
            geo_ratio, rgb_ratio = speed["degraded_top"]/speed["physics"], speed["rgb_textured"]/speed["rgb_undecorated"]
            passed = (min(geo_ratio,rgb_ratio) >= MIN_SPEED_FRACTION and
                      min(min(x["valid"]) for x in runs.values()) >= .98*2048)
            rows["throughput"] = dict(status="PASS" if passed else "FAIL",data=runs,
                                      geometry_speed_fraction=geo_ratio,texture_rgb_speed_fraction=rgb_ratio,
                                      phase_peaks_mib=memory.phase_peaks.copy(),
                                      whole_device_peak_mib=memory.peak_mib)
        needed = ("independence","top_geometry","visual_cnn","samples","throughput")
        status = [rows.get(check,{}).get("status","NOT TESTED") for check in needed]
        rows["status"] = "PASS" if set(status)=={"PASS"} else ("FAIL" if "FAIL" in status else "NOT TESTED")
        write_json(report,rows)


if __name__ == "__main__":
    main()
